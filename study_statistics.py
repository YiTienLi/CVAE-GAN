# Author: Yi-Tien Li
# Revised: 2026-12-18
# https://hub.tmu.edu.tw/en/persons/yi-tien-li/
# Copyright (c) 2026. All rights reserved. See RIGHTS.md for applicable rights and terms.

"""Participant-cluster inference, curves, rolling analyses and sensitivity analyses.


"""
import argparse, itertools, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr, ttest_1samp
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve, confusion_matrix
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_utils import square_axes

METRICS=['AUPRC','AUROC','pAUROC80','Brier','balanced_accuracy','F1','sensitivity','specificity','accuracy','precision']
TISSUES=['GM','CSF']; PHASE1=['RMSE','MAE','PCC','PSNR']
MODELS=['M0','M1','M2','M3','Oracle']; COLORS=dict(M0='#888888',M1='#4477AA',M2='#EE7733',M3='#228833',Oracle='#000000',M2FT='#AA3377',M3FT='#66CCEE')


def safe_q(x):
    r=np.full(len(x),np.nan); m=np.isfinite(x)
    if m.any(): r[m]=multipletests(np.asarray(x)[m],method='fdr_bh')[1]
    return r


def outcome(y,p,t,w):
    keep=w>0; y=np.asarray(y)[keep]; p=np.asarray(p)[keep]; w=np.asarray(w)[keep]
    if not len(y) or len(np.unique(y))!=2: return np.full(len(METRICS),np.nan)
    pred=p>=t; tp=np.sum(w*(pred & (y==1))); tn=np.sum(w*(~pred & (y==0))); fp=np.sum(w*(pred & (y==0))); fn=np.sum(w*(~pred & (y==1)))
    sen=tp/(tp+fn); spe=tn/(tn+fp)
    return np.array([average_precision_score(y,p,sample_weight=w),roc_auc_score(y,p,sample_weight=w),roc_auc_score(y,p,sample_weight=w,max_fpr=.2),np.average((p-y)**2,weights=w),(sen+spe)/2,2*tp/(2*tp+fp+fn),sen,spe,(tp+tn)/w.sum(),tp/(tp+fp) if tp+fp else 0])


def weights_for(groups,kind):
    ids=pd.factorize(groups)[0]; n=len(np.unique(ids)); count=np.bincount(ids,minlength=n)
    return ids, np.ones(len(ids)) if kind=='pair' else 1/count[ids]


def bootstrap_weights(groups,B,kind,seed):
    ids,base=weights_for(groups,kind); n=ids.max()+1; rng=np.random.default_rng(seed)
    yield base
    for count in rng.multinomial(n,np.full(n,1/n),size=B): yield base*count[ids]


def interval(v):
    v=np.asarray(v,dtype=float); v=v[np.isfinite(v)]; return (float(np.quantile(v,.025)),float(np.quantile(v,.975)),float(np.std(v,ddof=1)),len(v)) if len(v)>=2 else (np.nan,np.nan,np.nan,len(v))


def pvalue(v):
    v=np.asarray(v); v=v[np.isfinite(v)]
    return min(1.,2*(min(np.count_nonzero(v<=0),np.count_nonzero(v>=0))+1)/(len(v)+1)) if len(v) else np.nan


def summarize_boot(frame,models,names,vals,kind,family,primary=None):
    rows=[]; diff=[]
    for i,m in enumerate(models):
        for j,name in enumerate(names):
            lo,hi,sd,n=interval(vals[1:,i,j]); rows.append(dict(analysis=family,weight=kind,model=m,metric=name,estimate=vals[0,i,j],CI_low=lo,CI_high=hi,bootstrap_SD=sd,valid_bootstrap=n,n_pairs=len(frame),n_participants=frame.Group.nunique()))
    primary=list(models if primary is None else primary)
    for m0,m1 in itertools.combinations(primary,2):
        i,j=models.index(m0),models.index(m1)
        for k,name in enumerate(names):
            v=vals[:,j,k]-vals[:,i,k]; lo,hi,sd,n=interval(v[1:]); diff.append(dict(analysis=family,weight=kind,reference=m0,model=m1,metric=name,difference=v[0],CI_low=lo,CI_high=hi,bootstrap_SD=sd,p=pvalue(v[1:]),valid_bootstrap=n,n_pairs=len(frame),n_participants=frame.Group.nunique()))
    return rows,diff



def compare_boot(frame, models, names, evaluate, B, kind='pair',seed=20261216, family='overall', primary=None):
    if frame.empty: return [],[]
    vals=np.array([[evaluate(m,w) for m in models] for w in bootstrap_weights(frame.Group,B,kind,seed)])
    return summarize_boot(frame,models,names,vals,kind,family,primary)


def weighted_clinical_batch(y,p,t,W):
    """Exact weighted AP, AUROC and standardized partial AUROC, including tied scores."""
    y=np.asarray(y,dtype=float); p=np.asarray(p,dtype=float); W=np.asarray(W,dtype=float)
    order=np.argsort(-p,kind='mergesort'); yp=y[order]; pp=p[order]; starts=np.r_[0,np.flatnonzero(np.diff(pp)!=0)+1]
    ws=W[:,order]; pos=np.add.reduceat(ws*yp,starts,axis=1); neg=np.add.reduceat(ws*(1-yp),starts,axis=1)
    T=np.cumsum(pos,axis=1); F=np.cumsum(neg,axis=1); P=T[:,-1]; Q=F[:,-1]; valid=(P>0)&(Q>0)
    with np.errstate(divide='ignore',invalid='ignore'):
        precision=np.divide(T,T+F,out=np.zeros_like(T),where=T+F>0)
        ap=(pos*precision).sum(1)/P
        au=(neg*(T-pos/2)).sum(1)/(P*Q)
        r=np.clip(.2*Q[:,None]-(F-neg),0,neg)
        frac=np.divide(r,neg,out=np.zeros_like(r),where=neg>0)
        raw=(r*(T-pos+pos*frac/2)).sum(1)/(P*Q)
        pauc=.5*(1+(raw-.5*.2**2)/(.2-.5*.2**2))
        pred=(p>=t).astype(float); N=P+Q; tp=W@(pred*y); tn=W@((1-pred)*(1-y)); fp=W@(pred*(1-y)); fn=W@((1-pred)*y)
        sen=tp/P; spe=tn/Q; f1=2*tp/(2*tp+fp+fn); pr=np.divide(tp,tp+fp,out=np.zeros_like(tp),where=tp+fp>0)
        vals=np.column_stack([ap,au,pauc,W@((p-y)**2)/N,(sen+spe)/2,f1,sen,spe,(tp+tn)/N,pr]);vals[~valid]=np.nan
    return vals


def joined_cases(root):
    d=pd.read_csv(root/'cases.csv'); assert not d.case.duplicated().any()
    clinical=[]; image=[]
    for p in sorted(root.glob('predictions_*.csv')):
        q=pd.read_csv(p); m=q.model.iloc[0]; assert not q.case.duplicated().any()
        q=q[['case','probability','threshold','prediction']].rename(columns={k:m+'_'+k for k in ('probability','threshold','prediction')}); d=d.merge(q,on='case',validate='one_to_one',how='left'); clinical.append(m)
    for p in sorted(root.glob('morphometry_*.csv')):
        q=pd.read_csv(p); m=q.model.iloc[0]; assert not q.case.duplicated().any()
        q=q.drop(columns=['model','Group','interval','target']); q=q.rename(columns={k:m+'_'+k for k in q if k!='case'}); d=d.merge(q,on='case',validate='one_to_one',how='left'); image.append(m)
    clinical=[m for m in MODELS if m in clinical]; image=[m for m in ['M1','M2','M3','M2FT','M3FT','ObservedReference'] if m in image]
    if not clinical and not image: raise ValueError('No analysis tables')
    for m in clinical:
        if not d[m+'_probability'].between(0,1).all() or d[m+'_threshold'].nunique()!=1: raise ValueError('Invalid predictions/threshold: '+m)
    return d,clinical,image


def clinical_boot(d,models,B,kind,name):
    from itertools import islice
    gen=bootstrap_weights(d.Group,B,kind,20261216); vals=[]; y=d.target.to_numpy()
    while True:
        batch=list(islice(gen,64))
        if not batch: break
        W=np.asarray(batch)
        vals.append(np.stack([weighted_clinical_batch(y,d[m+'_probability'].to_numpy(),float(d[m+'_threshold'].iloc[0]),W) for m in models],axis=1))
    return summarize_boot(d,models,METRICS,np.concatenate(vals),kind,name,[m for m in models if m!='Oracle'])


def morph_boot(d,models,B,kind,name,rolling=False):
    from itertools import islice
    metrics=['RMSE','MAE','PCC','PSNR'] if rolling else [f'{t}_{k}' for t in TISSUES for k in PHASE1]+PHASE1+['latent_RMSE','latent_MAE']
    metrics=[k for k in metrics if all(m+'_'+k in d for m in models)]
    arrays=[d[[m+'_'+k for k in metrics]].to_numpy(float) for m in models]
    vv=[(np.where(np.isfinite(a),a,0),np.isfinite(a).astype(float)) for a in arrays]
    gen=bootstrap_weights(d.Group,B,kind,20261216); vals=[]
    while True:
        batch=list(islice(gen,128))
        if not batch:break
        W=np.asarray(batch); arr=[]
        for V,valid in vv:
            den=W@valid; arr.append(np.divide(W@V,den,out=np.full(den.shape,np.nan),where=den>0))
        vals.append(np.stack(arr,axis=1))
    return summarize_boot(d,models,metrics,np.concatenate(vals),kind,name)


def write_comparisons(rows,diffs,out,prefix,rolling=False):
    a=pd.DataFrame(rows); b=pd.DataFrame(diffs)
    if b.empty: b=pd.DataFrame(columns=['analysis','weight','reference','model','metric','difference','CI_low','CI_high','bootstrap_SD','p','valid_bootstrap','n_pairs','n_participants','q'])
    if not b.empty:
        group=['weight','metric','reference','model'] if rolling else ['analysis','weight','metric']
        b['q']=b.groupby(group,dropna=False).p.transform(safe_q)
    a.to_csv(out/(prefix+'_estimates.csv'),index=False); b.to_csv(out/(prefix+'_pairwise.csv'),index=False)
    return a,b


def demographic(d,out):
    a=d.sort_values(['AGE_X','CDR_X','AGE_Y','case']).drop_duplicates('Group'); records=[]
    for scope,q in [('participant',a),('pair',d)]:
        records.append(dict(scope=scope,variable='N',level='',n=len(q),percent=np.nan,mean=np.nan,sd=np.nan,median=np.nan,Q1=np.nan,Q3=np.nan))
        for k in ['AGE_X','CDR_X','ICV_X']+(['interval'] if scope=='pair' else []):
            v=q[k]; records.append(dict(scope=scope,variable=k,level='',n=len(v),mean=v.mean(),sd=v.std(ddof=1),median=v.median(),Q1=v.quantile(.25),Q3=v.quantile(.75)))
        for k in ['GENDER','RACE','APOE']+(['target'] if scope=='pair' else []):
            for v,n in q[k].value_counts().sort_index().items(): records.append(dict(scope=scope,variable=k,level=v,n=n,percent=100*n/len(q)))
    pd.DataFrame(records).to_csv(out/'Table1_demographics.csv',index=False)


def calibration_bins(probability, outcome, weights, n_bins=10):
    """Weighted equal-frequency bins with intact observations."""
    p=np.asarray(probability,float); y=np.asarray(outcome,float); w=np.asarray(weights,float)
    if len(p)==0 or len(p)!=len(y) or len(p)!=len(w) or not np.isfinite(p).all() or not np.isfinite(w).all() or np.any(w<=0): raise ValueError('Invalid calibration data')
    order=np.argsort(p,kind='mergesort')
    midpoint=(np.cumsum(w[order])-0.5*w[order])/w.sum()
    groups=np.minimum((midpoint*n_bins).astype(int),n_bins-1)
    rows=[]
    for i in np.unique(groups):
        ix=order[groups==i]
        rows.append((int(i+1),np.average(p[ix],weights=w[ix]),np.average(y[ix],weights=w[ix]),float(w[ix].sum()),len(ix)))
    return rows


def curves(d,models,out,kind):
    _,w=weights_for(d.Group,kind); y=d.target.to_numpy(); rows=[]; fig,axs=plt.subplots(2,2,figsize=(9,8),constrained_layout=True); prevalence=np.average(y,weights=w)
    for m in models:
        p=d[m+'_probability'].to_numpy(); col=COLORS[m]; pr,re,_=precision_recall_curve(y,p,sample_weight=w); fpr,tpr,_=roc_curve(y,p,sample_weight=w)
        axs[0,0].plot(re,pr,label=m,color=col); axs[0,1].plot(fpr,tpr,label=m,color=col)
        rows.extend(dict(model=m,curve='PR',x=x,y=v) for x,v in zip(re,pr)); rows.extend(dict(model=m,curve='ROC',x=x,y=v) for x,v in zip(fpr,tpr))
        cal=calibration_bins(p,y,w)
        cx=[z[1] for z in cal]; cy=[z[2] for z in cal]
        axs[1,0].plot(cx,cy,'o-',label=m,color=col)
        rows.extend(dict(model=m,curve='Calibration',x=x,y=v,bin=i,bin_weight=bw,bin_pairs=bn) for i,x,v,bw,bn in cal)
        thresholds=np.linspace(0,.5,101); nb=[]
        for t in thresholds:
            pred=p>=t; v=np.sum(w*(pred & (y==1)))/w.sum()-np.sum(w*(pred & (y==0)))/w.sum()*t/(1-t); nb.append(v)
        axs[1,1].plot(thresholds,nb,label=m,color=col); rows.extend(dict(model=m,curve='Decision',x=x,y=v) for x,v in zip(thresholds,nb))
    axs[0,0].axhline(prevalence,ls='--',c='gray'); axs[0,1].axvspan(0,.2,color='gray',alpha=.12); axs[0,1].plot([0,1],[0,1],'--',c='gray'); axs[1,0].plot([0,1],[0,1],'--',c='gray')
    all_nb=prevalence-(1-prevalence)*thresholds/(1-thresholds); axs[1,1].plot(thresholds,all_nb,'--',label='Treat all',c='gray'); axs[1,1].axhline(0,ls=':',c='black',label='Treat none')
    for name,seq in [('Treat all',all_nb),('Treat none',np.zeros(len(thresholds)))]: rows.extend(dict(model=name,curve='Decision',x=x,y=v) for x,v in zip(thresholds,seq))
    for ax,x,y0 in zip(axs.flat,['Recall','False-positive rate','Mean predicted probability','Threshold probability'],['Precision','True-positive rate','Observed event rate','Net benefit']): ax.set(xlabel=x,ylabel=y0); square_axes(ax); ax.legend(fontsize=7,loc='best')
    fig.savefig(out/f'curves_{kind}.png',dpi=200); plt.close(fig); pd.DataFrame(rows).to_csv(out/f'curves_{kind}.csv',index=False)
    tab=pd.DataFrame(rows)
    try:
        from scipy.integrate import trapezoid
    except ImportError:
        from scipy.integrate import trapz as trapezoid
    dca=tab[(tab.curve=='Decision') & tab.x.between(.10,.50)]
    pd.DataFrame([dict(model=m,mean_net_benefit=trapezoid(q.y,q.x)/.4) for m,q in dca.groupby('model',sort=False)]).to_csv(out/f'mean_net_benefit_{kind}.csv',index=False)
    return tab


def subsets(d):
    e=d[d.AGE_X.eq(d.groupby('Group').AGE_X.transform('min'))].copy()
    yield 'all_pairs',d,'pair'; yield 'equal_participant',d,'participant'
    yield 'first_available',e.sort_values(['interval','case']).drop_duplicates('Group'),'pair'
    yield 'longest_ge5',e[e.interval.ge(5)].sort_values(['interval','case'],ascending=[False,True]).drop_duplicates('Group'),'pair'
    q=e[e.interval.between(.5,1.5)].assign(distance=lambda x:abs(x.interval-1)); yield 'nearest_1year',q.sort_values(['distance','case']).drop_duplicates('Group'),'pair'


def confusion(d,models,out):
    rows=[]; ss=[z for z in subsets(d) if z[0]!='equal_participant']; fig,axs=plt.subplots(len(ss),len(models),figsize=(2.6*len(models),2.6*len(ss)),squeeze=False,constrained_layout=True)
    for i,(name,q,kind) in enumerate(ss):
        _,w=weights_for(q.Group,kind) if len(q) else ([],[])
        for j,m in enumerate(models):
            ax=axs[i,j]; mat=confusion_matrix(q.target,q[m+'_prediction'],labels=[0,1],sample_weight=w) if len(q) else np.zeros((2,2)); sums=mat.sum(axis=1,keepdims=True); pc=np.divide(mat,sums,out=np.zeros_like(mat,dtype=float),where=sums>0); ax.imshow(pc,vmin=0,vmax=1,cmap='Blues')
            for r,c in itertools.product(range(2),repeat=2): ax.text(c,r,f'{mat[r,c]:.0f}\n{pc[r,c]:.1%}',ha='center',va='center',color='white' if pc[r,c]>.55 else 'black'); rows.append(dict(analysis=name,model=m,observed=r,predicted=c,count=mat[r,c],row_fraction=pc[r,c]))
            ax.set_title(m+'\n'+name.replace('_',' '),fontsize=8); ax.set_xticks([0,1]); ax.set_xticklabels(['Non-prog.','Prog.'],fontsize=7); ax.set_yticks([0,1]); ax.set_yticklabels(['Non-prog.','Prog.'],fontsize=7)
    fig.savefig(out/'confusion_matrices.png',dpi=200); plt.close(fig); pd.DataFrame(rows).to_csv(out/'confusion_matrices.csv',index=False)


def rolling(d,models,out,B,clinical):
    rows=[]; diff=[]; half=1.25 if clinical else 1.; name='clinical_rolling' if clinical else 'morphometry_rolling'
    for center in np.arange(0,7.01,.5):
        q=d[d.interval.between(max(0,center-half),min(7,center+half))].copy()
        if len(q)<4 or q.Group.nunique()<3 or (clinical and q.target.value_counts().reindex([0,1],fill_value=0).min()<2): continue
        r,b=(clinical_boot(q,models,B,'pair',f'{center:g}') if clinical else morph_boot(q,models,B,'pair',f'{center:g}',rolling=True)); rows.extend(r); diff.extend(b)
    a,b=write_comparisons(rows,diff,out,name,rolling=True)
    if a.empty: return
    keys=['AUPRC','AUROC','Brier','balanced_accuracy'] if clinical else PHASE1
    fig,axs=plt.subplots(2,2,figsize=(8,7),constrained_layout=True)
    for ax,key in zip(axs.flat,keys):
        for m in models:
            q=a[(a.metric==key)&(a.model==m)].copy(); q['year']=pd.to_numeric(q.analysis); q=q.sort_values('year'); x=q.year.to_numpy(float); y=q.estimate.to_numpy(float); sd=q.bootstrap_SD.to_numpy(float); ax.plot(x,y,label=m,color=COLORS.get(m)); ax.fill_between(x,y-sd,y+sd,alpha=.15,color=COLORS.get(m))
        if not b.empty:
            marks={('M1','M2'):'*',('M1','M3'):'#',('M2','M3'):'†',('M1','M2FT'):'#',('M2','M2FT'):'†'}
            for z in b[(b.metric==key)&(b.q<.05)].itertuples():
                mark=marks.get((z.reference,z.model),'*'); n=3 if z.q<.001 else 2 if z.q<.01 else 1; sub=a[(a.metric==key)&(a.model==z.model)&(a.analysis==z.analysis)];
                if len(sub): ax.annotate(mark*n,(float(z.analysis),sub.estimate.iloc[0]),xytext=(0,5),textcoords='offset points',fontsize=7,color=COLORS.get(z.model))
        ax.set(xlabel='Follow-up interval (years)',ylabel=key,xlim=(0,7)); square_axes(ax); ax.legend(fontsize=8)
    fig.savefig(out/(name+'.png'),dpi=200); plt.close(fig)


def variability(d,out,B):
    joint_rows=[]
    for m in ('M3','M3FT'):
        if m+'_latent_SD' not in d: continue
        cols=['interval',m+'_latent_SD',m+'_GM_SD',m+'_CSF_SD',m+'_GM_RMSE',m+'_CSF_RMSE']; q=d[['Group','AGE_X','CDR_X','target']+cols].copy(); rows=[]
        fig,axs=plt.subplots(2,3,figsize=(11,6),constrained_layout=True)
        for i,t in enumerate(TISSUES):
            for j,k in enumerate(['interval',m+'_'+t+'_RMSE',m+'_latent_SD']):
                y=m+'_'+t+'_SD'; sub=q[['Group',k,y]].dropna(); x=sub[k].to_numpy(); yy=sub[y].to_numpy(); vals=[]
                for w in bootstrap_weights(sub.Group,B,'pair',20261216):
                    idx=np.repeat(np.arange(len(w)),w.astype(int)); vals.append(spearmanr(x[idx],yy[idx])[0] if len(idx)>2 else np.nan)
                lo,hi,sd,n=interval(vals[1:]); rows.append(dict(model=m,tissue=t,predictor=k,rho=vals[0],CI_low=lo,CI_high=hi,p=pvalue(vals[1:]),n_valid=n))
                ax=axs[i,j]; ax.hexbin(x,yy,gridsize=22,mincnt=1,cmap='viridis'); ax.set(xlabel=k.replace(m+'_',''),ylabel=t+' mean SD',title=f'Spearman ρ = {vals[0]:.3f}')
        r=pd.DataFrame(rows); r['q']=safe_q(r.p); r.to_csv(out/f'{m}_SD_correlations.csv',index=False); fig.savefig(out/f'{m}_SD_correlations.png',dpi=200); plt.close(fig)
        spatial=[]
        for t in TISSUES:
            key=m+'_'+t+'_spatial_SD_error_r'
            if key in d:
                r=d.groupby('Group')[key].mean().dropna(); test=ttest_1samp(r,0) if len(r)>1 else (np.nan,np.nan); spatial.append(dict(model=m,tissue=t,participants=len(r),mean_r=r.mean(),t=test[0],p=test[1]))
        st=pd.DataFrame(spatial);
        if not st.empty: st['q']=safe_q(st.p)
        st.to_csv(out/f'{m}_spatial_SD_error.csv',index=False)
        records=[]
        for tissue in TISSUES:
            for predictor in ('interval',m+'_'+tissue+'_RMSE'):
                response=m+'_'+tissue+'_SD'; names=[predictor,'AGE_X','CDR_X']+(['interval'] if predictor!='interval' else []); z=d[['Group',response]+names].dropna().copy();z['CDR_X']=np.searchsorted([.5,3,4.5,9.5,16],z.CDR_X,side='right'); v=z[[response]+names]-z.groupby('Group')[[response]+names].transform('mean'); X=v[names].to_numpy();Y=v[response].to_numpy(); est=[]
                for w in bootstrap_weights(z.Group,B,'pair',20261216):
                    sw=np.sqrt(w); est.append(np.linalg.lstsq(X*sw[:,None],Y*sw,rcond=None)[0][0])
                lo,hi,_,n=interval(est[1:]);records.append(dict(model=m,tissue=tissue,predictor=predictor,coefficient=est[0],CI_low=lo,CI_high=hi,p=pvalue(est[1:]),valid_bootstrap=n))
        fe=pd.DataFrame(records);fe['q']=safe_q(fe.p);fe.to_csv(out/f'{m}_SD_fixed_effects.csv',index=False)
        sdrows=[]
        for k in ('latent_SD','GM_SD','CSF_SD'):
            V=d[m+'_'+k].to_numpy(); est=[np.average(V,weights=w) for w in bootstrap_weights(d.Group,B,'pair',20261216)];lo,hi,_,n=interval(est[1:]);sdrows.append(dict(model=m,metric=k,estimate=est[0],CI_low=lo,CI_high=hi,valid_bootstrap=n))
        pd.DataFrame(sdrows).to_csv(out/f'{m}_sampling_SD.csv',index=False)
        # Joint within-person, covariate-adjusted correlation of latent SD with both image SDs.
        cols=[m+'_latent_SD',m+'_GM_SD',m+'_CSF_SD','interval','AGE_X','CDR_X']; sub=d[['Group']+cols].dropna(); a=sub[cols]-sub.groupby('Group')[cols].transform('mean'); V=a.iloc[:,:3].to_numpy(); Z=a.iloc[:,3:].to_numpy(); joint=[]
        for kind in ['pair','participant']:
            vectors=[]
            for w in bootstrap_weights(sub.Group,B,kind,20261216):
                sw=np.sqrt(w); A=Z*sw[:,None]; resid=V-Z@np.linalg.lstsq(A,V*sw[:,None],rcond=None)[0]; C=(resid*w[:,None]).T@resid; den=np.sqrt(C[0,0]*np.diag(C)[1:]); vectors.append(np.divide(C[0,1:],den,out=np.full(2,np.nan),where=den>0))
            joint.append(dict(model=m,weight=kind,**joint_test(np.asarray(vectors))))
        joint_rows.extend(dict(**row,link='latent_to_image') for row in joint)
        if m=='M3' and 'M2_probability' in d and d.target.nunique()==2:
            q=d[['Group','target','interval','AGE_X','CDR_X','M2_probability',m+'_GM_SD',m+'_CSF_SD']].dropna(); z=q[[m+'_GM_SD',m+'_CSF_SD']].to_numpy(); sigma=z.std(0)
            if (sigma>0).all() and len(q)>8:
                z=(z-z.mean(0))/sigma; prob=np.clip(q.M2_probability.to_numpy(),1e-6,1-1e-6); A=np.column_stack([np.ones(len(q)),z,q[['interval','AGE_X','CDR_X']].to_numpy(),np.log(prob/(1-prob))]); y=q.target.to_numpy(); v=[]
                for w in bootstrap_weights(q.Group,B,'pair',20261216):
                    try:
                        keep=w>0
                        if np.unique(y[keep]).size!=2 or np.linalg.matrix_rank(A[keep]*np.sqrt(w[keep,None]))<A.shape[1]:
                            v.append([np.nan,np.nan]); continue
                        fit=sm.GLM(y[keep],A[keep],family=sm.families.Binomial(),freq_weights=w[keep]).fit(maxiter=100)
                        b=fit.params[1:3]
                        cov=fit.cov_params()
                        valid=fit.converged and np.isfinite(fit.params).all() and np.isfinite(cov).all() and np.all(np.diag(cov)>0)
                        v.append(b if valid else [np.nan,np.nan])
                    except Exception: v.append([np.nan,np.nan])
                v=np.array(v); rec=[]
                for i,t in enumerate(TISSUES):
                    lo,hi,_,n=interval(v[1:,i]); rec.append(dict(tissue=t,OR=np.exp(v[0,i]),CI_low=np.exp(lo),CI_high=np.exp(hi),p=pvalue(v[1:,i]),valid_bootstrap=n))
                r=pd.DataFrame(rec);r['q']=safe_q(r.p);r.to_csv(out/'SD_progression_logistic.csv',index=False)
                joint_rows.append(dict(model=m,weight='pair',link='image_to_progression',**joint_test(v)))
            else:
                joint_rows.append(dict(model=m,weight='pair',link='image_to_progression',**joint_test(np.full((B+1,2),np.nan))))
    return pd.DataFrame(joint_rows)


def write_sd_joint(tables,out):
    """Adjust joint tests within weighting schemes."""
    from study_cross_stage import family_q
    nonempty=[x for x in tables if not x.empty]
    if not nonempty: return
    r=pd.concat(nonempty,ignore_index=True)
    if r.duplicated(['model','weight','link']).any(): raise ValueError('Duplicate SD joint tests')
    r['family_size']=r.weight.map({'pair':3,'participant':2})
    r['q']=np.nan
    for kind,idx in r.groupby('weight').groups.items():
        r.loc[idx,'q']=family_q(r.loc[idx,'p'],3 if kind=='pair' else 2)
    r.to_csv(out/'SD_joint_associations.csv',index=False)
    for m,q in r.groupby('model'):
        q[q.link=='latent_to_image'].to_csv(out/f'{m}_SD_joint.csv',index=False)
    q=r[r.link=='image_to_progression']
    if not q.empty: q.to_csv(out/'SD_progression_joint.csv',index=False)


def joint_test(v):
    v=np.asarray(v); obs=v[0]; b=v[1:]; b=b[np.isfinite(b).all(1)]
    if not np.isfinite(obs).all() or len(b)<3: return dict(T=np.nan,p=np.nan,valid_bootstrap=len(b),components=len(obs))
    cov=np.atleast_2d(np.cov(b,rowvar=False,ddof=1)); inv=np.linalg.pinv(cov,rcond=1e-10); t=float(obs@inv@obs); delta=b-obs; null=np.einsum('bi,ij,bj->b',delta,inv,delta)
    return dict(T=t,p=(1+np.count_nonzero(null>=t))/(len(null)+1),valid_bootstrap=len(b),components=len(obs))


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('results',type=Path); p.add_argument('output',type=Path); p.add_argument('--bootstrap',type=int,default=5000); p.add_argument('--skip-rolling',action='store_true'); p.add_argument('--skip-variability',action='store_true'); p.add_argument('--adaptation-results',type=Path,help='Held-out target-cohort results for joint SD FDR correction'); a=p.parse_args()
    if a.bootstrap<10: p.error('At least ten replicates')
    d,cl,im=joined_cases(a.results); out=a.output; out.mkdir(parents=True,exist_ok=False); demographic(d,out)
    if cl and d.target.nunique()==2:
        rows=[];diff=[]
        for name,q,kind in subsets(d):
            if len(q)==0 or q.target.nunique()<2: continue
            r,b=clinical_boot(q,cl,a.bootstrap,kind,name); rows+=r;diff+=b
        write_comparisons(rows,diff,out,'Table3_clinical_and_sensitivity');
        if 'Oracle' in cl and 'M0' in cl:
            z=pd.DataFrame(rows);z=z[(z.analysis=='all_pairs') & (z.weight=='pair')].pivot(index='metric',columns='model',values='estimate'); den=z['Oracle']-z['M0']; rel=z.subtract(z['M0'],axis=0).divide(den.replace(0,np.nan),axis=0);rel.to_csv(out/'relative_oracle_gain.csv')
        curves(d,cl,out,'pair'); curves(d,cl,out,'participant'); confusion(d,cl,out)
        if not a.skip_rolling and any(m in ('M1','M2','M3') for m in cl): rolling(d,[m for m in cl if m in ['M1','M2','M3']],out,a.bootstrap,True)
    if im:
        model=[m for m in im if m in (['M1','M2','M2FT'] if 'M2FT' in im else ['M1','M2','M3'])]
        if model:
            r,b=morph_boot(d,model,a.bootstrap,'pair','overall')
        else:
            r,b=[],[]
        if 'ObservedReference' in im:
            ref,_=morph_boot(d,['ObservedReference'],a.bootstrap,'pair','overall')
            r+=ref
        write_comparisons(r,b,out,'Table2_morphometry')
        if not a.skip_rolling and model: rolling(d,model,out,a.bootstrap,False)
        if not a.skip_variability:
            sd_tables=[variability(d,out,a.bootstrap)]
            if a.adaptation_results:
                nd,_,_=joined_cases(a.adaptation_results)
                target_out=out/'target_cohort';target_out.mkdir()
                sd_tables.append(variability(nd,target_out,a.bootstrap))
            write_sd_joint(sd_tables,out)
    (out/'analysis_info.json').write_text(json.dumps(dict(bootstrap=a.bootstrap,unit='participant',n_pairs=len(d),n_participants=int(d.Group.nunique()),events=int(d.target.sum())),indent=2)+'\n')
    print('Statistics and figures:',out)

if __name__=='__main__': main()
