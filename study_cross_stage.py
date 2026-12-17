# Author: Yi-Tien Li
# Revised: 2026-12-17
# https://hub.tmu.edu.tw/en/persons/yi-tien-li/
# Copyright (c) 2026. All rights reserved. See RIGHTS.md for applicable rights and terms.

"""Cross-stage associations using empirical influence functions.

Latent-to-image: joint standardized partial correlations (pooled model indicator
or paired changes). Image-to-clinical: the same frozen M2 classifier under both
image conditions, and six oriented clinical metric influence functions.
Covariance and centered null are estimated by participant-cluster bootstrap.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from study_statistics import joined_cases, bootstrap_weights, joint_test, interval, pvalue, safe_q

ENDPOINTS=['AUROC','AUPRC','pAUROC80','Brier_improvement','balanced_accuracy','F1','accuracy','sensitivity','specificity','precision']
LATENT=['latent_RMSE','latent_MAE']; IMAGE=['GM_RMSE','GM_MAE','GM_PCC','GM_PSNR','CSF_RMSE','CSF_MAE','CSF_PCC','CSF_PSNR']; SIGN=np.array([-1,-1,1,1,-1,-1,1,1])

class Influence:
    def __init__(self,y,p,cut):
        self.y=np.asarray(y,int); self.p=np.asarray(p,float); self.pred=self.p>=cut
        self.group=np.unique(-self.p,return_inverse=True)[1]; self.ng=self.group.max()+1
    def __call__(self,w):
        y,p,pr,g=self.y,self.p,self.pred,self.group; N=w.sum(); P=np.sum(w*y); Q=N-P
        if P<=0 or Q<=0:return np.full((len(y),len(ENDPOINTS)),np.nan)
        pos=np.bincount(g,weights=w*y,minlength=self.ng); neg=np.bincount(g,weights=w*(1-y),minlength=self.ng); T=np.cumsum(pos); F=np.cumsum(neg); prev=T-pos
        au=np.sum(neg*(prev+pos*.5))/(P*Q)
        dpos=(Q-F+.5*neg)/(P*Q)-au/P; dneg=(prev+.5*pos)/(P*Q)-au/Q
        da=np.where(y,dpos[g],dneg[g])
        denom=T+F; precision=np.divide(T,denom,out=np.zeros_like(T),where=denom>0); ap=(pos@precision)/P
        ap_pos=np.divide(pos*F,denom**2,out=np.zeros_like(T),where=denom>0); ap_neg=np.divide(-pos*T,denom**2,out=np.zeros_like(T),where=denom>0)
        dap=np.where(y,(precision+np.cumsum(ap_pos[::-1])[::-1]-ap)[g]/P,np.cumsum(ap_neg[::-1])[::-1][g]/P)
        # Partial ROC integral in weighted count coordinates; differentiate the interpolated boundary.
        f=.2; k=min(int(np.searchsorted(F,f*Q,side='right')),len(F)-1); r=f*Q-(F[k]-neg[k]); nk=neg[k]
        if nk<=0:return np.full((len(y),len(ENDPOINTS)),np.nan)
        a0=np.sum(neg[:k]*(prev[:k]+pos[:k]/2))+r*prev[k]+pos[k]*r*r/(2*nk); raw=a0/(P*Q)
        dx=np.zeros(len(T)); dx[:k]=np.cumsum(neg[:k][::-1])[::-1]-.5*neg[:k]+r; dx[k]=r*r/(2*nk)
        dy=np.full(len(T),f*(prev[k]+pos[k]*r/nk)); dy[:k]+=prev[:k]+pos[:k]/2-(prev[k]+pos[k]*r/nk); dy[k]-=pos[k]*r*r/(2*nk*nk)
        dpauc=np.where(y,dx[g]/(P*Q)-raw/P,dy[g]/(P*Q)-raw/Q)*.5/(.2-.5*.2**2)
        loss=(p-y)**2; db=-(loss-np.average(loss,weights=w))/N
        tp=np.sum(w*y*pr); tn=np.sum(w*(1-y)*~pr); fp=np.sum(w*(1-y)*pr); fn=np.sum(w*y*~pr)
        dsen=y*(pr-tp/P)/P; dspe=(1-y)*(~pr-tn/Q)/Q
        fden=2*tp+fp+fn; f1=2*tp/fden
        df=(2*y*pr-f1*(y+pr.astype(int)))/fden
        acc=(tp+tn)/N; dacc=((pr==y)-acc)/N
        prec=tp/(tp+fp) if tp+fp else 0.; dprec=pr*(y-prec)/(tp+fp) if tp+fp else np.zeros(len(y))
        return N*np.column_stack([da,dap,dpauc,db,(dsen+dspe)/2,df,dacc,dsen,dspe,dprec])


def corr(A,B,w,Z=None):
    A=np.asarray(A,float);B=np.asarray(B,float);V=np.column_stack([A,B]); n=A.shape[1]; keep=(w>0)
    if keep.sum()<3 or not np.isfinite(V[keep]).all():return np.full(n*B.shape[1],np.nan)
    W=w[keep]; V=V[keep]; z=np.ones((len(W),1)) if Z is None else np.column_stack([np.ones(len(W)),np.asarray(Z)[keep]])
    sw=np.sqrt(W); r=V-z@np.linalg.lstsq(z*sw[:,None],V*sw[:,None],rcond=None)[0]; C=(r*W[:,None]).T@r; sd=np.sqrt(np.maximum(np.diag(C),0)); den=sd[:n,None]*sd[None,n:]; return np.divide(C[:n,n:],den,out=np.full(den.shape,np.nan),where=den>1e-14).ravel()


def associations(d, mods, B, cohort, clinical):
    """Estimate pooled fidelity and paired-change vectors using common participant resamples."""
    L=np.stack([-d[[m+'_'+k for k in LATENT]].to_numpy(float) for m in mods])
    I=np.stack([d[[m+'_'+k for k in IMAGE]].to_numpy(float)*SIGN for m in mods])
    n=len(d); groups=d.Group; mod=np.repeat([0,1],n)[:,None]
    base=d[['AGE_X','CDR_X','interval']].to_numpy(float)
    result=[]; components=[]; endpoint_rows=[]
    if clinical:
        if d.target.nunique()!=2: raise ValueError('Clinical associations require both outcome classes')
        inf=[Influence(d.target,d[m+'_fixed_M2_probability'],float(d[m+'_fixed_M2_threshold'].iloc[0])) for m in mods]
        if not np.allclose(d[mods[0]+'_fixed_M2_threshold'],d[mods[1]+'_fixed_M2_threshold']): raise ValueError('Fixed M2 thresholds differ between image conditions')
    sets={'primary':[0,1,2,3,4,5],'without_pAUROC':[0,1,3,4,5],'plus_components':[0,1,2,3,4,5,6,7,8],'plus_precision':[0,1,2,3,4,5,6,7,8,9],'replace_summaries':[0,1,2,3,6,7,8,9],'balanced_accuracy_only':[0,1,2,3,4],'discrimination_Brier':[0,1,2,3]}
    for adjustment in ('primary','covariates','log_frequency','midrank','log_ratio'):
        X=L.copy(); Y=I.copy()
        if adjustment=='midrank':
            from scipy.stats import rankdata
            for V in (X,Y):
                for j in range(V.shape[-1]): V[:,:,j]=rankdata(V[:,:,j].ravel()).reshape(2,n)
        if adjustment=='log_ratio':
            X=-np.log(np.maximum(-X,1e-12))
            for j in (0,1,4,5): Y[:,:,j]=-np.log(np.maximum(-Y[:,:,j],1e-12))
        cov=base if adjustment=='covariates' else np.log(d.groupby('Group').Group.transform('size').to_numpy())[:,None] if adjustment=='log_frequency' else None
        pooled_cov=np.column_stack([mod,np.tile(cov,(2,1))]) if cov is not None else mod
        links=[('latent_to_image',LATENT,IMAGE)]+([('image_to_clinical',IMAGE,ENDPOINTS[:6])] if clinical else [])
        vectors={(e,link):[] for e in ('pooled','paired_change') for link,_,_ in links}
        endpoint_vectors={(k,e):[] for k in sets for e in ('pooled','paired_change')} if clinical and adjustment=='primary' else {}
        for w in bootstrap_weights(groups,B,'pair',20261216):
            fi=np.stack([f(w) for f in inf]) if clinical else None
            for est in ('pooled','paired_change'):
                pooled=est=='pooled'
                a=X.reshape(2*n,2) if pooled else X[1]-X[0]
                b=Y.reshape(2*n,8) if pooled else Y[1]-Y[0]
                ww=np.tile(w,2) if pooled else w
                Z=pooled_cov if pooled else cov
                vectors[(est,'latent_to_image')].append(corr(a,b,ww,Z))
                if clinical:
                    v=fi.reshape(2*n,len(ENDPOINTS)) if pooled else fi[1]-fi[0]
                    vectors[(est,'image_to_clinical')].append(corr(b,v[:,:6],ww,Z))
                    if adjustment=='primary':
                        for name,idx in sets.items():
                            endpoint_vectors[(name,est)].append(corr(b,v[:,idx],ww,Z))
        common=dict(cohort=cohort,contrast=mods[0]+'_to_'+mods[1],adjustment=adjustment)
        for est in ('pooled','paired_change'):
            for link,aa,bb in links:
                v=np.asarray(vectors[(est,link)])
                # Each coordinate corresponds to one explicitly defined metric pair.
                if link=='latent_to_image':
                    tissue_indices={'GM':[i*8+j for i in range(2) for j in range(4)],'CSF':[i*8+j for i in range(2) for j in range(4,8)]}
                else:
                    tissue_indices={'GM':list(range(4*6)),'CSF':list(range(4*6,8*6))}
                if est=='pooled':
                    # Tissue-specific fidelity tests plus two joint external links.
                    scopes=dict(tissue_indices)
                    if cohort=='External': scopes['Joint']=list(range(v.shape[1]))
                else:
                    scopes={'Joint':list(range(v.shape[1]))}
                for tissue,idx in scopes.items():
                    result.append(dict(**common,estimand=est,link=link,tissue=tissue,**joint_test(v[:,idx])))
                if est=='paired_change':
                    for k,(f,g) in enumerate((f,g) for f in aa for g in bb):
                        lo,hi,_,nb=interval(v[1:,k])
                        components.append(dict(**common,estimand=est,link=link,predictor=f,endpoint=g,association=v[0,k],CI_low=lo,CI_high=hi,p=pvalue(v[1:,k]),valid_bootstrap=nb))
        for (name,est),raw in endpoint_vectors.items():
            v=np.asarray(raw); nmetrics=len(sets[name])
            scopes={'GM':list(range(4*nmetrics)),'CSF':list(range(4*nmetrics,8*nmetrics))} if est=='pooled' else {'Joint':list(range(8*nmetrics))}
            for tissue,idx in scopes.items():
                endpoint_rows.append(dict(cohort=cohort,endpoint_set=name,estimand=est,tissue=tissue,**joint_test(v[:,idx])))
    return pd.DataFrame(result),pd.DataFrame(components),pd.DataFrame(endpoint_rows)


def family_q(values, planned):
    """BH adjustment for a defined family; absent or invalid tests contribute no rejection."""
    v=np.asarray(values,float)
    if len(v)>planned: raise ValueError('Too many tests in the FDR family')
    padded=np.concatenate([np.where(np.isfinite(v),v,1.),np.ones(planned-len(v))])
    q=safe_q(padded)[:len(v)]
    q[~np.isfinite(v)]=np.nan
    return q


def adjust_families(joint,components,endpoints):
    joint=joint.copy();components=components.copy();endpoints=endpoints.copy()
    joint['family_size']=joint.estimand.map({'pooled':8,'paired_change':3})
    joint['q']=np.nan
    for (_,est),idx in joint.groupby(['adjustment','estimand']).groups.items():
        joint.loc[idx,'q']=family_q(joint.loc[idx,'p'],8 if est=='pooled' else 3)
    components['family_size']=80; components['q']=np.nan
    for _,idx in components.groupby('adjustment').groups.items():
        components.loc[idx,'q']=family_q(components.loc[idx,'p'],80)
    if not endpoints.empty:
        endpoints['family_size']=7
        endpoints['q']=endpoints.groupby(['estimand','tissue']).p.transform(lambda x:family_q(x,7))
    return joint,components,endpoints


def export_results(joint,components,endpoints,out):
    r,t,e=adjust_families(joint,components,endpoints)
    r.to_csv(out/'cross_stage_joint.csv',index=False)
    t.to_csv(out/'cross_stage_components.csv',index=False)
    if not e.empty: e.to_csv(out/'cross_stage_endpoint_sensitivity.csv',index=False)
    q=r[r.adjustment=='primary']
    fig,ax=plt.subplots(figsize=(max(8,len(q)*1.15),5),constrained_layout=True)
    labels=[f'{z.cohort}\\n{z.estimand}\\n{z.link}\\n{z.tissue}' for z in q.itertuples()]
    ax.bar(np.arange(len(q)),q['T'])
    ax.set_xticks(np.arange(len(q)),labels,fontsize=7,rotation=35,ha='right');ax.set_ylabel('Omnibus T')
    for i,z in enumerate(q.itertuples()):
        if np.isfinite(z.T):ax.text(i,z.T,f'q={z.q:.3g}',ha='center',va='bottom',fontsize=8)
    fig.savefig(out/'cross_stage_joint.png',dpi=200);plt.close(fig)
    return r,t,e


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--bootstrap',type=int,default=5000)
    p.add_argument('--adaptation',action='store_true',help='Input contains held-out target-cohort results')
    p.add_argument('--adaptation-results',type=Path,help='Include held-out target-cohort results in the common FDR families')
    a=p.parse_args()
    if a.adaptation and a.adaptation_results: p.error('Specify a single target-cohort input')
    if a.bootstrap<10:p.error('At least ten replicates')
    d,_,_=joined_cases(a.results)
    cohort='NIFD' if a.adaptation else 'External'
    tables=[associations(d,['M2','M2FT'] if a.adaptation else ['M1','M2'],a.bootstrap,cohort,not a.adaptation)]
    if a.adaptation_results:
        nd,_,_=joined_cases(a.adaptation_results)
        tables.append(associations(nd,['M2','M2FT'],a.bootstrap,'NIFD',False))
    a.output.mkdir(parents=True,exist_ok=False)
    export_results(*(pd.concat([x[i] for x in tables],ignore_index=True) for i in range(3)),a.output)

if __name__=='__main__':main()
