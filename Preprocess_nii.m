% Author: Yi-Tien Li
% Revised: 2026-12-17
% https://hub.tmu.edu.tw/en/persons/yi-tien-li/
% Copyright (c) 2026. All rights reserved. See RIGHTS.md for applicable rights and terms.

function volumes = Preprocess_nii(t1, template)
assert(exist('spm','file') > 0 && exist('MRIread','file') > 0 && exist('MRIwrite','file') > 0);
[ok, t] = fileattrib(t1); assert(ok);
[ok, ref] = fileattrib(template); assert(ok);
[folder, name, ext] = fileparts(t.Name);
assert(strcmpi(ext,'.nii') && ~isempty(name));
assert(numel(dir(fullfile(folder,'*.nii'))) == 1, 'Use a clean visit directory.');
previous = pwd;
restore = onCleanup(@() cd(previous));
spm_path = spm('Dir');
spm('defaults','FMRI');
spm_jobman('initcfg');
cd(folder);
AnatFile = {t.Name};
matlabbatch{1}.spm.spatial.preproc.channel.vols{1} = AnatFile{1};
matlabbatch{1}.spm.spatial.preproc.channel.biasreg = 0.001;
matlabbatch{1}.spm.spatial.preproc.channel.biasfwhm = 60;
matlabbatch{1}.spm.spatial.preproc.channel.write = [0 1];
matlabbatch{1}.spm.spatial.preproc.tissue(1).tpm = {[spm_path '/tpm/TPM.nii,1']};
matlabbatch{1}.spm.spatial.preproc.tissue(1).ngaus = 1;
matlabbatch{1}.spm.spatial.preproc.tissue(1).native = [1 1];
matlabbatch{1}.spm.spatial.preproc.tissue(1).warped = [1 1];
matlabbatch{1}.spm.spatial.preproc.tissue(2).tpm = {[spm_path '/tpm/TPM.nii,2']};
matlabbatch{1}.spm.spatial.preproc.tissue(2).ngaus = 1;
matlabbatch{1}.spm.spatial.preproc.tissue(2).native = [1 1];
matlabbatch{1}.spm.spatial.preproc.tissue(2).warped = [1 1];
matlabbatch{1}.spm.spatial.preproc.tissue(3).tpm = {[spm_path '/tpm/TPM.nii,3']};
matlabbatch{1}.spm.spatial.preproc.tissue(3).ngaus = 2;
matlabbatch{1}.spm.spatial.preproc.tissue(3).native = [1 1];
matlabbatch{1}.spm.spatial.preproc.tissue(3).warped = [1 1];
matlabbatch{1}.spm.spatial.preproc.tissue(4).tpm = {[spm_path '/tpm/TPM.nii,4']};
matlabbatch{1}.spm.spatial.preproc.tissue(4).ngaus = 3;
matlabbatch{1}.spm.spatial.preproc.tissue(4).native = [1 1];
matlabbatch{1}.spm.spatial.preproc.tissue(4).warped = [1 1];
matlabbatch{1}.spm.spatial.preproc.tissue(5).tpm = {[spm_path '/tpm/TPM.nii,5']};
matlabbatch{1}.spm.spatial.preproc.tissue(5).ngaus = 4;
matlabbatch{1}.spm.spatial.preproc.tissue(5).native = [1 1];
matlabbatch{1}.spm.spatial.preproc.tissue(5).warped = [1 1];
matlabbatch{1}.spm.spatial.preproc.tissue(6).tpm = {[spm_path '/tpm/TPM.nii,6']};
matlabbatch{1}.spm.spatial.preproc.tissue(6).ngaus = 2;
matlabbatch{1}.spm.spatial.preproc.tissue(6).native = [0 0];
matlabbatch{1}.spm.spatial.preproc.tissue(6).warped = [0 0];
matlabbatch{1}.spm.spatial.preproc.warp.mrf = 1;
matlabbatch{1}.spm.spatial.preproc.warp.cleanup = 1;
matlabbatch{1}.spm.spatial.preproc.warp.reg = [0 0.001 0.5 0.05 0.2];
matlabbatch{1}.spm.spatial.preproc.warp.affreg = 'eastern';
matlabbatch{1}.spm.spatial.preproc.warp.fwhm = 0;
matlabbatch{1}.spm.spatial.preproc.warp.samp = 3;
matlabbatch{1}.spm.spatial.preproc.warp.write = [1 1];

spm_jobman('run',matlabbatch);
clear matlabbatch
tissueFile = cell(3,1);
raw_tissueFile = cell(3,1);
tissues = {'GM','WM','CSF'};
volumes = struct();
for k = 1:3
    suffix = [num2str(k) name ext];
    tissueFile{k} = {fullfile(folder, ['rc' suffix])};
    raw_tissueFile{k} = fullfile(folder, ['c' suffix]);
    native = MRIread(raw_tissueFile{k});
    MRIwrite(native, ['m' tissues{k} '.nii']);
    volumes.(tissues{k}) = nnz(native.vol > 0.5) * prod(native.volres);
end
volumes.ICV = volumes.GM + volumes.WM + volumes.CSF;
assert(isfinite(volumes.ICV) && volumes.ICV > 0);
matlabbatch{1}.spm.tools.dartel.warp1.images = tissueFile;
matlabbatch{1}.spm.tools.dartel.warp1.settings.rform = 0;
matlabbatch{1}.spm.tools.dartel.warp1.settings.param(1).its = 3;
matlabbatch{1}.spm.tools.dartel.warp1.settings.param(1).rparam = [4 2 1e-06];
matlabbatch{1}.spm.tools.dartel.warp1.settings.param(1).K = 0;
matlabbatch{1}.spm.tools.dartel.warp1.settings.param(1).template = {ref.Name};
matlabbatch{1}.spm.tools.dartel.warp1.settings.param(2).its = 3;
matlabbatch{1}.spm.tools.dartel.warp1.settings.param(2).rparam = [2 1 1e-06];
matlabbatch{1}.spm.tools.dartel.warp1.settings.param(2).K = 0;
matlabbatch{1}.spm.tools.dartel.warp1.settings.param(2).template = {ref.Name};
matlabbatch{1}.spm.tools.dartel.warp1.settings.param(3).its = 3;
matlabbatch{1}.spm.tools.dartel.warp1.settings.param(3).rparam = [1 0.5 1e-06];
matlabbatch{1}.spm.tools.dartel.warp1.settings.param(3).K = 1;
matlabbatch{1}.spm.tools.dartel.warp1.settings.param(3).template = {ref.Name};
matlabbatch{1}.spm.tools.dartel.warp1.settings.param(4).its = 3;
matlabbatch{1}.spm.tools.dartel.warp1.settings.param(4).rparam = [0.5 0.25 1e-06];
matlabbatch{1}.spm.tools.dartel.warp1.settings.param(4).K = 2;
matlabbatch{1}.spm.tools.dartel.warp1.settings.param(4).template = {ref.Name};
matlabbatch{1}.spm.tools.dartel.warp1.settings.param(5).its = 3;
matlabbatch{1}.spm.tools.dartel.warp1.settings.param(5).rparam = [0.25 0.125 1e-06];
matlabbatch{1}.spm.tools.dartel.warp1.settings.param(5).K = 4;
matlabbatch{1}.spm.tools.dartel.warp1.settings.param(5).template = {ref.Name};
matlabbatch{1}.spm.tools.dartel.warp1.settings.param(6).its = 3;
matlabbatch{1}.spm.tools.dartel.warp1.settings.param(6).rparam = [0.25 0.125 1e-06];
matlabbatch{1}.spm.tools.dartel.warp1.settings.param(6).K = 6;
matlabbatch{1}.spm.tools.dartel.warp1.settings.param(6).template = {ref.Name};
matlabbatch{1}.spm.tools.dartel.warp1.settings.optim.lmreg = 0.01;
matlabbatch{1}.spm.tools.dartel.warp1.settings.optim.cyc = 3;
matlabbatch{1}.spm.tools.dartel.warp1.settings.optim.its = 3;

matlabbatch{end+1}.spm.tools.dartel.mni_norm.template = {ref.Name};
matlabbatch{end}.spm.tools.dartel.mni_norm.data.subj.flowfield(1) = cfg_dep('Run Dartel (existing Templates): Flow Fields', substruct('.','val', '{}',{1}, '.','val', '{}',{1}, '.','val', '{}',{1}, '.','val', '{}',{1}), substruct('.','files', '()',{':'}));
matlabbatch{end}.spm.tools.dartel.mni_norm.data.subj.images = raw_tissueFile;

matlabbatch{end}.spm.tools.dartel.mni_norm.vox = [1.5 1.5 1.5];
matlabbatch{end}.spm.tools.dartel.mni_norm.bb = [-90 -126 -72
90 90 108];
matlabbatch{end}.spm.tools.dartel.mni_norm.preserve = 1;
matlabbatch{end}.spm.tools.dartel.mni_norm.fwhm = [4 4 4];


spm_jobman('run',matlabbatch);
for k = 1:3
    source = ['smwc' num2str(k) name ext];
    m = MRIread(source);
    MRIwrite(m, ['vbm_' tissues{k} '.nii']);
    m.vol = m.vol / (volumes.ICV / 1494388.967);
    MRIwrite(m, ['smwm' tissues{k} '.nii']);
end
writetable(struct2table(volumes),'volumes.csv');
end
