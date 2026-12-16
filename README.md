# Time-conditioned brain morphometry and cognitive progression

This research implementation generates future grey matter (GM) and cerebrospinal fluid (CSF) maps from baseline MRI and estimates progression over a specified interval. It includes MRI preprocessing, generator and bridge training, optional bridge adaptation, classifier training and inference.

## Intellectual property and access

All rights reserved.

The technology described in this repository involves patents owned by Taipei Medical University (US 12,144,638 B2 and Taiwan I807972) and exclusively licensed to DeepRad.AI Inc.

Requests for research access should be directed to the corresponding author. Access and use are subject to applicable institutional approvals and licensing agreements. Commercial use requires separate authorization from the relevant rights holders.

## Run the public example

Use a clean Linux environment with Python 3.12. The example starts with synthetic tissue maps. No clinical files, institutional checkpoints, MATLAB installation or network services are needed after package installation. Run commands from this directory.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
export TF_USE_LEGACY_KERAS=1 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1
python smoke.py
python smoke.py --networks
```

The first check reads five pairs and compares all 30 NIfTI maps with the converted arrays. The second also builds temporary random networks, runs M0, M1, M2, M3 and Oracle on the held-out pair, and checks the eight-draw statistics and channel order against NumPy. Expect a PASS line for each model. Allow several minutes on CPU and at least 1 GB of temporary disk space. The GitHub workflow runs these checks.

### Train and reload M3 on synthetic data

Use a fresh output directory for each run. The following commands exercise a full-size classifier with a randomly initialized, frozen Phase 1 model. Training uses more memory than inference. The example has two training pairs, two validation pairs and one test pair. Its probabilities have no clinical interpretation.

```bash
python smoke.py --demo ../demo
python progression.py ../demo/arrays M3 --epochs 1 --out ../demo/M3
python infer.py ../demo/arrays M3 --predictor ../demo/M3/predictor.h5 --scale ../demo/M3/scale.npz --cutoff "$(cat ../demo/M3/threshold.txt)" --maps --out ../demo/results
```

Inspect `../demo/results/predictions.csv` for one probability and a binary prediction. The map archive contains `mean` and unscaled `sd` arrays of shape (1, 128, 96, 112, 2) in GM, CSF order. The scalar per pair in `latent_sd` is the root mean square of 64 decoder-input sample SDs. To regenerate the mathematical phantoms independently, run `python synthetic.py ../phantoms`.

## Prepare authorized data privately

1. Convert DICOM to NIfTI if necessary. Place one uncompressed T1 NIfTI in each clean visit directory. In MATLAB, add SPM12 with DARTEL, FreeSurfer MRIread and MRIwrite, and this repository to the path. Run `volumes = Preprocess_nii(t1, template)` with the T1 filename and a compatible existing DARTEL template. Use the returned ICV in mm³. Processing includes segmentation, modulation and 4 mm smoothing.
2. Supply three unscaled maps per visit named `vbm_GM.nii`, `vbm_WM.nii` and `vbm_CSF.nii` or their .nii.gz equivalents. All must share a 121 × 145 × 121 grid at 1.5 mm.
3. Use the exact headers in [example/pairs.csv](example/pairs.csv). X and Y are visit directories relative to the CSV. AGE_X and AGE_Y are ages in years, GENDER is the binary sex code, APOE is the ε4 allele count, CDR_X and CDR_Y are CDR-SB scores, ICV_X and ICV_Y are volumes in mm³ and RACE uses three integer categories (1–3). Keep coding consistent with the chosen weights. For repeated pairs include a private random Group key common to visits of the same person. Without it each pair is treated as independent. Keep participants disjoint across Training, Validating and Testing. Each partition starts at Split_Index 0.
4. Run `python prepare.py example/pairs.csv ../arrays` with the appropriate CSV and a new destination. The converter swaps the first two axes and reverses the first output axis. Loaders crop to 128 × 96 × 112, select GM and CSF and divide each visit by ICV / 1494388.967 once.

## Train on private arrays

Use an absolute path for CVAE_ROOT. Set N_SPLITS to the number of consecutive, matched training and validation blocks (default 20). Place the authorized spatial arrays TPM1_3.npy and Brain_Labels.npy and trusted frozen brain-age weights brain_age.npy in this directory. The brain-age array uses pickle and must come from a trusted source. These auxiliary inputs are required for full generator training. Plan for a high-memory GPU and sufficient local storage for model and latent caches.

```bash
export CVAE_ROOT="$(realpath ../arrays)"
export N_SPLITS=1
python cvae.py
python bridge.py 0 4
```

The bridge arguments identify the selected generator split and zero-based epoch. The example above uses split 00 and epoch 004. Choose a saved checkpoint using validation results. The bridge fits a decoder adapter and a denoiser with 200 diffusion timesteps and 50 reverse steps. Its selected weights and normalization paths are recorded in `Output_model_Diff_ShallowUncond_BridgeCalibratedFinal/meta/run_result.json`. Keep this file and all referenced paths together privately.

| Model | Imaging inputs in addition to baseline GM and CSF | Channels |
|---|---|---|
| M0 | None | 2 |
| M1 | CVAE-GAN future maps | 4 |
| M2 | Deterministic bridge future maps | 4 |
| M3 | Mean future maps and rescaled voxelwise SD from the same eight stochastic draws | 6 |
| Oracle | Observed follow-up maps for reference | 4 |

Each model also receives the interval, baseline age, sex, APOE, baseline CDR class, relative ICV and three race indicators. Progression denotes an increase in CDR-SB class, with lower bounds 0, 0.5, 3, 4.5, 9.5 and 16. Only Oracle reads follow-up images for classification.

```bash
python progression.py "$CVAE_ROOT" M0 --out ../M0
GEN=$(python -c 'import json,os; print(json.load(open(os.path.join(os.environ["CVAE_ROOT"],"Output_model_Diff_ShallowUncond_BridgeCalibratedFinal/meta/run_result.json")))["M1_base_generator"])')
python progression.py "$CVAE_ROOT" M1 --generator "$GEN" --out ../M1
python progression.py "$CVAE_ROOT" M2 --out ../M2
python progression.py "$CVAE_ROOT" M3 --out ../M3
python progression.py "$CVAE_ROOT" Oracle --out ../Oracle
```

All classifiers start with random weights. The common defaults are Adam with initial learning rate 0.0001, decay factor 0.85 per epoch, batch size 2, up to five epochs and patience 2. A weighted binary cross-entropy loss includes a pairwise ranking term targeting a 5% contribution. Selection orders validation checkpoints by average precision, then AUROC, then lower log loss. The F1 threshold comes from the selected validation epoch. Training and selection use only Training and Validating blocks.

M3 computes the voxelwise sample SD with divisor 7. Separate training factors for GM and CSF divide the RMS deterministic change by the RMS sampling SD over nonzero baseline brain voxels. The deterministic map supplies the scale reference only. Keep scale.npz with the selected M3 weights. Draws use stateless seeds tied to partition, block and row. Preserve ordering across runs.

## Inference and evaluation

```bash
python infer.py "$CVAE_ROOT" M3 --predictor ../M3/predictor.h5 --scale ../M3/scale.npz --cutoff "$(cat ../M3/threshold.txt)" --split 0 --maps --out ../predictions
```

Specify additional block numbers after --split as needed. For other models omit --scale and change the model and checkpoint. M1 also needs --generator. Omit --maps for M0 and Oracle. To export only Phase 1 maps for M1–M3, omit --predictor, --scale and --cutoff. Use --validation in place of --cutoff to evaluate validation blocks.

For a held-out cohort with both outcomes, prepare a private CSV containing split,row,target with zero-based block and row indices. Run `python metrics.py ../predictions/predictions.csv ../labels.csv --threshold "$(cat ../M3/threshold.txt)"`. The script uses raw probabilities for Brier score, average precision, AUROC and standardized partial AUROC at specificity ≥80%. The single synthetic test pair exercises inference only.

Optional adaptation uses a separate target array directory prepared with the same schema. Run `python adapt.py --root "$CVAE_ROOT" --data ../target --stage train` to update only the denoiser. Then use --stage test for deterministic evaluation or --stage test --with-sd for eight-draw mean and SD evaluation. Keep the held-out partition separate until selection is complete.
