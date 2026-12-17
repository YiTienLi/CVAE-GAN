# Data dictionary

## Windows visit manifest (private)

| Field | Definition |
|---|---|
| `visit` | Unique generic relative folder, e.g. `visits/sub-001_v01` |
| `Group` | Pseudonymous participant key, shared across visits |
| `Partition` | Training, Validating, Testing; constant within participant |
| `AGE` | Age at visit, years (retain recorded precision) |
| `GENDER` | Sex: 0 = female, 1 = male |
| `APOE` | Number of APOE ε4 alleles, 0/1/2 |
| `CDR` | CDR sum of boxes (CDR-SB), 0–18, increments of 0.5 |
| `ICV` | Recorded intracranial volume, mm³ (may be blank for scans awaiting preprocessing) |
| `RACE` | Race: 1 = Caucasian, 2 = Black, 3 = Asian |
| `T1_path` | Absolute path to the authorized source NIfTI, private to Windows |

`visit_info.csv` retains the clinical fields and the calculated ICV. `volumes.csv` records GM, WM, CSF and ICV in mm³.  

## Server pair manifest

`case,Partition,Split_Index,Group,X,Y,AGE_X,AGE_Y,GENDER,APOE,CDR_X,CDR_Y,ICV_X,ICV_Y,RACE`. X and Y are relative visit directories. X precedes Y. Training and validation partitions have separate consecutive numbered blocks and disjoint participants. The cohort index uses `Split_Index,Row_Index,case`. The model defines progression as an increase in CDR-SB stage class; class lower boundaries are 0, 0.5, 3, 4.5, 9.5, 16. The condition vector has nine components: elapsed years, age scaling `(AGE_X−50)/10`, sex, APOE count, baseline CDR class, baseline ICV divided by 1494388.967, and three one-hot race indicators in the order Caucasian, Black, Asian. Oracle uses follow-up morphometry only as a reference model.

## Image geometry and intensity

- Native T1: NIfTI, stays on the Windows PC.
- Study VBM: 121×145×121, 1.5 mm isotropic; GM, WM, CSF maps in common grid.
- MATLAB `vbm_*` are modulated/smoothed before the ICV scaling. `smwm* = vbm_* / (ICV/1494388.967)`.
- The model loader divides the cropped maps by the ICV factor once. Store `vbm_*` maps before that normalization.
- `prepare.py` swaps axes 0/1 and reverses the first output axis to produce `(N,145,121,121,3)` in GM, WM, CSF order; loader crops `[7:135,12:108,:112]` and selects GM/CSF. Shape: `(N,128,96,112,2)`. NIfTI export uses the corresponding transformed affine.
- `patient_info_{partition}_{split}.npy`: numeric `(N,10)` with columns `Group_numeric, AGE_X, AGE_Y, GENDER, APOE, CDR_X, CDR_Y, ICV_X, ICV_Y, RACE`. Rows correspond exactly to X/Y arrays. Preserve participant identity consistently across blocks. Pair ordering determines stateless sampling.

## Model outputs

M0 baseline GM/CSF (2 channels); M1 and M2 baseline and future GM/CSF (4 channels); M3 baseline, stochastic future mean, training-scaled SD (6 channels); Oracle baseline and observed follow-up (4 channels). M3 image SD for analysis is the unscaled sample SD of eight draws (ddof=1); the scale is used only in Phase 2 inputs. The deterministic decoder-input code provides the M2/M3 central latent fidelity comparison. `predictions_<model>.csv` stores the probability, threshold, predicted class, label and private pair key. `morphometry_<model>.csv` contains per-tissue image metrics, decoder-input latent RMSE/MAE and relevant SD quantities. `maps/<case>/observed.npz` stores observed baseline, follow-up and delta; each model NPZ stores future, delta, absolute error and M3 SD. `morphometry_ObservedReference.csv` contains the reconstruction fidelity of the adapter-transformed observed follow-up code decoded through the fixed network, evaluated against the observed follow-up MRI.

## Anatomical resources

`templates/TPM1_3.nii` (121 × 145 × 121 × 3, GM/WM/CSF probabilities) and `templates/Brain_Labels.nii` (121 × 145 × 121, integer AAL labels 0–116) use the same 1.5-mm grid. `prepare_templates.py` swaps axes 0 and 1 and reverses the new first axis. The generated arrays are 145 × 121 × 121 × 3 (float32 tissue probabilities) and 145 × 121 × 121 × 116 (uint8 one-hot binary anatomical masks). Channel 0 corresponds to AAL label 1, and channel 115 corresponds to label 116. Background is excluded. Model loaders crop `[7:135,12:108,:112]` once. Each regional MSE is averaged over its mask; nonempty regions contribute equally.
