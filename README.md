# Synthetic time-conditioned future brain morphometry improves prediction of cognitive progression

<p align="center">
  <img src="framework.png" width="900" alt="Model architecture">
</p>
<p align="center">
  <b>Figure 1.</b> Overview of the proposed framework.
</p>

<p align="center">
  <img src="framework_latent.png" width="900" alt="Model architecture">
</p>
<p align="center">
  <b>Figure 2.</b> Latent optimization of the pretrained CVAE–GAN.
</p>


## Workflow and installation

| Stage | Environment | Entry point | Output |
|---|---|---|---|
| Clinical matching | Python | `match_clinical.py` | Visit manifest |
| MRI preprocessing | Windows, MATLAB R2020a, SPM12/DARTEL, MRIread/MRIwrite | `windows_preprocess.py`, `Preprocess_nii.m` | GM/WM/CSF NIfTI, ICV, visit metadata |
| Longitudinal pairing | Linux, Python 3.7.13 | `build_pairs.py` | Pair table |
| Array preparation | Linux, Python | `prepare.py` | X/Y and clinical NPY arrays |
| Phase 1 | TensorFlow 2.2.0, GPU | `cvae.py`, `bridge.py` | Generator, decoder adapter, latent bridge |
| Phase 2 | TensorFlow 2.2.0, GPU | `progression.py` | M0–M3 and prognostic reference classifiers |
| Target-cohort adaptation | TensorFlow 2.2.0, GPU | `adapt.py` | Adapted bridge |
| Inference | TensorFlow 2.2.0, GPU | `study_eval.py` | Maps, fidelity metrics and probabilities |
| Statistical analysis | Python | `study_statistics.py`, `study_cross_stage.py`, `study_spatial.py` | Tables, comparisons, curves and maps |
| Table export | Python | `export_tables.py` | Excel workbook |

Use Python 3.7.13 and TensorFlow 2.2.0 with compatible CUDA/cuDNN for model training and inference. Install `requirements.txt` in an authorized isolated environment. For the CPU example workflow, use Python 3.12 and `requirements-ci.txt`.

```bash
python -m pip install -r requirements.txt
python -m pip check
```

See [Data dictionary](DATA_DICTIONARY.md) for metadata, condition vectors, image geometry and array layout. See [Data access](DATA_SOURCES.md) and [Rights](RIGHTS.md) for research access and intellectual property. All paths below are examples; replace `/study` with your working directory. Use new output folders for successive runs.

## 1. Clinical variables and MRI preprocessing (Windows)

`match_clinical.py` accepts examinations with `participant,scan_id,scan_date,AGE,GENDER,APOE,RACE,Partition,T1_path` and assessments with `participant,assessment_date,CDR`. Dates use ISO format. It matches the nearest eligible clinical assessment within three months. Alternatively, provide the matched data in the format of `visits.example.csv`. Assign participant-disjoint Training, Validating and Testing partitions. For already matched examinations, `python build_visit_manifest.py /study/matched.csv /study/visits.csv` creates the visit manifest from `participant,scan_id,Partition,AGE,GENDER,APOE,CDR,RACE,T1_path`.

```powershell
py -3 match_clinical.py C:/study/examinations.csv C:/study/assessments.csv C:/study/visits.csv
```

Install MATLAB R2020a, SPM12 including DARTEL, MRIread/MRIwrite and their supporting functions; use the supplied `templates/TPM1_3.nii`. Set `matlab`, `spm`, `freesurfer_matlab`, `template`, `visits_csv`, `work` and `transfer_zip` in a copy of `windows.example.json`; leave `template` null to use the supplied template. The visit manifest includes local NIfTI paths. For a single scan, MATLAB accepts `Preprocess_nii(T1_path, template_path)`.

```powershell
py -3 windows_preprocess.py C:/study/windows.json --stage preflight --confirm-local-authorized-use
py -3 windows_preprocess.py C:/study/windows.json --stage preprocess --confirm-local-authorized-use
py -3 windows_preprocess.py C:/study/windows.json --stage export --confirm-local-authorized-use
```

The first command records dependencies; the second writes per-examination `vbm_GM.nii`, `vbm_WM.nii`, `vbm_CSF.nii`, `volumes.csv` and MATLAB logs. The third exports the VBM transfer ZIP with `visit_info.csv`. Transfer that ZIP to the server. The supplied three-tissue study template is used for registration; segmentation uses `SPM12/tpm/TPM.nii`. A T1 NIfTI is required.

## 2. Pair construction and arrays (Linux)

Configure `server.example.json` with `staged` (VBM transfer ZIP), `work` (new output directory), `study_root` and `pairing_rules`. The pairing rules JSON sets partition block counts and random seed. The workflow constructs eligible longitudinal pairs within each participant or uses a supplied pair plan. `prepare.py` converts the 1.5-mm VBM maps to the study array axes. The model loader applies ICV normalization and cropping.

```bash
python server_pipeline.py /study/server.json --stage import --confirm-local-authorized-use
python server_pipeline.py /study/server.json --stage arrays --confirm-local-authorized-use
```

Standalone commands for already preprocessed visit directories and a visit table:

```bash
python build_pairs.py /study/visits.csv /study/pairs.csv --rules pairing.example.json
python prepare.py /study/pairs.csv /study/arrays
```

Outputs include `pairs.csv`, `master_paired_summary.csv`, partition index CSVs, `patient_info_{partition}_{split}.npy`, `current_data/{partition}/patient_img_{partition}_X_{split}.npy` and corresponding `future_data` Y arrays. Pair metadata rows and the X/Y array rows share the same order.

## Anatomical templates

The supplied NIfTI files are `templates/TPM1_3.nii` and `templates/Brain_Labels.nii`. To generate their NumPy representations separately:

```bash
python prepare_templates.py --out /study/assets
```

The output contains `TPM1_3.npy` (145 × 121 × 121 × 3), `Brain_Labels.npy` (145 × 121 × 121 × 116 binary one-hot masks), and `template_metadata.json`. The background label has no mask channel. The model loader applies the spatial crop once; each nonempty anatomical mask contributes equally to the regional loss. Third-party resources retain their original terms (see RIGHTS.md).

## 3. Train Phase 1 and Phase 2

### Auxiliary brain-age regressor

Brain-age consistency is optional in the distributed training implementation and is disabled by default. To enable the brain-age consistency objective described in the manuscript, specify `--brain-age-weights /study/assets/brain_age.npy`. The pretrained regressor remains fixed during CVAE–GAN optimization. Its architecture, forward computation and Huber loss are implemented in `cvae.py`. The NPY file contains ordered Keras weight arrays for the specified architecture and is available through authorized research access (see [Rights](RIGHTS.md)). Phase 2 training and inference do not require the regressor.

### Training commands

Provide participant-disjoint development arrays. The training wrapper generates `TPM1_3.npy` and `Brain_Labels.npy` from the supplied NIfTI resources in the training directory. Training and validation use both progression classes. Model selection uses development validation results.

```bash
python train_study.py --source-arrays /study/arrays --run-root /study/training --stage cvae --confirm-local-authorized-use
```

This command trains the conditional VAE-GAN without the optional brain-age consistency objective and writes generator/discriminator checkpoints and validation losses. To use the manuscript's brain-age consistency objective, start a new training run with the authorized weights:

```bash
python train_study.py --source-arrays /study/arrays --run-root /study/training_bio --stage cvae --brain-age-weights /study/assets/brain_age.npy --confirm-local-authorized-use
```

Use `/study/training_bio` for subsequent stages of that run. `cvae_training_settings.json` records the objective and number of epochs. Identify the validation-selected generator split and epoch, then set `SPLIT` and `EPOCH` in the shell:

```bash
python train_study.py --source-arrays /study/arrays --run-root /study/training --stage bridge --generator-split "$SPLIT" --generator-epoch "$EPOCH" --confirm-local-authorized-use
python train_study.py --source-arrays /study/arrays --run-root /study/training --stage progression --epochs 5 --samples 8 --confirm-local-authorized-use
```

`bridge.py` trains the decoder adapter and latent Brownian bridge. `progression.py` trains the classifier for each model independently, writes validation results, selects the checkpoint and maximum-F1 threshold, and stores M3's training-derived SD scale. The progression wrapper writes `/study/training/checkpoints.json`. M3 uses eight stochastic draws by default, with voxelwise sample SD calculated using N−1 degrees of freedom. Set `--samples N` on `train_study.py --stage progression` or on `progression.py` to change the count (2–99). The training-derived scale, route and count are saved together in `scale.npz` and the checkpoint configuration. Inference uses the recorded training count unless explicitly overridden. A different count for an existing classifier requires `--allow-sampling-override` and is intended for sampling sensitivity analyses; the original training SD scale is retained. For manuscript-method training, enable brain-age consistency and use eight draws.

| Model | Phase 2 image channels |
|---|---|
| M0 | Baseline GM and CSF |
| M1 | Baseline and CVAE-GAN future GM/CSF |
| M2 | Baseline and deterministic bridge future GM/CSF |
| M3 | Baseline, eight-draw mean future GM/CSF and voxelwise sampling SD |
| Oracle | Baseline and observed future GM/CSF |

For target-cohort adaptation, provide target training/validation arrays separately from the held-out target test partition. Run `python adapt.py --help` for the adaptation input structure, training controls and output locations. The adaptation program updates the latent bridge using the target development partition.

```bash
python adapt.py --root /study/training --data /study/target_arrays --run bridge --stage train
```

## 4. Inference

Use `checkpoints.json` produced by training or populate `checkpoints.example.json` with authorized trained files, the M1 generator, validation thresholds and the M3 training-derived scale (eight-draw route `mean8_sd7`). Paths in the configuration may be absolute or relative to the JSON file. Leave `tpm` as null to use the supplied anatomical NIfTI template. To package existing checkpoints and run inference without training, follow the [authorized access guide](AUTHORIZED_ACCESS.md). Supply the model root, test arrays and partition index. The optional pair manifest provides the NIfTI coordinate reference.

```bash
python study_eval.py --arrays /study/test_arrays --weights-root /study/training --config /study/training/checkpoints.json --index /study/test_arrays/testing_index.csv --manifest /study/test_pairs.csv --out /study/evaluation --maps --confirm-local-authorized-use
```

Select a subset with `--models M0 Oracle` or `--models M1 M2 M3`. The output contains `cases.csv`, `predictions_<model>.csv`, `morphometry_<model>.csv`, `morphometry_ObservedReference.csv`, latent metrics, sampling SD and `maps/<case>/*.npz`. Observed-reference fidelity compares the decoded adapter-transformed observed follow-up code with the observed follow-up MRI. For target-cohort evaluation, select `--models M1 M2 M2FT M3FT --phase1-only --adapted <checkpoint>` and supply the held-out target arrays. `--mode validating --select-thresholds` selects classification thresholds on validation data.

## 5. Statistical analyses, figures and tables

Use the evaluation partition for cohort estimates. Each evaluation table is joined by `case`. The primary comparisons use 5,000 paired participant-cluster bootstrap resamples. The programs write CSV estimates, confidence intervals, paired differences, P and q values, plot coordinates and figures.

```bash
python study_statistics.py /study/evaluation /study/statistics --bootstrap 5000 --adaptation-results /study/target_evaluation
python study_cross_stage.py /study/evaluation /study/cross_stage --bootstrap 5000 --adaptation-results /study/target_evaluation
python study_spatial.py /study/evaluation /study/spatial --voxel-tests
python export_tables.py /study/statistics /study/statistical_tables.xlsx
```

`study_statistics.py` produces demographics, morphometry and clinical metric tables, ROC/PR, calibration and decision curves, confusion matrices, rolling-window and sensitivity analyses, and sampling-variability summaries. `study_cross_stage.py` calculates pooled tissue-specific fidelity and joint paired-change associations using the actual observed follow-up MRI as the morphometric reference. The common FDR families contain eight pooled tests (six tissue-specific tests and two joint external links), three joint paired-change tests and 80 metric-specific paired-change associations. The six clinical endpoints and six alternative endpoint sets are evaluated. `--adaptation-results` combines the external and target-cohort tests in their common families; `--adaptation` selects a target-cohort-only input. For a single-cohort run, omit `--adaptation-results`; unavailable members of a planned FDR family are assigned P = 1 for adjustment only. The SD analyses include the joint GM/CSF logistic test and individual odds ratios; joint tests are adjusted within weighting schemes. Calibration uses ten weighted equal-frequency bins for equal-participant analysis. `study_spatial.py` exports observed and predicted morphometry, change/error/SD maps and group contrasts. `import_evaluation_tables.py --help` describes the schema for importing per-case numerical evaluation tables. The Excel export groups tabular output into worksheets.

## 6. Run the example

The example contains selected longitudinal examinations from four participants, six pairs, both clinical outcomes, visit-level GM/WM/CSF maps and reference evaluation tables. All example identifiers are local to the repository. `pair_plan.csv` specifies the selected pairs. Reference mode reconstructs pairs and arrays, exports observed baseline/follow-up/change NIfTI and figures, then calculates example tables and plots from the reference evaluation CSVs. Inference mode instead calculates predictions and maps using supplied model checkpoints.

```bash
python -m pip install -r requirements-ci.txt
python run_example.py --mode reference --out ../example_run
```

Expected outputs:

| Folder | Files |
|---|---|
| `input` | Reconstructed `pairs.csv` (6 rows) |
| `arrays` | `patient_info_testing_00.npy`, `testing_index.csv`, X/Y NPY volumes |
| `observed` | Per-pair baseline, follow-up and change NIfTI maps and PNG panels |
| `results` | Clinical/morphometry summary CSVs, `example_predictions.png`, `example_statistics.xlsx`, curve/metric CSVs and figures |

With authorized weights in the inference environment (no training or brain-age weights required):

```bash
python run_example.py --mode inference --out ../example_inference --weights-root /study/training --checkpoints /study/training/checkpoints.json --confirm-local-authorized-use
```

For a portable authorized bundle, extract it outside the repository and pass its `checkpoints.json` (the bundle root is inferred automatically):

```bash
python authorized_weights.py verify /study/authorized_weights
python check_checkpoint_models.py /study/authorized_weights --out /study/checkpoint_loading.json
python run_example.py --mode inference --out ../authorized_inference --checkpoints /study/authorized_weights/checkpoints.json --confirm-local-authorized-use
```

The program uses the supplied checkpoints to generate new predictions and image maps, calculates example statistics, and writes figures and Excel tables. Add `--models M1 M2 M3` or `--models Oracle` to select available models. The reference evaluation CSVs are not used to calculate predictions in this mode.

Use `--mode prepare` to generate arrays and observed maps only. To recompute the example statistics from the reference tables alone, use `--mode tables --out ../example_tables`. The four-participant subset illustrates case-level performance; study-level training and validation use the development data, and cohort inference uses the complete independent test sets.

GitHub Actions runs reference mode on CPU, automatically on pushes to `main` and when dispatched by a maintainer. It executes template conversion, pair construction, NPY conversion, observed-image export, and statistics/plots from the supplied reference CSVs. It does not train or infer a neural network. Open **Actions → MRI example analysis → latest run → Artifacts → MRI-example-results** to download the actual generated arrays, maps, tables and figures. `execution.json` records the execution mode and prediction source. The separate private-repository workflow **Authorized checkpoint inference** generates new predictions from supplied weights (see [Authorized access](AUTHORIZED_ACCESS.md)).

### Regenerate figures and tables

```bash
python run_example.py --mode replot --inference-dir ../authorized_inference --out ../authorized_inference_plots
```

See [Image orientation and plotting instructions](PLOTTING.md) for details.

## 7. Example training

Use the TensorFlow 2.2.0 training environment to train M0 and Oracle from random initialization on the example MRI data and run inference on the example validation partition:

```bash
python example_training.py --out ../example_training --epochs 1
```

Two participants are assigned to training and two to validation, with both outcome classes in each partition. Outputs include `partitions.csv`, `pairs.csv`, `arrays/`, `assets/`, `M0/predictor.h5`, `Oracle/predictor.h5`, `validation.json` in each model directory, `checkpoints.json`, and `evaluation/predictions_M0.csv` and `evaluation/predictions_Oracle.csv`. This example uses the validation partition to select the checkpoint and demonstrate inference. 

To prepare the same arrays for Phase 1 and M1–M3 training:

```bash
python example_training.py --mode prepare --out ../example_development
```

Use `../example_development/arrays` with the training commands in Section 3. The adapter validation check uses the zero-latent decoder as its reference; set `REQUIRE_ADAPTER_IMPROVEMENT=0` for the small example if the check does not meet the criterion. Brain-age consistency is disabled by default; use `--brain-age-weights` to enable it. Use `--mode validating` and the corresponding validation index with `study_eval.py` for example inference after training.

## 8. Configurable options and checkpoint preparation

| Option | Program | Default | Usage |
|---|---|---|---|
| `--brain-age-weights PATH` | `train_study.py --stage cvae`, `cvae.py` | Disabled | Load the fixed brain-age regressor and enable its consistency loss |
| `--samples N` | `train_study.py --stage progression`, `progression.py` | 8 | Train M3 using N stochastic draws (2–99) |
| `--samples N` | `study_eval.py`, `run_example.py --mode inference` | Checkpoint count or 8 | Set the inference sampling count |
| `--allow-sampling-override` | `study_eval.py`, `run_example.py --mode inference` | False | Evaluate a different sampling count with the training SD scale retained |
| `--models M0 M1 M2 M3 Oracle` | `run_example.py --mode inference`, `study_eval.py` | Supplied models / all five | Evaluate the specified subset |
| `--bootstrap N` | `run_example.py`, `study_statistics.py`, `study_cross_stage.py` | 5000 | Set bootstrap replicates |
| `--epochs N` | `train_study.py`, `cvae.py`, `progression.py` | 5 | Set CVAE or classifier epochs |

The study protocol uses eight draws and enables brain-age consistency during CVAE–GAN training. All commands accept `--help` where provided. For example, to evaluate only M2 and M3 using 16 draws for M3:

```bash
python run_example.py --mode inference --checkpoints /study/authorized_weights/checkpoints.json --out /study/inference16 --models M2 M3 --samples 16 --allow-sampling-override --confirm-local-authorized-use
```

Existing weight files may have arbitrary original filenames. Copy `checkpoint_layout.example.json`, specify the corresponding model directories, and run `collect_checkpoints.py` to list candidate weights and validation thresholds. Confirm the generated configuration, then run `authorized_weights.py make` to create a portable bundle. `check_checkpoint_models.py` validates network tensor loading. Complete instructions for file names, required dependencies, local execution and private GitHub-hosted inference are in [AUTHORIZED_ACCESS.md](AUTHORIZED_ACCESS.md). No model files need to be committed to the repository.

## Rights

The repository provides the implementation from MRI preprocessing, clinical pairing and array preparation to model training, inference, statistical analysis, figures and tables. Researchers may train models on their own authorized datasets and generate their own checkpoints under the applicable research-use terms. The study-trained model weights and the auxiliary brain-age weights are not distributed in the public repository due to institutional intellectual-property and licensing obligations. Requests for authorized research access should be directed to the corresponding author. The [authorized access guide](AUTHORIZED_ACCESS.md) describes checkpoint-based execution locally and through the authorized private-repository GitHub Actions workflow. See [RIGHTS.md](RIGHTS.md) and [LICENSE_NOTICE.txt](LICENSE_NOTICE.txt).
