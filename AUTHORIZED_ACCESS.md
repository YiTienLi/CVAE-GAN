# Authorized access: checkpoint preparation and inference

This guide applies to authorized researchers, collaborators and institutional users. The study-trained model weights and the auxiliary brain-age weights are distributed separately under the applicable research-access terms (see [RIGHTS.md](RIGHTS.md)).

## 1. Software and resources

Download the source repository using **Code → Download ZIP**, extract it, and open a terminal in the directory containing `README.md`. For model execution use Linux x86-64, Python 3.7.13, TensorFlow 2.2.0 and compatible CUDA/cuDNN when using a GPU.

```bash
python -m pip install -r requirements.txt
python -m pip check
```

The repository includes preprocessed MRI examples and anatomical templates. A GPU is recommended for model execution. Obtain the authorized checkpoint archive from the corresponding author and extract it outside the repository, for example `/study/authorized_weights`.

## 2. Checkpoint files and configuration

The portable format uses fixed names regardless of the original training filenames.

```text
authorized_weights/
  checkpoints.json
  SHA256SUMS.json
  weights/
    M1_generator.h5
    bridge_generator.h5
    decoder_adapter.h5
    denoiser.h5
    latent_normalization.npz
    M0/predictor.h5
    M1/predictor.h5
    M2/predictor.h5
    M3/predictor.h5
    M3/scale.npz
    Oracle/predictor.h5
  Output_model_Diff_ShallowUncond_BridgeCalibratedFinal/
    meta/run_result.json
```

| Model | Required files |
|---|---|
| M0 / Oracle | Classifier H5 and validation threshold |
| M1 | Classifier H5, validation threshold and CVAE–GAN generator H5 |
| M2 | Classifier H5, threshold, bridge generator, adapter, denoiser, latent normalization and bridge metadata |
| M3 | M2 Phase 1 dependencies, its own classifier H5 and threshold, two training-derived GM/CSF SD scale values, sampling metadata |

The M3 classifier uses the mean future maps and voxelwise sample SD. Its training sampling count is stored in the configuration (eight draws for the study). The brain-age regressor is only used during optional CVAE–GAN training.

## 3. Run supplied weights locally

```bash
python authorized_weights.py verify /study/authorized_weights
python check_checkpoint_models.py /study/authorized_weights --out /study/checkpoint_loading.json
python run_example.py --mode inference --checkpoints /study/authorized_weights/checkpoints.json --out /study/example_inference --confirm-local-authorized-use
```

`verify` validates archive contents against the manifest; `check_checkpoint_models.py` builds the networks and loads their tensors. The third command generates new model predictions on the six included MRI pairs, exports image maps, computes statistics and writes figures and Excel tables. No training is performed. Select a subset of the supplied models with `--models M1 M2 M3` or `--models Oracle`. To evaluate a different sampling count on an existing M3 classifier, add `--samples 16 --allow-sampling-override`. The original training-derived scale remains fixed. Use a fresh output directory for each run.

| Output | Content |
|---|---|
| `execution.json` | Execution mode, prediction source, model list, bootstrap count |
| `input/pairs.csv`, `arrays/` | Reconstructed pairs and arrays |
| `observed/` | Observed baseline, follow-up and change maps |
| `evaluation/predictions_*.csv` | Newly calculated progression probabilities and classifications |
| `evaluation/morphometry_*.csv` | Morphometric fidelity and sampling metrics |
| `evaluation/run_info.json` | Model and sampling settings |
| `spatial/` | Generated NIfTI and image panels |
| `results/example_statistics.xlsx` | Statistical tables |
| `results/example_predictions.png` | Model comparison |
| `results/statistics/` | Statistical CSVs and plots |

For independent cohorts and cross-stage analyses use README Sections 4–5. Use the included examples for case-level demonstration.

## 4. Prepare a bundle from existing training files (maintainers)

If training generated `checkpoints.json`, use it directly. Its `models` entries contain the selected H5 paths and validation thresholds. If weights are stored under different names or directories, use the discovery utility:

```bash
cp checkpoint_layout.example.json /study/checkpoint_layout.json
# Edit directory paths and model keys in /study/checkpoint_layout.json.
python collect_checkpoints.py --root /study/training --layout /study/checkpoint_layout.json --out /study/selection
```

`selection_summary.txt` gives the selected files; `checkpoint_candidates.json` lists all candidates and matching validation records. `checkpoints.json` contains the resolved paths. The original names are retained in the local inventory. Keras HDF5 weight files are required; TensorFlow checkpoint prefixes must first be exported with the corresponding network as HDF5. The discovery tool uses the selected bridge metadata to identify the shared generator and recognizes `.h5` and `.hdf5`, explicit canonical predictor files, FINAL checkpoints, raw validation cutoff CSVs with matching `Predictor_Checkpoint`, and M3 scale files. Multiple candidates are listed for explicit selection. File modification time is not a model-selection criterion. Only a threshold linked to the selected checkpoint should be used; use development validation data to obtain the maximum-F1 threshold when needed.

| Field in `checkpoints.json` | Value |
|---|---|
| `M1_generator` | Selected generator H5 (any original filename) |
| `models.<model>.predictor` | Selected classifier H5 (any original filename) |
| `models.<model>.threshold` | Validation-selected raw probability threshold |
| `models.M3.scale` | NPZ with `scale`, two finite positive GM/CSF values |
| `models.M3.samples` / `route` | Training draw count and `mean8_sd7` for eight draws |
| `bridge_metadata` | Selected bridge `run_result.json` |
| `bridge_files` | Optional absolute or JSON-relative overrides for relocated generator, adapter, denoiser and latent normalization |

`run_result.json` provides `timesteps`, `bridge_sample_steps`, `bridge_max_var`, `M1_base_generator`, `common_adapter`, `selected_checkpoint` and `latent_normalization`. The latent normalization NPZ contains `common_mean` and `common_std`. File paths in the configuration may be absolute or relative to the configuration file. Use the selected weights and their associated training settings. For M1-only inference the bridge is optional; supply it through an M2 or M3 bundle to calculate decoder-input reference metrics.

Create the distributable package using the completed configuration:

```bash
python authorized_weights.py make --weights-root /study/training --config /study/selection/checkpoints.json --out /study/authorized_weights --zip /study/authorized_weights.zip --confirm-local-authorized-use
python check_checkpoint_models.py /study/authorized_weights --out /study/checkpoint_loading.json
```

The bundle uses canonical names and relative paths. Its ZIP checksum is printed at completion. Deliver only the authorized bundle through an approved research-access channel; retain the inventory locally. Use `--models M1 M2 M3` on the `make` command for a partial bundle. If a threshold is missing, first evaluate the matching development validation arrays using `study_eval.py --mode validating --select-thresholds` and use the `checkpoints.json` written to the validation output directory. Do not select thresholds from the included test examples.

## 5. GitHub-hosted execution

The public **MRI example analysis** workflow runs on push to `main` and manual dispatch. It prepares templates, pairs and arrays, exports observed MRI maps, and recomputes statistics using the provided reference evaluation CSVs. `execution.json` identifies the source of the predictions. Users can view logs and signed-in users with repository read access can download `MRI-example-results`. A user with write access can manually run the workflow; any authorized user can run the local commands.

For cloud inference using study-trained checkpoints, create a **separate private repository** with the same approved code version. Repository visibility applies to all branches. Store the checkpoint bundle in approved HTTPS storage and configure secrets in the private repository. Keep write access restricted to trusted maintainers; use organization-level Read access for users who only need logs and results. Personal-account collaborators receive write access. Do not provide untrusted users write access to a repository that can access model secrets. If cloud processing or result disclosure is not authorized, use the local inference procedure instead.

Maintainer setup in the private repository:

1. Open **Settings → Environments → New environment** and name it `authorized-inference`. Use deployment branch restrictions and approval controls where supported by the account plan. Keep access to workflows and secrets limited to trusted maintainers.
2. In **Environment secrets**, add `AUTHORIZED_WEIGHTS_URL` (an approved, time-limited HTTPS URL to the checkpoint ZIP) and `AUTHORIZED_WEIGHTS_SHA256` (the archive SHA-256 printed by the packaging command). The URL must serve the ZIP bytes directly.
3. Open **Actions → Authorized checkpoint inference → Run workflow**. Select the default branch. Leave `models` and `samples` blank to use all supplied checkpoints and the training sampling count. To specify models enter `M1 M2 M3`. To use a different sampling count enter the number and enable `allow_sampling_override`.
4. Open the completed run and download `MRI-inference-results` under **Artifacts**. It contains fresh inference results and analysis outputs; the checkpoint directory is temporary and excluded from the artifact.

If using a private repository without supported environment secrets, use the local execution procedure. The hosted workflow is CPU-based; GPU/server execution uses Section 3. Access to the repository or its artifacts is distinct from permission to obtain the model weights. See [RIGHTS.md](RIGHTS.md).
