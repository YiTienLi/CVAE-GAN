"""Fit the decoder adapter and latent Brownian bridge on frozen encoder and decoder weights."""

import os

os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
import gc
import glob
import json
import time
import math
import numpy as np
import pandas as pd

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
import tensorflow as tf
from networks import cdr_to_class, build_decoder_adapter, build_latent_bridge_denoiser, build_generator

from tensorflow.keras.optimizers import Adam
from tensorflow.keras import backend as K

try:
    for _gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(_gpu, True)
except RuntimeError as _gpu_cfg_err:
    print(f"[WARNING] GPU memory-growth 設定略過: {_gpu_cfg_err}")
from util import sample_weight_compute, RACE_one_hot_encoding

K.clear_session()
run_mode = "Diff_ShallowUncond"
import argparse

parser = argparse.ArgumentParser(description="Train the adapter and Brownian bridge")
parser.add_argument("split", type=int)
parser.add_argument("epoch", type=int)
args = parser.parse_args()
global_epoch = 1
M1_BASE_SPLIT = str(args.split).zfill(2)
M1_BASE_EPOCH = args.epoch
M1_BASE_GLOBAL_EPOCH = 1
filepath = os.path.join(os.environ["CVAE_ROOT"], "")
dst = os.path.join(os.environ["CVAE_ROOT"], "")
training_data_count = int(os.environ.get("N_SPLITS", "20"))
ICV_standard = 1494388.967
n_latent = 64
k = 100
conditions = 9
rows, columns, heights, channel = (128, 96, 112, 2)
TIMESTEPS = int(os.environ.get("TIMESTEPS", "200"))
BRIDGE_SAMPLE_STEPS = int(os.environ.get("BRIDGE_SAMPLE_STEPS", "50"))
_BRIDGE_MAX_VAR_ENV = os.environ.get("BRIDGE_MAX_VAR", "auto").strip().lower()
BRIDGE_MAX_VAR = None if _BRIDGE_MAX_VAR_ENV in ("", "auto") else float(_BRIDGE_MAX_VAR_ENV)
BRIDGE_ETA = float(os.environ.get("BRIDGE_ETA", "0.0"))
BRIDGE_NOISE_TO_DELTA = float(os.environ.get("BRIDGE_NOISE_TO_DELTA", "1.0"))
EMA_DECAY = float(os.environ.get("EMA_DECAY", "0.995"))
DIFF_EPOCHS_PER_SPLIT = int(os.environ.get("DIFF_EPOCHS_PER_SPLIT", "3"))
ADAPTER_EPOCHS_PER_SPLIT = int(os.environ.get("ADAPTER_EPOCHS_PER_SPLIT", "2"))
DIFF_BATCH_SIZE = int(os.environ.get("DIFF_BATCH_SIZE", "4"))
ADAPTER_BATCH_SIZE = int(os.environ.get("ADAPTER_BATCH_SIZE", "1"))
ENCODER_PRECOMPUTE_BATCH_SIZE = int(os.environ.get("ENCODER_PRECOMPUTE_BATCH_SIZE", "2"))
FAST_VAL_BATCH_SIZE = int(os.environ.get("FAST_VAL_BATCH_SIZE", "2"))
FINAL_EVAL_BATCH_SIZE = int(os.environ.get("FINAL_EVAL_BATCH_SIZE", "2"))
DENOISER_INITIAL_LR = float(os.environ.get("DENOISER_INITIAL_LR", "1e-4"))
DENOISER_LR_DECAY_PER_SPLIT = float(os.environ.get("DENOISER_LR_DECAY_PER_SPLIT", "0.85"))
ADAPTER_INITIAL_LR = float(os.environ.get("ADAPTER_INITIAL_LR", "1e-4"))
PIXEL_ANCHOR_LAMBDA = float(os.environ.get("PIXEL_ANCHOR_LAMBDA", "1.0"))
ADAPTER_DELTA_WEIGHT = float(os.environ.get("ADAPTER_DELTA_WEIGHT", "5.0"))
ADAPTER_GM_WEIGHT = float(os.environ.get("ADAPTER_GM_WEIGHT", "1.0"))
COMMON_SPLIT_SEED = 2026
TRAIN_RANDOM_SEED = 20261001
EVAL_RANDOM_SEED = 271828
FULLVAL_TOP_K = int(os.environ.get("FULLVAL_TOP_K", "3"))
MAX_SPLITS = int(os.environ.get("MAX_SPLITS", str(training_data_count)))
FORCE_REBUILD_COMMON = os.environ.get("FORCE_REBUILD_COMMON", "0") == "1"
_REBUILT_TRAIN_CACHE = set()
FAIL_IF_ADAPTER_NOT_BETTER_D0 = os.environ.get("FAIL_IF_ADAPTER_NOT_BETTER_D0", "1") == "1"
np.random.seed(TRAIN_RANDOM_SEED)
tf.random.set_seed(TRAIN_RANDOM_SEED)
train_rng = tf.random.Generator.from_seed(TRAIN_RANDOM_SEED)
model_type = "bridge"
denoiser_type = "source_only"
img_folder = "Output_model_Diff_ShallowUncond_BridgeCalibratedFinal"
scientific_label = "M2: anatomy-driven source-latent Brownian Bridge"
MODEL_INITIAL_LR = DENOISER_INITIAL_LR
print(f"[INFO] Model mode: {run_mode}")
print(f"[INFO] Scientific label: {scientific_label}")
print("[INFO] M1 Encoder/Decoder/Generator and common DecoderAdapter remain frozen.")
print(
    f"[INFO] Reverse sampling starts from normalized mu_X; T={TIMESTEPS}, accelerated steps={BRIDGE_SAMPLE_STEPS}, eta={BRIDGE_ETA}."
)
print(
    f"[INFO] Bridge max_var setting: {_BRIDGE_MAX_VAR_ENV}; noise/delta ratio={BRIDGE_NOISE_TO_DELTA}; EMA decay={EMA_DECAY}."
)
for sub in ["model/unet", "model/diff", "model/state", "csv", "eval", "meta"]:
    os.makedirs(os.path.join(dst, img_folder, sub), exist_ok=True)

try:
    print("[INFO] Loading TPM masks for GM/CSF diagnostic RMSE...")
    _template_np = np.load(filepath + "TPM1_3.npy")
    _template_np = np.squeeze(_template_np)
    _template_np = _template_np[7:135, 12:108, :112, [0, 2]].astype(np.float32)
    GM_MASK = tf.constant((_template_np[..., 0] >= 0.5).astype(np.float32), dtype=tf.float32)
    CSF_MASK = tf.constant((_template_np[..., 1] >= 0.5).astype(np.float32), dtype=tf.float32)
    del _template_np
except Exception as e:
    print(f"[WARNING] GM/CSF diagnostic masks unavailable: {e}")
    GM_MASK = None
    CSF_MASK = None
BRAIN_LABEL_INFO = {"available": False}
try:
    _bl = np.load(filepath + "Brain_Labels.npy")
    _bl = np.squeeze(_bl)
    BRAIN_LABEL_INFO = {"available": True, "raw_shape": list(_bl.shape), "dtype": str(_bl.dtype)}
    if _bl.ndim == 3:
        _blc = _bl[7:135, 12:108, :112]
        _unique = np.unique(_blc)
        BRAIN_LABEL_INFO.update(
            {
                "cropped_shape": list(_blc.shape),
                "n_unique": int(len(_unique)),
                "unique_preview": [float(x) for x in _unique[:20]],
                "integer_like": bool(np.allclose(_unique, np.round(_unique))),
            }
        )
    elif _bl.ndim == 4:
        _blc = _bl[7:135, 12:108, :112, :]
        BRAIN_LABEL_INFO.update({"cropped_shape": list(_blc.shape), "n_channels": int(_blc.shape[-1])})
    print(f"[INFO] Brain_Labels diagnostic structure: {BRAIN_LABEL_INFO}")
    del _bl
    if "_blc" in locals():
        del _blc
    if "_unique" in locals():
        del _unique
except Exception as e:
    BRAIN_LABEL_INFO = {"available": False, "error": str(e)}
    print(f"[WARNING] Brain_Labels structure could not be inspected: {e}")


encoder, decoder, generator = build_generator(rows, columns, heights, channel, n_latent, conditions)
adapter = build_decoder_adapter(n_latent)
denoiser = build_latent_bridge_denoiser(n_latent)


def _find_exact_checkpoint(target_dir, ge, split_num, kind, epoch_num):
    pattern = os.path.join(
        target_dir,
        f"CVAEmodel_{str(int(ge)).zfill(3)}_split{str(split_num).zfill(2)}_{kind}_epoch{int(epoch_num):03d}_*.h5",
    )
    files = sorted(glob.glob(pattern))
    if len(files) != 1:
        raise FileNotFoundError(f"Expected exactly one checkpoint for pattern {pattern}, found {len(files)}: {files}")
    return files[0]


m1_gen_dir = os.path.join(dst, "Output_model_CVAE", "model", "unet")
m1_gen_override = os.environ.get("M1_BASE_GEN_PATH", "").strip()
if m1_gen_override:
    if not os.path.isfile(m1_gen_override):
        raise FileNotFoundError(f"M1_BASE_GEN_PATH does not exist: {m1_gen_override}")
    m1_gen_file = m1_gen_override
else:
    m1_gen_file = _find_exact_checkpoint(m1_gen_dir, M1_BASE_GLOBAL_EPOCH, M1_BASE_SPLIT, "gen", M1_BASE_EPOCH)
print(f"[INFO] Common frozen M1 Generator checkpoint: {m1_gen_file}")
generator.load_weights(m1_gen_file)
encoder.trainable = False
decoder.trainable = False
generator.trainable = False
common_tag = f"M1_GE{M1_BASE_GLOBAL_EPOCH:03d}_split{M1_BASE_SPLIT}_epoch{M1_BASE_EPOCH:03d}"
common_root = os.path.join(dst, "Output_model_Diff_Common", common_tag)
for sub in ["latent_cache", "model", "eval", "meta"]:
    os.makedirs(os.path.join(common_root, sub), exist_ok=True)
frozen_gen_copy = os.path.join(common_root, "model", f"FrozenGenerator_{common_tag}.h5")
if not os.path.exists(frozen_gen_copy):
    generator.save_weights(frozen_gen_copy)
adapter_weights_path = os.path.join(common_root, "model", f"DecoderAdapter_{common_tag}.h5")
latent_norm_path = os.path.join(common_root, "meta", f"latent_bridge_common_normalization_{common_tag}.npz")
baseline_csv_path = os.path.join(common_root, "eval", f"BASELINES_FULL_VALIDATION_{common_tag}.csv")
adapter_eval_csv_path = os.path.join(common_root, "eval", f"ADAPTER_ORACLE_FULL_VALIDATION_{common_tag}.csv")
start_step = int(os.environ.get("START_STEP", "0"))
resume_state_path = os.environ.get("RESUME_STATE_PATH", "").strip()
if start_step < 0 or start_step > training_data_count:
    raise ValueError(f"START_STEP out of range: {start_step}")
if start_step != 0 and (not resume_state_path):
    raise ValueError("START_STEP > 0 requires RESUME_STATE_PATH so latent-model Adam/RNG state is restored exactly.")
if resume_state_path:
    expected_state_root = os.path.abspath(os.path.join(dst, img_folder, "model", "state"))
    supplied_state = os.path.abspath(resume_state_path)
    if not (supplied_state == expected_state_root or supplied_state.startswith(expected_state_root + os.sep)):
        raise ValueError(
            f"RESUME_STATE_PATH must belong to this model's own state directory. Expected under: {expected_state_root} | got: {resume_state_path}"
        )
print("\n========== 正在建立 Global Distribution Sample Weights ==========")
len_train, len_val = [], []
z_all_train_list, z_all_val_list = [], []
for i in range(training_data_count):
    idx_str = str(i).zfill(2)
    z_t = np.load(filepath + f"patient_info_training_{idx_str}.npy")
    z_v = np.load(filepath + f"patient_info_validating_{idx_str}.npy")
    len_train.append(len(z_t))
    len_val.append(len(z_v))
    z_all_train_list.append(z_t)
    z_all_val_list.append(z_v)
z_all_train = np.concatenate(z_all_train_list, axis=0)
z_all_val = np.concatenate(z_all_val_list, axis=0)
patient_ids_t = z_all_train[:, 0]
unique_ids_t, counts_t = np.unique(patient_ids_t, return_counts=True)
pid_weight_dict_t = {pid: 1.0 / count for pid, count in zip(unique_ids_t, counts_t)}
sw_pid_t = np.array([pid_weight_dict_t[pid] for pid in patient_ids_t])
sw_pid_t = sw_pid_t / (np.mean(sw_pid_t) + 1e-08)
yr_t = z_all_train[:, 2] - z_all_train[:, 1]
sw0_t = sample_weight_compute(yr_t, "yr", global_epoch, "Dual", "training", [0, 16], 16)
sw1_t = sample_weight_compute(z_all_train[:, 4], "APOE", global_epoch, "Dual", "training", [0, 2], 3)
sw2_t = sample_weight_compute(cdr_to_class(z_all_train[:, 6]), "CDRe", global_epoch, "Dual", "training", [0, 5], 6)
sw3_t = sample_weight_compute((z_all_train[:, 1] - 50) / 10, "Age", global_epoch, "Dual", "training", [0, 5], 10)
sw4_t = sample_weight_compute(cdr_to_class(z_all_train[:, 5]), "CDR", global_epoch, "Dual", "training", [0, 5], 6)
sw5_t = sample_weight_compute(z_all_train[:, 9], "Race", global_epoch, "Dual", "training", [1, 3], 3)
sw_all_t = sw0_t**1.2 * sw1_t * sw2_t * sw3_t * sw4_t * sw5_t * sw_pid_t
sw_all_t = sw_all_t / (np.mean(sw_all_t) + 1e-08)
patient_ids_v = z_all_val[:, 0]
unique_ids_v, counts_v = np.unique(patient_ids_v, return_counts=True)
pid_weight_dict_v = {pid: 1.0 / count for pid, count in zip(unique_ids_v, counts_v)}
sw_pid_v = np.array([pid_weight_dict_v[pid] for pid in patient_ids_v])
sw_pid_v = sw_pid_v / (np.mean(sw_pid_v) + 1e-08)
yr_v = z_all_val[:, 2] - z_all_val[:, 1]
sw0_v = sample_weight_compute(yr_v, "yr", global_epoch, "Dual", "validating", [0, 16], 16)
sw1_v = sample_weight_compute(z_all_val[:, 4], "APOE", global_epoch, "Dual", "validating", [0, 2], 3)
sw2_v = sample_weight_compute(cdr_to_class(z_all_val[:, 6]), "CDRe", global_epoch, "Dual", "validating", [0, 5], 6)
sw3_v = sample_weight_compute((z_all_val[:, 1] - 50) / 10, "Age", global_epoch, "Dual", "validating", [0, 5], 10)
sw4_v = sample_weight_compute(cdr_to_class(z_all_val[:, 5]), "CDR", global_epoch, "Dual", "validating", [0, 5], 6)
sw5_v = sample_weight_compute(z_all_val[:, 9], "Race", global_epoch, "Dual", "validating", [1, 3], 3)
sw_all_v = sw0_v**1.2 * sw1_v * sw2_v * sw3_v * sw4_v * sw5_v * sw_pid_v
sw_all_v = sw_all_v / (np.mean(sw_all_v) + 1e-08)
global_sw_train, global_sw_val = {}, {}
curr_t = curr_v = 0
for i in range(training_data_count):
    idx_str = str(i).zfill(2)
    global_sw_train[idx_str] = sw_all_t[curr_t : curr_t + len_train[i]].astype(np.float32)
    global_sw_val[idx_str] = sw_all_v[curr_v : curr_v + len_val[i]].astype(np.float32)
    curr_t += len_train[i]
    curr_v += len_val[i]
gc.collect()


def build_cond_from_z(z_arr):
    yr = z_arr[:, 2] - z_arr[:, 1]
    gender = z_arr[:, 3]
    apoe = z_arr[:, 4]
    cdr = cdr_to_class(z_arr[:, 5])
    icv_x = z_arr[:, 7] / ICV_standard
    age = (z_arr[:, 1] - 50) / 10
    z_oh = RACE_one_hot_encoding(z_arr)
    race = z_oh[:, 9:]
    cond = np.concatenate(
        (
            np.expand_dims(yr, 1),
            np.expand_dims(age, 1),
            np.expand_dims(gender, 1),
            np.expand_dims(apoe, 1),
            np.expand_dims(cdr, 1),
            np.expand_dims(icv_x, 1),
            race,
        ),
        axis=1,
    )
    return (cond.astype(np.float32, copy=False), age, cdr, apoe, race)


def crop_norm_batch(arr_mm, start, stop, icv_values):
    raw = arr_mm[start:stop, 7:135, 12:108, :112, :]
    out = np.take(raw, [0, 2], axis=-1).astype(np.float32, copy=False)
    out = np.ascontiguousarray(out)
    out /= np.asarray(icv_values[start:stop], np.float32)[:, None, None, None, None]
    return out


def crop_norm_indices(arr_mm, indices, icv_values):
    raw = arr_mm[indices, 7:135, 12:108, :112, :]
    out = np.take(raw, [0, 2], axis=-1).astype(np.float32, copy=False)
    out = np.ascontiguousarray(out)
    out /= np.asarray(icv_values[indices], np.float32)[:, None, None, None, None]
    return out


def paths_for_mode(mode, split_str):
    if mode == "Validating":
        return (
            filepath + f"current_data/validating/patient_img_validating_X_{split_str}.npy",
            filepath + f"future_data/validating/patient_img_validating_Y_{split_str}.npy",
            filepath + f"patient_info_validating_{split_str}.npy",
            global_sw_val[split_str],
            "Validating",
        )
    raise ValueError(f"Unsupported mode: {mode}")


def training_paths(split_str):
    return (
        filepath + f"current_data/training/patient_img_training_X_{split_str}.npy",
        filepath + f"future_data/training/patient_img_training_Y_{split_str}.npy",
        filepath + f"patient_info_training_{split_str}.npy",
    )


def encode_split_means(x_path, y_path, z, cond, batch_size, progress_label):
    X_mm = np.load(x_path, mmap_mode="r")
    Y_mm = np.load(y_path, mmap_mode="r")
    n = len(z)
    icv_x = (z[:, 7] / ICV_standard).astype(np.float32)
    icv_y = (z[:, 8] / ICV_standard).astype(np.float32)
    mu_x = np.empty((n, n_latent), np.float32)
    mu_y = np.empty((n, n_latent), np.float32)
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        xb = crop_norm_batch(X_mm, start, stop, icv_x)
        yb = crop_norm_batch(Y_mm, start, stop, icv_y)
        cb = tf.convert_to_tensor(cond[start:stop], tf.float32)
        mx, _, _ = encoder([tf.convert_to_tensor(xb), cb], training=False)
        my, _, _ = encoder([tf.convert_to_tensor(yb), cb], training=False)
        mu_x[start:stop] = mx.numpy()
        mu_y[start:stop] = my.numpy()
        del xb, yb, cb, mx, my
        if stop == n or start == 0 or stop % max(batch_size, max(1, n // 5)) < batch_size:
            print(f"    {progress_label}: {stop}/{n}", flush=True)
    del X_mm, Y_mm
    gc.collect()
    return (mu_x, mu_y)


def train_cache_path(split_str):
    return os.path.join(common_root, "latent_cache", f"train_mu_{split_str}.npz")


def get_or_build_train_latents(split_str):
    cache_path = train_cache_path(split_str)
    x_path, y_path, z_path = training_paths(split_str)
    z = np.load(z_path)
    cond, age, cdr, apoe, race = build_cond_from_z(z)
    sw = np.asarray(global_sw_train[split_str], np.float32)
    if os.path.exists(cache_path) and (not FORCE_REBUILD_COMMON or split_str in _REBUILT_TRAIN_CACHE):
        cache = np.load(cache_path)
        mu_x = cache["mu_x"].astype(np.float32)
        mu_y = cache["mu_y"].astype(np.float32)
    else:
        print(f"  [INFO] Building common train latent cache split {split_str}, N={len(z)}")
        mu_x, mu_y = encode_split_means(
            x_path, y_path, z, cond, ENCODER_PRECOMPUTE_BATCH_SIZE, f"train latent {split_str}"
        )
        np.savez_compressed(cache_path, mu_x=mu_x, mu_y=mu_y)
        _REBUILT_TRAIN_CACHE.add(split_str)
    return (mu_x, mu_y, z, cond, sw, age, cdr, apoe, race)


def build_or_load_latent_normalization():
    if os.path.exists(latent_norm_path) and (not FORCE_REBUILD_COMMON):
        dat = np.load(latent_norm_path)
        if "common_mean" not in dat or "common_std" not in dat:
            raise RuntimeError(
                f"Missing common_mean or common_std in {latent_norm_path}"
            )
        return (dat["common_mean"].astype(np.float32), dat["common_std"].astype(np.float32))
    print("\n========== Building TRAINING-ONLY SHARED bridge latent normalization ==========")
    sum_all = np.zeros(n_latent, np.float64)
    sumsq_all = np.zeros(n_latent, np.float64)
    n_values = 0
    for idx in range(training_data_count):
        split_str = str(idx).zfill(2)
        mu_x, mu_y, z, cond, sw, age, cdr, apoe, race = get_or_build_train_latents(split_str)
        mx = mu_x.astype(np.float64, copy=False)
        my = mu_y.astype(np.float64, copy=False)
        sum_all += np.sum(mx, axis=0, dtype=np.float64) + np.sum(my, axis=0, dtype=np.float64)
        sumsq_all += np.sum(np.square(mx), axis=0, dtype=np.float64) + np.sum(np.square(my), axis=0, dtype=np.float64)
        n_values += len(mx) + len(my)
        del mu_x, mu_y, mx, my, z, cond, sw, age, cdr, apoe, race
        gc.collect()
    if n_values <= 1:
        raise RuntimeError("Not enough training latent values to estimate bridge normalization.")
    common_mean = sum_all / n_values
    common_var = np.maximum(sumsq_all / n_values - common_mean**2, 1e-08)
    common_std = np.sqrt(common_var)
    if not np.all(np.isfinite(common_mean)) or not np.all(np.isfinite(common_std)):
        raise RuntimeError("Non-finite shared latent normalization statistics.")
    if np.any(common_std < 0.0001):
        bad = np.where(common_std < 0.0001)[0].tolist()
        raise RuntimeError(f"Near-degenerate latent dimensions in shared normalization: {bad}")
    np.savez(
        latent_norm_path,
        common_mean=common_mean.astype(np.float32),
        common_std=common_std.astype(np.float32),
        n_endpoint_values=np.asarray([n_values], np.int64),
        normalization=np.asarray(["pooled_muX_muY_training_only_shared_affine"]),
    )
    print(
        f"[INFO] Shared latent normalization saved: {latent_norm_path} | std range=({common_std.min():.4g}, {common_std.max():.4g})"
    )
    return (common_mean.astype(np.float32), common_std.astype(np.float32))


MU_COMMON_MEAN_NP, MU_COMMON_STD_NP = build_or_load_latent_normalization()
MU_COMMON_MEAN = tf.constant(MU_COMMON_MEAN_NP, tf.float32)
MU_COMMON_STD = tf.constant(MU_COMMON_STD_NP, tf.float32)


def normalize_mu_common(mu):
    return (tf.cast(mu, tf.float32) - MU_COMMON_MEAN) / (MU_COMMON_STD + 1e-06)


def normalize_mu_x(mu_x):
    return normalize_mu_common(mu_x)


def normalize_mu_y(mu_y):
    return normalize_mu_common(mu_y)


def denormalize_mu_y(z_norm):
    return tf.cast(z_norm, tf.float32) * MU_COMMON_STD + MU_COMMON_MEAN


def estimate_training_latent_displacement():
    sum_sq = 0.0
    n_elem = 0
    per_case_norms = []
    for idx in range(training_data_count):
        split_str = str(idx).zfill(2)
        mu_x, mu_y, z, cond, sw, age, cdr, apoe, race = get_or_build_train_latents(split_str)
        dx = (mu_y.astype(np.float64) - mu_x.astype(np.float64)) / (MU_COMMON_STD_NP.astype(np.float64) + 1e-06)
        sum_sq += float(np.sum(np.square(dx), dtype=np.float64))
        n_elem += int(dx.size)
        per_case_norms.append(np.sqrt(np.mean(np.square(dx), axis=1)))
        del mu_x, mu_y, z, cond, sw, age, cdr, apoe, race, dx
    if n_elem <= 0:
        raise RuntimeError("Unable to estimate training latent displacement.")
    rms = float(np.sqrt(sum_sq / n_elem))
    case_rms = np.concatenate(per_case_norms, axis=0)
    stats = {
        "rms": rms,
        "median_case_rms": float(np.median(case_rms)),
        "p95_case_rms": float(np.percentile(case_rms, 95.0)),
        "n_cases": int(len(case_rms)),
    }
    del per_case_norms, case_rms
    gc.collect()
    return stats


LATENT_DELTA_STATS = estimate_training_latent_displacement()
if BRIDGE_MAX_VAR is None:
    if BRIDGE_NOISE_TO_DELTA <= 0.0:
        raise ValueError("BRIDGE_NOISE_TO_DELTA must be > 0 when BRIDGE_MAX_VAR=auto.")
    _peak_sigma = BRIDGE_NOISE_TO_DELTA * LATENT_DELTA_STATS["rms"]
    BRIDGE_MAX_VAR = 2.0 * _peak_sigma**2
if not np.isfinite(BRIDGE_MAX_VAR) or BRIDGE_MAX_VAR <= 0.0:
    raise ValueError(f"Invalid BRIDGE_MAX_VAR after calibration: {BRIDGE_MAX_VAR}")
print(
    f"[INFO] Training latent displacement (shared-normalized): RMS={LATENT_DELTA_STATS['rms']:.6f}, median-case={LATENT_DELTA_STATS['median_case_rms']:.6f}, p95-case={LATENT_DELTA_STATS['p95_case_rms']:.6f}, N={LATENT_DELTA_STATS['n_cases']}"
)
print(
    f"[INFO] Resolved BRIDGE_MAX_VAR={BRIDGE_MAX_VAR:.8f}; peak bridge noise SD={math.sqrt(0.5 * BRIDGE_MAX_VAR):.6f}"
)


def repeat_decoder_code(z64):
    return tf.repeat(tf.expand_dims(tf.cast(z64, tf.float32), 1), k, axis=1)


M_T_NP = np.linspace(0.001, 0.999, TIMESTEPS, dtype=np.float64)
VAR_T_NP = 2.0 * (M_T_NP - np.square(M_T_NP)) * BRIDGE_MAX_VAR
if BRIDGE_MAX_VAR <= 0.0:
    raise ValueError("BRIDGE_MAX_VAR must be > 0.")
if BRIDGE_SAMPLE_STEPS < 2 or BRIDGE_SAMPLE_STEPS > TIMESTEPS:
    raise ValueError(f"BRIDGE_SAMPLE_STEPS must be in [2, {TIMESTEPS}].")
if BRIDGE_ETA < 0.0:
    raise ValueError("BRIDGE_ETA must be >= 0.")
m_t_schedule = tf.constant(M_T_NP.astype(np.float32), tf.float32)
variance_t_schedule = tf.constant(VAR_T_NP.astype(np.float32), tf.float32)
_bridge_grid = np.rint(np.linspace(TIMESTEPS - 1, 0, BRIDGE_SAMPLE_STEPS)).astype(np.int32)
BRIDGE_SAMPLE_TIMESTEPS = []
for _t in _bridge_grid.tolist():
    if not BRIDGE_SAMPLE_TIMESTEPS or _t != BRIDGE_SAMPLE_TIMESTEPS[-1]:
        BRIDGE_SAMPLE_TIMESTEPS.append(int(_t))
if BRIDGE_SAMPLE_TIMESTEPS[0] != TIMESTEPS - 1 or BRIDGE_SAMPLE_TIMESTEPS[-1] != 0:
    raise RuntimeError("Bridge sample grid must include both T-1 and 0.")
if not all(
    (BRIDGE_SAMPLE_TIMESTEPS[i] > BRIDGE_SAMPLE_TIMESTEPS[i + 1] for i in range(len(BRIDGE_SAMPLE_TIMESTEPS) - 1))
):
    raise RuntimeError("Bridge sample grid is not strictly descending.")
print(
    f"[INFO] Brownian Bridge schedule: T={TIMESTEPS}, m=[{M_T_NP[0]:.3f},{M_T_NP[-1]:.3f}], max variance={VAR_T_NP.max():.6f}, sample steps={len(BRIDGE_SAMPLE_TIMESTEPS)}, eta={BRIDGE_ETA}"
)


def bridge_q_sample(target_x0, source_y, t, noise):
    mt = tf.reshape(tf.gather(m_t_schedule, t), [-1, 1])
    vart = tf.reshape(tf.gather(variance_t_schedule, t), [-1, 1])
    sigma = tf.sqrt(tf.maximum(vart, 0.0))
    z_t = (1.0 - mt) * target_x0 + mt * source_y + sigma * noise
    objective = mt * (source_y - target_x0) + sigma * noise
    return (z_t, objective)


def bridge_predict_x0(z_t, objective_hat):
    return z_t - objective_hat


def _validate_bridge_numpy():
    rng = np.random.RandomState(1234)
    x0 = rng.normal(size=(4, n_latent)).astype(np.float64)
    y = rng.normal(size=(4, n_latent)).astype(np.float64)
    eps = rng.normal(size=(4, n_latent)).astype(np.float64)
    for ti in (0, TIMESTEPS // 2, TIMESTEPS - 1):
        mt = M_T_NP[ti]
        vt = VAR_T_NP[ti]
        zt = (1.0 - mt) * x0 + mt * y + np.sqrt(max(vt, 0.0)) * eps
        obj = mt * (y - x0) + np.sqrt(max(vt, 0.0)) * eps
        rec = zt - obj
        err = float(np.max(np.abs(rec - x0)))
        if err > 1e-10:
            raise RuntimeError(f"Bridge x0 algebra preflight failed at t={ti}: {err:.3e}")
    z = y.copy()
    for step_idx, ti in enumerate(BRIDGE_SAMPLE_TIMESTEPS):
        x0_hat = x0
        if step_idx == len(BRIDGE_SAMPLE_TIMESTEPS) - 1:
            z = x0_hat
            break
        ni = BRIDGE_SAMPLE_TIMESTEPS[step_idx + 1]
        mt = M_T_NP[ti]
        mn = M_T_NP[ni]
        vt = VAR_T_NP[ti]
        vn = VAR_T_NP[ni]
        sigma2 = (vt - vn * (1.0 - mt) ** 2 / max((1.0 - mn) ** 2, 1e-20)) * vn / max(vt, 1e-20)
        sigma2 = max(float(sigma2), 0.0)
        if sigma2 > vn + 1e-08:
            raise RuntimeError(f"Invalid bridge posterior variance at {ti}->{ni}: {sigma2} > {vn}")
        residual = max(vn - sigma2, 0.0)
        coeff = np.sqrt(residual / max(vt, 1e-20))
        mean = (1.0 - mn) * x0_hat + mn * y + coeff * (z - (1.0 - mt) * x0_hat - mt * y)
        z = mean + np.sqrt(sigma2) * BRIDGE_ETA * rng.normal(size=z.shape)
        if not np.all(np.isfinite(z)):
            raise RuntimeError(f"Non-finite bridge sampler state at {ti}->{ni}")
    final_err = float(np.max(np.abs(z - x0)))
    if final_err > 1e-10:
        raise RuntimeError(f"Bridge reverse sampler preflight failed: final error={final_err:.3e}")
    print("[PASS] BBDM grad-objective algebra + accelerated reverse sampler preflight passed.")


_validate_bridge_numpy()


def denoiser_forward(z, t, source_mu_norm, training=False):
    t_input = tf.cast(tf.expand_dims(t, 1), tf.float32)
    return denoiser([z, t_input, source_mu_norm], training=training)


def rmse_per_case(y_true, y_pred):
    return tf.sqrt(tf.reduce_mean(tf.square(y_pred - y_true), axis=[1, 2, 3, 4]) + 1e-10)


def delta_rmse_per_case(xb, y_true, y_pred):
    real_delta_abs = tf.abs(y_true - xb)
    return tf.sqrt(tf.reduce_mean((1.0 + 5.0 * real_delta_abs) * tf.square(y_pred - y_true), axis=[1, 2, 3, 4]) + 1e-10)


def gm_rmse_per_case(y_true, y_pred):
    if GM_MASK is None:
        return tf.zeros([tf.shape(y_true)[0]], tf.float32)
    gm = tf.reshape(GM_MASK, [1, rows, columns, heights])
    den = tf.reduce_sum(gm, axis=[1, 2, 3]) + 1e-08
    sq = tf.square(y_pred[..., 0] - y_true[..., 0]) * gm
    return tf.sqrt(tf.reduce_sum(sq, axis=[1, 2, 3]) / den + 1e-10)


def weighted_mean_tf(values, weights):
    weights = tf.cast(weights, tf.float32)
    values = tf.cast(values, tf.float32)
    return tf.reduce_sum(values * weights) / (tf.reduce_sum(weights) + 1e-08)


def weighted_objective_tf(values, weights):
    return weighted_mean_tf(values, weights)


def diagnostic_batch_metrics(xb, yb, fake):
    xb = tf.cast(xb, tf.float32)
    yb = tf.cast(yb, tf.float32)
    fake = tf.cast(fake, tf.float32)
    rmse = rmse_per_case(yb, fake)
    delta_rmse = delta_rmse_per_case(xb, yb, fake)
    if GM_MASK is None or CSF_MASK is None:
        nanv = tf.fill([tf.shape(xb)[0]], tf.constant(np.nan, tf.float32))
        return (rmse, delta_rmse, nanv, nanv, nanv)
    gm = tf.reshape(GM_MASK, [1, rows, columns, heights])
    csf = tf.reshape(CSF_MASK, [1, rows, columns, heights])
    gm_den = tf.reduce_sum(gm, axis=[1, 2, 3]) + 1e-08
    csf_den = tf.reduce_sum(csf, axis=[1, 2, 3]) + 1e-08
    gm_sq = tf.square(fake[..., 0] - yb[..., 0]) * gm
    csf_sq = tf.square(fake[..., 1] - yb[..., 1]) * csf
    gm_rmse = tf.sqrt(tf.reduce_sum(gm_sq, axis=[1, 2, 3]) / gm_den + 1e-10)
    csf_rmse = tf.sqrt(tf.reduce_sum(csf_sq, axis=[1, 2, 3]) / csf_den + 1e-10)
    pred_change = (fake[..., 0] - xb[..., 0]) * gm
    true_change = (yb[..., 0] - xb[..., 0]) * gm
    pred_mean = tf.reduce_sum(pred_change, axis=[1, 2, 3]) / gm_den
    true_mean = tf.reduce_sum(true_change, axis=[1, 2, 3]) / gm_den
    pred_c = (pred_change - pred_mean[:, None, None, None]) * gm
    true_c = (true_change - true_mean[:, None, None, None]) * gm
    cov = tf.reduce_sum(pred_c * true_c, axis=[1, 2, 3])
    var_p = tf.reduce_sum(tf.square(pred_c), axis=[1, 2, 3])
    var_t = tf.reduce_sum(tf.square(true_c), axis=[1, 2, 3])
    gm_corr = cov / (tf.sqrt(var_p * var_t) + 1e-08)
    return (rmse, delta_rmse, gm_rmse, csf_rmse, gm_corr)


def stateless_noise64(case_ids, stream):
    case_ids = tf.cast(case_ids, tf.int32)
    seed0 = tf.cast(EVAL_RANDOM_SEED + int(stream), tf.int32)

    def one(cid):
        return tf.random.stateless_normal((n_latent,), seed=tf.stack([seed0, cid]), dtype=tf.float32)

    return tf.map_fn(one, case_ids, dtype=tf.float32)


def stateless_noise_k64(case_ids, stream):
    case_ids = tf.cast(case_ids, tf.int32)
    seed0 = tf.cast(EVAL_RANDOM_SEED + int(stream), tf.int32)

    def one(cid):
        return tf.random.stateless_normal((k, n_latent), seed=tf.stack([seed0, cid]), dtype=tf.float32)

    return tf.map_fn(one, case_ids, dtype=tf.float32)


@tf.function
def original_m1_fixed_posterior(mu_x, logvar_x, cond_b, x_b, case_ids):
    mu_r = tf.repeat(tf.expand_dims(tf.cast(mu_x, tf.float32), 1), k, axis=1)
    lv_r = tf.repeat(tf.expand_dims(tf.cast(logvar_x, tf.float32), 1), k, axis=1)
    eps = stateless_noise_k64(case_ids, stream=7)
    z = mu_r + tf.exp(0.5 * lv_r) * eps
    return decoder([z, cond_b, x_b], training=False)


@tf.function
def adapter_oracle_from_mu_y(mu_y, cond_b, x_b):
    z_dec = adapter(tf.cast(mu_y, tf.float32), training=False)
    return decoder([repeat_decoder_code(z_dec), cond_b, x_b], training=False)


@tf.function
def zero_latent_decode(cond_b, x_b):
    z0 = tf.zeros([tf.shape(x_b)[0], k, n_latent], tf.float32)
    return decoder([z0, cond_b, x_b], training=False)


def evaluate_full_validation_baselines(include_adapter=False):
    rows_out = []
    for idx in range(training_data_count):
        split_str = str(idx).zfill(2)
        x_path, y_path, z_path, sw, _ = paths_for_mode("Validating", split_str)
        X_mm = np.load(x_path, mmap_mode="r")
        Y_mm = np.load(y_path, mmap_mode="r")
        z = np.load(z_path)
        cond, _, _, _, _ = build_cond_from_z(z)
        icv_x = (z[:, 7] / ICV_standard).astype(np.float32)
        icv_y = (z[:, 8] / ICV_standard).astype(np.float32)
        case_ids = (int(split_str) * 100000 + np.arange(len(z))).astype(np.int32)
        for start in range(0, len(z), FINAL_EVAL_BATCH_SIZE):
            stop = min(start + FINAL_EVAL_BATCH_SIZE, len(z))
            xb = crop_norm_batch(X_mm, start, stop, icv_x)
            yb = crop_norm_batch(Y_mm, start, stop, icv_y)
            cb = tf.convert_to_tensor(cond[start:stop], tf.float32)
            xbt = tf.convert_to_tensor(xb, tf.float32)
            ybt = tf.convert_to_tensor(yb, tf.float32)
            ids = tf.convert_to_tensor(case_ids[start:stop], tf.int32)
            mx, lx, _ = encoder([xbt, cb], training=False)
            my, _, _ = encoder([ybt, cb], training=False)
            preds = {
                "Identity": xbt,
                "Original_M1": original_m1_fixed_posterior(mx, lx, cb, xbt, ids),
                "D_zero": zero_latent_decode(cb, xbt),
            }
            if include_adapter:
                preds["Adapter_oracle_muY"] = adapter_oracle_from_mu_y(my, cb, xbt)
            for method, pred in preds.items():
                rm, dr, gm, cs, cr = diagnostic_batch_metrics(xbt, ybt, pred)
                for j in range(stop - start):
                    rows_out.append(
                        {
                            "Method": method,
                            "Split": split_str,
                            "RMSE": float(rm[j]),
                            "Delta_RMSE": float(dr[j]),
                            "GM_RMSE": float(gm[j]),
                            "CSF_RMSE": float(cs[j]),
                            "GM_Change_Corr": float(cr[j]),
                            "SampleWeight": float(sw[start + j]),
                        }
                    )
        del X_mm, Y_mm, z
        gc.collect()
        print(f"  [BASELINE Validating] split {split_str} done", flush=True)
    df = pd.DataFrame(rows_out)
    return df


def summarize_methods(df):
    out = []
    for method, g in df.groupby("Method"):
        w = g["SampleWeight"].values.astype(np.float64)
        rec = {"Method": method, "N": int(len(g))}
        for col in ["RMSE", "Delta_RMSE", "GM_RMSE", "CSF_RMSE", "GM_Change_Corr"]:
            v = g[col].values.astype(np.float64)
            good = np.isfinite(v)
            rec[col] = float(np.mean(v[good])) if np.any(good) else np.nan
            rec["Weighted_" + col] = (
                float(np.sum(v[good] * w[good]) / (np.sum(w[good]) + 1e-12)) if np.any(good) else np.nan
            )
        out.append(rec)
    return pd.DataFrame(out)


if os.path.exists(baseline_csv_path) and (not FORCE_REBUILD_COMMON):
    baseline_summary = pd.read_csv(baseline_csv_path)
    print(f"[INFO] Loaded existing common baseline summary: {baseline_csv_path}")
else:
    print("\n========== Step 0: Full-Validation baseline anchors ==========")
    _baseline_cases = evaluate_full_validation_baselines(include_adapter=False)
    baseline_summary = summarize_methods(_baseline_cases)
    baseline_summary.to_csv(baseline_csv_path, index=False)
    del _baseline_cases
print(baseline_summary[["Method", "RMSE", "Delta_RMSE"]].to_string(index=False))


def adapter_loss_components(x_b, y_b, mu_y, cond_b):
    z_dec = adapter(mu_y, training=True)
    pred = decoder([repeat_decoder_code(z_dec), cond_b, x_b], training=False)
    rm = rmse_per_case(y_b, pred)
    dr = delta_rmse_per_case(x_b, y_b, pred)
    gm = gm_rmse_per_case(y_b, pred)
    return (pred, rm, dr, gm)


adapter_optimizer = Adam(learning_rate=ADAPTER_INITIAL_LR, clipnorm=1.0)


@tf.function
def train_adapter_step(x_b, y_b, mu_y, cond_b, sw_b):
    with tf.GradientTape() as tape:
        _, rm, dr, gm = adapter_loss_components(x_b, y_b, mu_y, cond_b)
        per_case = rm + ADAPTER_DELTA_WEIGHT * dr + ADAPTER_GM_WEIGHT * gm
        loss = weighted_objective_tf(per_case, sw_b)
    grads = tape.gradient(loss, adapter.trainable_variables)
    pairs = [(g, v) for g, v in zip(grads, adapter.trainable_variables) if g is not None]
    adapter_optimizer.apply_gradients(pairs)
    return (loss, weighted_mean_tf(rm, sw_b), weighted_mean_tf(dr, sw_b), weighted_mean_tf(gm, sw_b))


def train_common_adapter():
    print("\n========== Step 1: Train common DecoderAdapter on raw mu_Y ==========")
    order = np.random.RandomState(COMMON_SPLIT_SEED).permutation(training_data_count)
    for order_idx, train_idx in enumerate(order):
        split_str = str(int(train_idx)).zfill(2)
        mu_x, mu_y, z, cond, sw, age, cdr, apoe, race = get_or_build_train_latents(split_str)
        x_path, y_path, _ = training_paths(split_str)
        X_mm = np.load(x_path, mmap_mode="r")
        Y_mm = np.load(y_path, mmap_mode="r")
        icv_x = (z[:, 7] / ICV_standard).astype(np.float32)
        icv_y = (z[:, 8] / ICV_standard).astype(np.float32)
        for ep in range(ADAPTER_EPOCHS_PER_SPLIT):
            rng = np.random.RandomState(COMMON_SPLIT_SEED + order_idx * 100 + ep)
            indices = rng.permutation(len(z))
            losses = []
            for pos in range(0, len(indices), ADAPTER_BATCH_SIZE):
                inds = indices[pos : pos + ADAPTER_BATCH_SIZE]
                xb = crop_norm_indices(X_mm, inds, icv_x)
                yb = crop_norm_indices(Y_mm, inds, icv_y)
                vals = train_adapter_step(
                    tf.convert_to_tensor(xb, tf.float32),
                    tf.convert_to_tensor(yb, tf.float32),
                    tf.convert_to_tensor(mu_y[inds], tf.float32),
                    tf.convert_to_tensor(cond[inds], tf.float32),
                    tf.convert_to_tensor(sw[inds], tf.float32),
                )
                losses.append(float(vals[0].numpy()))
            print(
                f"  [ADAPTER] split {split_str} ({order_idx + 1}/{training_data_count}) epoch {ep + 1}/{ADAPTER_EPOCHS_PER_SPLIT} loss={np.mean(losses):.6f}",
                flush=True,
            )
        del X_mm, Y_mm, mu_x, mu_y, z, cond, sw, age, cdr, apoe, race
        gc.collect()
    adapter.save_weights(adapter_weights_path)
    print(f"[INFO] Common Adapter saved: {adapter_weights_path}")


if os.path.exists(adapter_weights_path) and (not FORCE_REBUILD_COMMON):
    adapter.load_weights(adapter_weights_path)
    print(f"[INFO] Loaded existing common Adapter: {adapter_weights_path}")
else:
    train_common_adapter()
adapter.trainable = False
print("\n========== Step 1 evaluation: Adapter(mu_Y) oracle reference ==========")
if os.path.exists(adapter_eval_csv_path) and (not FORCE_REBUILD_COMMON):
    adapter_summary = pd.read_csv(adapter_eval_csv_path)
    print(f"[INFO] Loaded existing common Adapter oracle summary: {adapter_eval_csv_path}")
else:
    _adapter_cases = evaluate_full_validation_baselines(include_adapter=True)
    adapter_summary = summarize_methods(_adapter_cases)
    adapter_summary.to_csv(adapter_eval_csv_path, index=False)
    del _adapter_cases
print(adapter_summary[["Method", "RMSE", "Delta_RMSE"]].to_string(index=False))


def _metric(summary_df, method, col="RMSE"):
    vals = summary_df.loc[summary_df.Method == method, col].values
    if len(vals) != 1:
        raise RuntimeError(f"Missing/duplicated summary row for {method}")
    return float(vals[0])


rmse_d0 = _metric(adapter_summary, "D_zero")
rmse_oracle = _metric(adapter_summary, "Adapter_oracle_muY")
if rmse_oracle >= rmse_d0:
    msg = f"Adapter feasibility gate failed: oracle RMSE {rmse_oracle:.6f} >= D(z=0) RMSE {rmse_d0:.6f}."
    if FAIL_IF_ADAPTER_NOT_BETTER_D0:
        raise RuntimeError(msg + " Latent-model training stopped by design.")
    print("[WARNING] " + msg)
else:
    print(f"[PASS] Adapter oracle beats D(z=0): {rmse_oracle:.6f} < {rmse_d0:.6f}")


@tf.function
def bridge_sample(source_mu_raw, cond_b, case_ids):
    source_norm = normalize_mu_x(source_mu_raw)
    z = tf.identity(source_norm)
    for step_idx in range(len(BRIDGE_SAMPLE_TIMESTEPS)):
        t_idx = BRIDGE_SAMPLE_TIMESTEPS[step_idx]
        t = tf.fill([tf.shape(z)[0]], tf.cast(t_idx, tf.int32))
        objective_hat = denoiser_forward(z, t, source_norm, training=False)
        x0_hat = bridge_predict_x0(z, objective_hat)
        if step_idx == len(BRIDGE_SAMPLE_TIMESTEPS) - 1:
            z = x0_hat
            break
        next_idx = BRIDGE_SAMPLE_TIMESTEPS[step_idx + 1]
        mt = tf.gather(m_t_schedule, t_idx)
        mn = tf.gather(m_t_schedule, next_idx)
        vt = tf.gather(variance_t_schedule, t_idx)
        vn = tf.gather(variance_t_schedule, next_idx)
        sigma2 = (vt - vn * tf.square(1.0 - mt) / tf.maximum(tf.square(1.0 - mn), 1e-12)) * vn / tf.maximum(vt, 1e-12)
        sigma2 = tf.clip_by_value(sigma2, 0.0, tf.maximum(vn, 0.0))
        sigma = tf.sqrt(sigma2) * tf.cast(BRIDGE_ETA, tf.float32)
        residual_var = tf.maximum(vn - sigma2, 0.0)
        residual_coeff = tf.sqrt(residual_var / tf.maximum(vt, 1e-12))
        mean = (1.0 - mn) * x0_hat + mn * source_norm + residual_coeff * (z - (1.0 - mt) * x0_hat - mt * source_norm)
        if BRIDGE_ETA > 0.0:
            step_noise = stateless_noise64(case_ids, stream=1000 + step_idx)
            z = mean + sigma * step_noise
        else:
            z = mean
        tf.debugging.assert_all_finite(z, "Non-finite Brownian-Bridge sampler state.")
    return z


@tf.function
def generate_full_from_mu_x(mu_x, cond_b, case_ids, x_b):
    mu_y_norm_pred = bridge_sample(mu_x, cond_b, case_ids)
    mu_y_pred = denormalize_mu_y(mu_y_norm_pred)
    z_dec = adapter(mu_y_pred, training=False)
    fake = decoder([repeat_decoder_code(z_dec), cond_b, x_b], training=False)
    return (mu_y_norm_pred, mu_y_pred, fake)


@tf.function
def eval_diffusion_loss(mu_x, mu_y, cond_b, case_ids):
    source_norm = normalize_mu_x(mu_x)
    target_norm = normalize_mu_y(mu_y)
    t = tf.math.floormod(
        case_ids * tf.constant(1103515245, tf.int32) + tf.constant(12345, tf.int32), tf.constant(TIMESTEPS, tf.int32)
    )
    noise = stateless_noise64(case_ids, stream=13)
    z_t, objective_target = bridge_q_sample(target_norm, source_norm, t, noise)
    objective_hat = denoiser_forward(z_t, t, source_norm, training=False)
    return tf.reduce_mean(tf.abs(objective_target - objective_hat), axis=1)


diff_optimizer = Adam(learning_rate=MODEL_INITIAL_LR, clipnorm=1.0)


class DenoiserEMA(tf.Module):

    def __init__(self, variables, decay):
        super(DenoiserEMA, self).__init__(name="denoiser_ema")
        self.decay = tf.constant(float(decay), tf.float32)
        self.shadow = [
            tf.Variable(v.read_value(), trainable=False, name=f"ema_shadow_{ii:03d}") for ii, v in enumerate(variables)
        ]

    @tf.function
    def update(self, variables):
        one_minus = tf.constant(1.0, tf.float32) - self.decay
        for s, v in zip(self.shadow, variables):
            s.assign(self.decay * s + one_minus * tf.cast(v, s.dtype))


diff_ema = DenoiserEMA(denoiser.trainable_variables, EMA_DECAY)
training_state = tf.train.Checkpoint(
    denoiser=denoiser, optimizer=diff_optimizer, train_rng=train_rng, diff_ema=diff_ema
)


def swap_denoiser_to_ema():
    raw = [v.numpy() for v in denoiser.trainable_variables]
    if len(diff_ema.shadow) != len(denoiser.trainable_variables):
        raise RuntimeError("EMA shadow/trainable variable-count mismatch.")
    for v, avg in zip(denoiser.trainable_variables, diff_ema.shadow):
        v.assign(avg)
    return raw


def restore_denoiser_trainable(raw_values):
    if len(raw_values) != len(denoiser.trainable_variables):
        raise RuntimeError("EMA restore variable-count mismatch.")
    for v, val in zip(denoiser.trainable_variables, raw_values):
        v.assign(val)


if resume_state_path:
    print(f"[INFO] Restoring latent model + Adam + RNG: {resume_state_path}")
    status = training_state.restore(resume_state_path)
    try:
        status.expect_partial()
    except Exception:
        pass


@tf.function
def train_denoiser_step(mu_x, mu_y, cond_b, x_b, y_b, sw_b):
    mu_x = tf.cast(mu_x, tf.float32)
    mu_y = tf.cast(mu_y, tf.float32)
    cond_b = tf.cast(cond_b, tf.float32)
    sw_b = tf.cast(sw_b, tf.float32)
    source_norm = tf.stop_gradient(normalize_mu_x(mu_x))
    target_norm = tf.stop_gradient(normalize_mu_y(mu_y))
    with tf.GradientTape() as tape:
        batch_sz = tf.shape(mu_x)[0]
        t = train_rng.uniform((batch_sz,), minval=0, maxval=TIMESTEPS, dtype=tf.int32)
        noise = train_rng.normal(tf.shape(target_norm), dtype=tf.float32)
        z_t, objective_target = bridge_q_sample(target_norm, source_norm, t, noise)
        objective_hat = denoiser_forward(z_t, t, source_norm, training=True)
        latent_per = tf.reduce_mean(tf.abs(objective_target - objective_hat), axis=1)
        latent_loss = weighted_objective_tf(latent_per, sw_b)
        target_hat_norm = bridge_predict_x0(z_t, objective_hat)
        mu_target_hat = denormalize_mu_y(target_hat_norm)
        z_dec = adapter(mu_target_hat, training=False)
        y_pred = decoder([repeat_decoder_code(z_dec), cond_b, x_b], training=False)
        rm = rmse_per_case(y_b, y_pred)
        dr = delta_rmse_per_case(x_b, y_b, y_pred)
        pixel_per = rm + 5.0 * dr
        pixel_loss = weighted_objective_tf(pixel_per, sw_b)
        total_loss = latent_loss + PIXEL_ANCHOR_LAMBDA * pixel_loss
    grads = tape.gradient(total_loss, denoiser.trainable_variables)
    valid = [(g, v) for g, v in zip(grads, denoiser.trainable_variables) if g is not None]
    for g, _ in valid:
        tf.debugging.assert_all_finite(g, "Non-finite latent-model gradient detected.")
    diff_optimizer.apply_gradients(valid)
    diff_ema.update(denoiser.trainable_variables)
    grad_norm = tf.linalg.global_norm([g for g, _ in valid]) if valid else tf.constant(0.0, tf.float32)
    tf.debugging.assert_all_finite(total_loss, "Non-finite total latent-model loss.")
    rm_weighted = weighted_mean_tf(rm, sw_b)
    dr_weighted = weighted_mean_tf(dr, sw_b)
    return (latent_loss, pixel_loss, rm_weighted, dr_weighted, grad_norm)


FAST_CACHE = {}


def build_fast_val_cache():
    print("\n========== Precomputing FastVal means: first validation blocks ==========")
    for idx in range(min(4, training_data_count)):
        split_str = str(idx).zfill(2)
        x_path, y_path, z_path, sw, _ = paths_for_mode("Validating", split_str)
        z = np.load(z_path)
        cond, age, cdr, apoe, race = build_cond_from_z(z)
        mu_x, mu_y = encode_split_means(
            x_path, y_path, z, cond, ENCODER_PRECOMPUTE_BATCH_SIZE, f"Validating latent {split_str}"
        )
        case_ids = (int(split_str) * 100000 + np.arange(len(z))).astype(np.int32)
        FAST_CACHE[split_str] = {
            "mu_x": mu_x,
            "mu_y": mu_y,
            "cond": cond,
            "sw": np.asarray(sw, np.float32),
            "case_ids": case_ids,
            "z": z,
        }


def weighted_mean_np(values, weights):
    values = np.asarray(values, np.float64)
    weights = np.asarray(weights, np.float64)
    return float(np.sum(values * weights) / (np.sum(weights) + 1e-12))


def evaluate_fast_val():
    all_rmse = []
    all_delta = []
    all_gm = []
    all_csf = []
    all_corr = []
    all_bridge = []
    all_sw = []
    for idx in range(min(4, training_data_count)):
        split_str = str(idx).zfill(2)
        cache = FAST_CACHE[split_str]
        x_path, y_path, _, _, _ = paths_for_mode("Validating", split_str)
        X_mm = np.load(x_path, mmap_mode="r")
        Y_mm = np.load(y_path, mmap_mode="r")
        z = cache["z"]
        cond = cache["cond"]
        sw = cache["sw"]
        case_ids = cache["case_ids"]
        icv_x = (z[:, 7] / ICV_standard).astype(np.float32)
        icv_y = (z[:, 8] / ICV_standard).astype(np.float32)
        for start in range(0, len(z), FAST_VAL_BATCH_SIZE):
            stop = min(start + FAST_VAL_BATCH_SIZE, len(z))
            xb = crop_norm_batch(X_mm, start, stop, icv_x)
            yb = crop_norm_batch(Y_mm, start, stop, icv_y)
            cb = tf.convert_to_tensor(cond[start:stop], tf.float32)
            ids = tf.convert_to_tensor(case_ids[start:stop], tf.int32)
            xbt = tf.convert_to_tensor(xb, tf.float32)
            _, _, fake = generate_full_from_mu_x(cache["mu_x"][start:stop], cb, ids, xbt)
            rm, dr, gm, cs, cr = diagnostic_batch_metrics(xb, yb, fake)
            d = eval_diffusion_loss(cache["mu_x"][start:stop], cache["mu_y"][start:stop], cb, ids)
            all_rmse.extend(rm.numpy())
            all_delta.extend(dr.numpy())
            all_gm.extend(gm.numpy())
            all_csf.extend(cs.numpy())
            all_corr.extend(cr.numpy())
            all_bridge.extend(d.numpy())
            all_sw.extend(sw[start:stop])
        del X_mm, Y_mm
    w = np.asarray(all_sw, np.float64)

    def wm(v):
        v = np.asarray(v, np.float64)
        good = np.isfinite(v)
        return weighted_mean_np(v[good], w[good]) if np.any(good) else np.nan

    out = {
        "val_rmse": wm(all_rmse),
        "val_delta_rmse": wm(all_delta),
        "val_gm_rmse": wm(all_gm),
        "val_csf_rmse": wm(all_csf),
        "val_gm_change_corr": wm(all_corr),
    }
    out["val_bridge_loss"] = wm(all_bridge)
    return out


def run_full_evaluation(mode, checkpoint_tag="best"):
    rows_out = []
    for idx in range(training_data_count):
        split_str = str(idx).zfill(2)
        x_path, y_path, z_path, sw, dataset_name = paths_for_mode(mode, split_str)
        X_mm = np.load(x_path, mmap_mode="r")
        Y_mm = np.load(y_path, mmap_mode="r")
        z = np.load(z_path)
        cond, age, cdr, apoe, race = build_cond_from_z(z)
        icv_x = (z[:, 7] / ICV_standard).astype(np.float32)
        icv_y = (z[:, 8] / ICV_standard).astype(np.float32)
        mode_offset = 0 if mode == "Validating" else 100000000
        case_ids = (mode_offset + int(split_str) * 100000 + np.arange(len(z))).astype(np.int32)
        for start in range(0, len(z), FINAL_EVAL_BATCH_SIZE):
            stop = min(start + FINAL_EVAL_BATCH_SIZE, len(z))
            xb = crop_norm_batch(X_mm, start, stop, icv_x)
            yb = crop_norm_batch(Y_mm, start, stop, icv_y)
            cb = tf.convert_to_tensor(cond[start:stop], tf.float32)
            xbt = tf.convert_to_tensor(xb, tf.float32)
            mx, _, _ = encoder([xbt, cb], training=False)
            ids = tf.convert_to_tensor(case_ids[start:stop], tf.int32)
            _, mu_y_pred, fake = generate_full_from_mu_x(mx, cb, ids, xbt)
            rm, dr, gm, cs, cr = diagnostic_batch_metrics(xb, yb, fake)
            for j in range(stop - start):
                ii = start + j
                rows_out.append(
                    {
                        "Checkpoint": checkpoint_tag,
                        "Mode": mode,
                        "Split": split_str,
                        "FollowUp_Yr": float(cond[ii, 0]),
                        "Base_Age": float(age[ii] * 10.0 + 50.0),
                        "Gender": float(cond[ii, 2]),
                        "APOE": float(apoe[ii]),
                        "CDR_Class": float(cdr[ii]),
                        "RMSE": float(rm[j]),
                        "Delta_RMSE": float(dr[j]),
                        "GM_RMSE": float(gm[j]),
                        "CSF_RMSE": float(cs[j]),
                        "GM_Change_Corr": float(cr[j]),
                        "SampleWeight": float(sw[ii]),
                    }
                )
        del X_mm, Y_mm, z
        gc.collect()
        print(f"  [FULL {mode}] split {split_str} done", flush=True)
    df = pd.DataFrame(rows_out)
    out_path = os.path.join(
        dst, img_folder, "eval", f"FINAL_EVAL_{mode}_{str(global_epoch).zfill(3)}_{checkpoint_tag}.csv"
    )
    df.to_csv(out_path, index=False)
    summary = {
        "Mode": mode,
        "Checkpoint": checkpoint_tag,
        "RMSE": float(df.RMSE.mean()),
        "Delta_RMSE": float(df.Delta_RMSE.mean()),
        "GM_RMSE": float(df.GM_RMSE.mean()),
        "CSF_RMSE": float(df.CSF_RMSE.mean()),
        "GM_Change_Corr": float(df.GM_Change_Corr.mean()),
    }
    print(f"[FULL {mode}] {summary}")
    return summary


_order_override = os.environ.get("COMMON_SPLIT_ORDER", "").strip()
if _order_override:
    splits_order = np.asarray([int(x.strip()) for x in _order_override.split(",") if x.strip() != ""], dtype=np.int32)
    if len(splits_order) != training_data_count or sorted(splits_order.tolist()) != list(range(training_data_count)):
        raise ValueError("COMMON_SPLIT_ORDER must contain each split 0..19 exactly once.")
else:
    splits_order = np.random.RandomState(COMMON_SPLIT_SEED).permutation(training_data_count)
print(f"[INFO] Common split order: {splits_order.tolist()}")
metadata = {
    "version": "latent_bridge",
    "run_mode": run_mode,
    "model_type": model_type,
    "scientific_label": scientific_label,
    "global_epoch": global_epoch,
    "M1_base_generator": m1_gen_file,
    "M1_base_split": M1_BASE_SPLIT,
    "M1_base_epoch": M1_BASE_EPOCH,
    "common_adapter": adapter_weights_path,
    "latent_normalization": latent_norm_path,
    "split_order": splits_order.tolist(),
    "shared_normalization": "pooled_training_muX_muY_same_affine_transform",
    "diff_epochs_per_split": DIFF_EPOCHS_PER_SPLIT,
    "diff_batch_size": DIFF_BATCH_SIZE,
    "pixel_anchor_lambda": PIXEL_ANCHOR_LAMBDA,
    "training_target": "future posterior mean mu_Y endpoint",
    "source_condition": "baseline posterior mean mu_X only",
    "adapter_input": "raw mu_Y / denormalized predicted mu_Y",
    "adapter_frozen_during_training": True,
    "encoder_decoder_frozen": True,
    "model_initial_lr": MODEL_INITIAL_LR,
    "ema_decay": EMA_DECAY,
    "timesteps": TIMESTEPS,
    "bridge_mt": "linear_0.001_to_0.999",
    "bridge_max_var": BRIDGE_MAX_VAR,
    "bridge_max_var_source": (
        "auto_from_training_latent_delta" if _BRIDGE_MAX_VAR_ENV in ("", "auto") else "environment_override"
    ),
    "latent_delta_stats": LATENT_DELTA_STATS,
    "bridge_noise_to_delta": BRIDGE_NOISE_TO_DELTA,
    "bridge_objective": "grad_xt_minus_x0",
    "bridge_loss": "L1",
    "bridge_sample_steps": len(BRIDGE_SAMPLE_TIMESTEPS),
    "bridge_eta": BRIDGE_ETA,
    "source_endpoint": "normalized_mu_X",
    "target_endpoint": "normalized_mu_Y",
    "test_used_for_selection": False,
    "brain_labels_info": BRAIN_LABEL_INFO,
}
with open(os.path.join(dst, img_folder, "meta", "run_config.json"), "w") as f:
    json.dump(metadata, f, indent=2)
build_fast_val_cache()
csv_path = os.path.join(dst, img_folder, "csv", f"model_{img_folder}_{str(global_epoch).zfill(3)}_bridge_log.csv")
if os.path.exists(csv_path) and start_step == 0:
    raise FileExistsError(
        f"Existing log found; refusing to mix runs: {csv_path}. Use explicit resume or a new global_epoch."
    )
log_rows = pd.read_csv(csv_path).to_dict("records") if os.path.exists(csv_path) else []
end_step = min(training_data_count, start_step + max(0, MAX_SPLITS))
if end_step <= start_step:
    raise ValueError(f"No splits scheduled: START_STEP={start_step}, MAX_SPLITS={MAX_SPLITS}")
last_state_path = None
last_epoch_checkpoint = None
for step_count, train_idx in enumerate(splits_order):
    if step_count < start_step or step_count >= end_step:
        continue
    split_str = str(int(train_idx)).zfill(2)
    lr = MODEL_INITIAL_LR * DENOISER_LR_DECAY_PER_SPLIT**step_count
    K.set_value(diff_optimizer.learning_rate, lr)
    print(
        f"\n========== Train split {split_str} ({step_count + 1}/{training_data_count}) | {'Bridge'} LR={lr:.3e} =========="
    )
    mu_x, mu_y, z, cond, sw, age, cdr, apoe, race = get_or_build_train_latents(split_str)
    x_path, y_path, _ = training_paths(split_str)
    X_mm = np.load(x_path, mmap_mode="r")
    Y_mm = np.load(y_path, mmap_mode="r")
    icv_x = (z[:, 7] / ICV_standard).astype(np.float32)
    icv_y = (z[:, 8] / ICV_standard).astype(np.float32)
    for epoch in range(DIFF_EPOCHS_PER_SPLIT):
        t0 = time.time()
        losses = []
        pixels = []
        rms = []
        drs = []
        gnorms = []
        rng = np.random.RandomState(COMMON_SPLIT_SEED + 10000 + step_count * 100 + epoch)
        indices = rng.permutation(len(z))
        for pos in range(0, len(indices), DIFF_BATCH_SIZE):
            inds = indices[pos : pos + DIFF_BATCH_SIZE]
            xb = crop_norm_indices(X_mm, inds, icv_x)
            yb = crop_norm_indices(Y_mm, inds, icv_y)
            vals = train_denoiser_step(
                tf.convert_to_tensor(mu_x[inds], tf.float32),
                tf.convert_to_tensor(mu_y[inds], tf.float32),
                tf.convert_to_tensor(cond[inds], tf.float32),
                tf.convert_to_tensor(xb, tf.float32),
                tf.convert_to_tensor(yb, tf.float32),
                tf.convert_to_tensor(sw[inds], tf.float32),
            )
            dl, pl, rr, dd, gn = [float(v.numpy()) for v in vals]
            losses.append(dl)
            pixels.append(pl)
            rms.append(rr)
            drs.append(dd)
            gnorms.append(gn)
        _raw_trainable = swap_denoiser_to_ema()
        try:
            metrics = evaluate_fast_val()
            elapsed = time.time() - t0
            fast_score = float(metrics["val_rmse"] + metrics["val_delta_rmse"])
            epoch_ckpt = os.path.join(
                dst,
                img_folder,
                "model",
                "diff",
                f"{'Denoiser'}_{str(global_epoch).zfill(3)}_split{split_str}_epoch{epoch:03d}_fast{fast_score:.6f}.h5",
            )
            denoiser.save_weights(epoch_ckpt)
            last_epoch_checkpoint = epoch_ckpt
        finally:
            restore_denoiser_trainable(_raw_trainable)
        row = {
            "epoch": epoch,
            "train_split": split_str,
            "step_count": step_count,
            "lr": lr,
            "pixel_loss": float(np.mean(pixels)),
            "train_pixel_rmse": float(np.mean(rms)),
            "train_pixel_delta_rmse": float(np.mean(drs)),
            "grad_norm": float(np.mean(gnorms)),
            **metrics,
            "fast_score": fast_score,
            "checkpoint_path": epoch_ckpt,
            "epoch_seconds": elapsed,
        }
        row["bridge_loss"] = float(np.mean(losses))
        log_rows.append(row)
        pd.DataFrame(log_rows).to_csv(csv_path, index=False)
        latent_val_key = "val_bridge_loss"
        latent_val_name = "BridgeLoss"
        print(
            f"  [FASTVAL] RMSE={metrics['val_rmse']:.6f} Delta={metrics['val_delta_rmse']:.6f} GM={metrics['val_gm_rmse']:.6f} {latent_val_name}={metrics[latent_val_key]:.6f} score={fast_score:.6f} time={elapsed / 60.0:.1f}m",
            flush=True,
        )
    state_prefix = os.path.join(dst, img_folder, "model", "state", f"state_after_step{step_count:02d}_split{split_str}")
    last_state_path = training_state.write(state_prefix)
    with open(os.path.join(dst, img_folder, "meta", "latest_state.json"), "w") as f:
        json.dump(
            {
                "completed_step": step_count,
                "next_start_step": step_count + 1,
                "split": split_str,
                "state_path": last_state_path,
                "last_epoch_checkpoint": last_epoch_checkpoint,
            },
            f,
            indent=2,
        )
    del X_mm, Y_mm, mu_x, mu_y, z, cond, sw, age, cdr, apoe, race
    gc.collect()
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass
log_df = pd.read_csv(csv_path)
run_log = log_df[(log_df["step_count"] >= 0) & (log_df["step_count"] < end_step)].copy()
run_log = run_log[np.isfinite(run_log["fast_score"])]
if len(run_log) == 0:
    raise RuntimeError("No valid Validation checkpoints were produced.")
candidate_df = run_log.nsmallest(max(1, FULLVAL_TOP_K), "fast_score").copy()
latest_row = run_log.sort_values(["step_count", "epoch"]).iloc[-1]
if latest_row["checkpoint_path"] not in set(candidate_df["checkpoint_path"].tolist()):
    candidate_df = pd.concat([candidate_df, pd.DataFrame([latest_row])], ignore_index=True)
candidate_summaries = []
for cand_idx, cand in candidate_df.reset_index(drop=True).iterrows():
    ckpt_path = str(cand["checkpoint_path"])
    tag = f"CAND{cand_idx:02d}_split{int(cand['train_split']):02d}_epoch{int(cand['epoch']):03d}"
    print(f"\n[INFO] Full-Validation candidate {cand_idx + 1}/{len(candidate_df)}: {ckpt_path}")
    denoiser.load_weights(ckpt_path)
    val_summary = run_full_evaluation("Validating", checkpoint_tag=tag)
    val_summary["Candidate_Path"] = ckpt_path
    val_summary["Fast_Score"] = float(cand["fast_score"])
    val_summary["Full_Val_Selection_Score"] = float(val_summary["RMSE"] + val_summary["Delta_RMSE"])
    candidate_summaries.append(val_summary)
cand_summary_df = pd.DataFrame(candidate_summaries).sort_values("Full_Val_Selection_Score")
candidate_summary_path = os.path.join(
    dst, img_folder, "eval", f"FULL_VALIDATION_CANDIDATES_{str(global_epoch).zfill(3)}.csv"
)
cand_summary_df.to_csv(candidate_summary_path, index=False)
selected = cand_summary_df.iloc[0]
selected_checkpoint = str(selected["Candidate_Path"])
print(f"\n[INFO] Selected by FULL Validation: {selected_checkpoint}")
denoiser.load_weights(selected_checkpoint)
selected_val_summary = {
    k: selected[k] for k in ["Mode", "Checkpoint", "RMSE", "Delta_RMSE", "GM_RMSE", "CSF_RMSE", "GM_Change_Corr"]
}
summary_path = os.path.join(dst, img_folder, "eval", f"FINAL_METRICS_SUMMARY_{str(global_epoch).zfill(3)}_SELECTED.csv")
pd.DataFrame([selected_val_summary]).to_csv(summary_path, index=False)
rmse_m1 = _metric(adapter_summary, "Original_M1")
rmse_oracle = _metric(adapter_summary, "Adapter_oracle_muY")
rmse_full_val = float(selected["RMSE"])
den = rmse_m1 - rmse_oracle
recovery_pct = np.nan if abs(den) < 1e-12 else (rmse_m1 - rmse_full_val) / den * 100.0
final_meta = dict(metadata)
final_meta.update(
    {
        "start_step": start_step,
        "end_step_exclusive": end_step,
        "max_splits": MAX_SPLITS,
        "selected_checkpoint": selected_checkpoint,
        "selected_full_validation_score": float(selected["Full_Val_Selection_Score"]),
        "candidate_summary_csv": candidate_summary_path,
        "final_summary_csv": summary_path,
        "latest_resume_state": last_state_path,
        "validation_original_m1_rmse": rmse_m1,
        "validation_oracle_muY_rmse": rmse_oracle,
        "validation_full_rmse": rmse_full_val,
        "oracle_headroom_recovery_percent": None if np.isnan(recovery_pct) else float(recovery_pct),
    }
)
with open(os.path.join(dst, img_folder, "meta", "run_result.json"), "w") as f:
    json.dump(final_meta, f, indent=2)
print("\n========== Decoder-aligned latent-model training finished ==========")
print(f"[RESULT] Common Adapter: {adapter_weights_path}")
print(f"[RESULT] Selected {'denoiser'}: {selected_checkpoint}")
print(f"[RESULT] Validation Full RMSE: {rmse_full_val:.6f}")
print(
    f"[RESULT] Oracle-headroom recovery: {recovery_pct:.1f}%"
    if np.isfinite(recovery_pct)
    else "[RESULT] Oracle-headroom recovery: NA"
)
print(f"[RESULT] Final summary: {summary_path}")
if end_step < training_data_count:
    print(f"[RESULT] PARTIAL RUN complete. Resume with START_STEP={end_step} RESUME_STATE_PATH={last_state_path}")
