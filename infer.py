# Author: Yi-Tien Li
# Revised: 2026-12-18
# https://hub.tmu.edu.tw/en/persons/yi-tien-li/
# Copyright (c) 2026. All rights reserved. See RIGHTS.md for applicable rights and terms.

"""Generate morphometry maps and progression probabilities for a specified checkpoint."""

import os
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
import tensorflow as tf
from networks import (
    cdr_to_class,
    build_generator,
    build_decoder_adapter,
    build_latent_bridge_denoiser,
    build_progression_predictor,
)


from tensorflow.keras import backend as K
from sklearn.metrics import precision_recall_curve
from util import RACE_one_hot_encoding
from sampling import DEFAULT_SAMPLES, moments, scale_info, resolve_samples

k = 100
n_latent = 64
ICV_standard = 1494388.967
M3_PHASE2_SEED = 20261012
M3_PHASE2_ETA = 1.0
M3_SD_SAMPLES = DEFAULT_SAMPLES
CHANNELS = {"M0": 2, "M1": 4, "M2": 4, "M3": 6, "Oracle": 4}


def _build_and_load_m1_backbone(generator_path):
    enc, dec, gen = build_generator(128, 96, 112, 2, 64, 9)
    gen.load_weights(generator_path)
    enc.trainable = False
    dec.trainable = False
    gen.trainable = False
    return (enc, dec, gen)


def _repeat_decoder_code(z64):
    return tf.repeat(tf.expand_dims(tf.cast(z64, tf.float32), 1), k, axis=1)


def _normalize_mu_stage1(mu):
    return (tf.cast(mu, tf.float32) - MU_COMMON_MEAN) / (MU_COMMON_STD + 1e-06)


def _denormalize_mu_stage1(z):
    return tf.cast(z, tf.float32) * MU_COMMON_STD + MU_COMMON_MEAN


def _stateless_noise64_stage1(case_ids, seed0):
    case_ids = tf.cast(case_ids, tf.int32)
    seed0 = tf.cast(seed0, tf.int32)

    def one(cid):
        return tf.random.stateless_normal((n_latent,), seed=tf.stack([seed0, cid]), dtype=tf.float32)

    return tf.map_fn(one, case_ids, dtype=tf.float32)


def _bridge_sample_stage1(source_mu_raw, case_ids, eta, sample_stream):
    source_norm = _normalize_mu_stage1(source_mu_raw)
    z = tf.identity(source_norm)
    eta = tf.cast(eta, tf.float32)
    sample_stream = tf.cast(sample_stream, tf.int32)
    for step_idx in range(len(BRIDGE_SAMPLE_TIMESTEPS)):
        t_idx = BRIDGE_SAMPLE_TIMESTEPS[step_idx]
        t = tf.fill([tf.shape(z)[0]], tf.cast(t_idx, tf.int32))
        t_input = tf.cast(tf.expand_dims(t, 1), tf.float32)
        objective_hat = latent_model_stage1([z, t_input, source_norm], training=False)
        x0_hat = z - objective_hat
        if step_idx == len(BRIDGE_SAMPLE_TIMESTEPS) - 1:
            z = x0_hat
            break
        next_idx = BRIDGE_SAMPLE_TIMESTEPS[step_idx + 1]
        mt = tf.gather(BRIDGE_M_T, t_idx)
        mn = tf.gather(BRIDGE_M_T, next_idx)
        vt = tf.gather(BRIDGE_VAR_T, t_idx)
        vn = tf.gather(BRIDGE_VAR_T, next_idx)
        sigma2 = (vt - vn * tf.square(1.0 - mt) / tf.maximum(tf.square(1.0 - mn), 1e-12)) * vn / tf.maximum(vt, 1e-12)
        sigma2 = tf.clip_by_value(sigma2, 0.0, tf.maximum(vn, 0.0))
        sigma = tf.sqrt(sigma2) * eta
        residual_var = tf.maximum(vn - sigma2, 0.0)
        residual_coeff = tf.sqrt(residual_var / tf.maximum(vt, 1e-12))
        mean = (1.0 - mn) * x0_hat + mn * source_norm + residual_coeff * (z - (1.0 - mt) * x0_hat - mt * source_norm)
        seed0 = (
            tf.cast(M3_PHASE2_SEED, tf.int32)
            + sample_stream * tf.constant(1000, tf.int32)
            + tf.cast(step_idx, tf.int32)
        )
        step_noise = _stateless_noise64_stage1(case_ids, seed0)
        z = mean + sigma * step_noise
        tf.debugging.assert_all_finite(z, "Non-finite M3 Brownian-Bridge sampler state.")
    return z


def _m3_case_ids(mode_name, split_str, start, stop):
    mode_offset = {"training": 0, "validating": 10000000, "testing": 20000000}.get(str(mode_name).lower(), 30000000)
    return (mode_offset + int(split_str) * 100000 + np.arange(start, stop)).astype(np.int32)


def build_cond_and_target_from_z(z_v):
    yr_v = z_v[:, 2] - z_v[:, 1]
    Gender_v = z_v[:, 3]
    APOE_v = z_v[:, 4]
    baseline_cdr_class = cdr_to_class(z_v[:, 5])
    future_cdr_class = cdr_to_class(z_v[:, 6])
    target_v = (future_cdr_class > baseline_cdr_class).astype(np.float32)
    ICV_X_val_v = z_v[:, 7] / ICV_standard
    Age_v = (z_v[:, 1] - 50) / 10
    Race_oh_v = RACE_one_hot_encoding(z_v)[:, 9:]
    cond_v = np.concatenate(
        (
            np.expand_dims(yr_v, 1),
            np.expand_dims(Age_v, 1),
            np.expand_dims(Gender_v, 1),
            np.expand_dims(APOE_v, 1),
            np.expand_dims(baseline_cdr_class, 1),
            np.expand_dims(ICV_X_val_v, 1),
            Race_oh_v,
        ),
        axis=1,
    ).astype(np.float32)
    return (cond_v, target_v)


def get_best_f1_cutoff(y_true, y_prob):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    if len(np.unique(y_true)) < 2:
        return (np.nan, np.nan)
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return (0.5, np.nan)
    f1_values = 2.0 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-08)
    best_idx = int(np.nanargmax(f1_values))
    return (float(thresholds[best_idx]), float(f1_values[best_idx]))


def initialize(root, model, generator=None, adapted=None):
    global encoder_stage1, decoder_stage1, adapter_stage1, latent_model_stage1
    global MU_COMMON_MEAN, MU_COMMON_STD, BRIDGE_SAMPLE_TIMESTEPS, BRIDGE_M_T, BRIDGE_VAR_T
    if model in ("M0", "Oracle"):
        return
    if model == "M1":
        if not generator:
            raise ValueError("Supply --generator for M1")
        encoder_stage1, decoder_stage1, _ = _build_and_load_m1_backbone(str(generator))
        return
    meta_path = root / "Output_model_Diff_ShallowUncond_BridgeCalibratedFinal/meta/run_result.json"
    meta = json.loads(meta_path.read_text())
    if meta.get("model_type", "bridge") != "bridge":
        raise ValueError("Expected a Brownian bridge")

    def resolve(key):
        return str(root / meta[key])

    encoder_stage1, decoder_stage1, _ = _build_and_load_m1_backbone(resolve("M1_base_generator"))
    adapter_stage1 = build_decoder_adapter()
    adapter_stage1.load_weights(resolve("common_adapter"))
    adapter_stage1.trainable = False
    latent_model_stage1 = build_latent_bridge_denoiser()
    latent_model_stage1.load_weights(str(adapted or resolve("selected_checkpoint")))
    latent_model_stage1.trainable = False
    with np.load(resolve("latent_normalization")) as norm:
        MU_COMMON_MEAN = tf.constant(norm["common_mean"], tf.float32)
        MU_COMMON_STD = tf.constant(norm["common_std"], tf.float32)
    if np.any(MU_COMMON_STD.numpy() <= 0):
        raise ValueError("Invalid normalization")
    n, steps = int(meta["timesteps"]), int(meta["bridge_sample_steps"])
    if not 2 <= steps <= n:
        raise ValueError("Invalid sampling schedule")
    grid = np.linspace(0.001, 0.999, n)
    BRIDGE_SAMPLE_TIMESTEPS = np.rint(np.linspace(n - 1, 0, steps)).astype(int).tolist()
    BRIDGE_M_T = tf.constant(grid, tf.float32)
    BRIDGE_VAR_T = tf.constant(2 * (grid - grid**2) * float(meta["bridge_max_var"]), tf.float32)


def maps_for(model, x, c, mode, split, start, adapted=False, need_reference=False, return_code=False):
    if model in ("M0", "Oracle"):
        return {}
    mu, logvar, _ = encoder_stage1([x, c], training=False)
    ids = _m3_case_ids(mode, split, start, start + len(x))
    if model == "M1":
        noise = tf.stack([tf.random.stateless_normal([k, n_latent], [20260923, int(i)]) for i in ids])
        latent = K.repeat(mu, k) + K.exp(K.repeat(logvar, k) / 2) * noise
        result = {"future": decoder_stage1([latent, c, x], training=False).numpy()}
        if return_code:
            result["decoder_code"] = tf.reduce_mean(latent, axis=1).numpy()
        return result
    codes = []
    deterministic_codes = []

    def decode(eta, stream):
        z = _bridge_sample_stage1(mu, tf.constant(ids), eta, stream)
        code = adapter_stage1(_denormalize_mu_stage1(z), training=False)
        if eta:
            codes.append(code.numpy())
        elif return_code:
            deterministic_codes.append(code.numpy())
        return decoder_stage1([_repeat_decoder_code(code), c, x], training=False).numpy()

    if model == "M2":
        result = {"future": decode(0.0, 0)}
        if return_code:
            result["decoder_code"] = deterministic_codes[0]
        return result
    base = 0 if adapted else {"training": 30000, "validating": 50000, "testing": 60000}[mode] + int(split) * 100
    mean, sd = moments((decode(M3_PHASE2_ETA, base + i) for i in range(1, M3_SD_SAMPLES + 1)), M3_SD_SAMPLES)
    result = {"mean": mean, "sd": sd, "latent_sd": np.sqrt(np.mean(np.var(codes, axis=0, ddof=1), axis=1))}
    if need_reference or return_code:
        result["reference"] = decode(0.0, 0)
    if return_code:
        result["decoder_code"] = deterministic_codes[0]
    return result


def compose(model, x, maps, scale=None, observed=None):
    if model == "M0":
        return x
    if model == "M3":
        if scale is None or np.shape(scale) != (2,) or not np.isfinite(scale).all() or np.min(scale) <= 0:
            raise ValueError("Two positive training SD scale factors required")
        return np.concatenate([x, maps["mean"], maps["sd"] * np.asarray(scale, np.float32)], axis=-1)
    return np.concatenate([x, observed if model == "Oracle" else maps["future"]], axis=-1)


def crop(arr, z, col):
    x = arr[:, 7:135, 12:108, :112, :][..., [0, 2]].astype(np.float32)
    if (
        x.shape[1:] != (128, 96, 112, 2)
        or not np.isfinite(x).all()
        or not np.isfinite(z[:, col]).all()
        or np.any(z[:, col] <= 0)
    ):
        raise ValueError("Invalid map or ICV")
    x /= (z[:, col] / ICV_standard).astype(np.float32)[:, None, None, None, None]
    return x


def batches(root, model, mode, i, batch=2, adapted=False, need_reference=False):
    split = f"{i:02d}"
    z = np.load(root / f"patient_info_{mode}_{split}.npy")
    if z.ndim != 2 or z.shape[1] != 10 or not len(z):
        raise ValueError("Expected a nonempty N by 10 array")
    if not np.isfinite(z[:, [1, 2, 3, 4, 5, 7, 9]]).all() or np.any(z[:, 2] <= z[:, 1]):
        raise ValueError("Invalid conditions")
    if mode != "testing" and not np.isfinite(z[:, 6]).all():
        raise ValueError("Missing outcome")

    def open_maps(folder, key):
        arr = np.load(root / folder / mode / f"patient_img_{mode}_{key}_{split}.npy", mmap_mode="r")
        if len(arr) != len(z):
            raise ValueError("Length mismatch")
        return arr

    X = open_maps("current_data", "X")
    if model == "Oracle":
        Y = open_maps("future_data", "Y")
    cond, target = build_cond_and_target_from_z(z)
    for j in range(0, len(z), batch):
        sl = slice(j, j + batch)
        x = crop(X[sl], z[sl], 7)
        y = crop(Y[sl], z[sl], 8) if model == "Oracle" else None
        maps = maps_for(model, x, cond[sl], mode, i, j, adapted, need_reference)
        if any(not np.isfinite(v).all() for v in maps.values()):
            raise ValueError("Nonfinite predictions")
        yield j, x, cond[sl], target[sl], maps, y


def main():
    global M3_SD_SAMPLES
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("model", choices=CHANNELS)
    p.add_argument("--generator")
    p.add_argument("--predictor", type=Path)
    p.add_argument("--scale", type=Path)
    p.add_argument("--samples", type=int, help="M3 stochastic draws (default: 8 or training metadata)")
    p.add_argument("--allow-sampling-override", action="store_true")
    p.add_argument("--adapted")
    p.add_argument("--maps", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", type=int, nargs="+", default=[0])
    p.add_argument("--validation", action="store_true")
    p.add_argument("--cutoff", type=float)
    args = p.parse_args()
    if not args.predictor and not args.maps:
        p.error("Supply --predictor or --maps")
    if args.maps and args.model in ("M0", "Oracle"):
        p.error("Choose M1, M2 or M3 for map export")
    if args.adapted and (args.predictor or args.model not in ("M2", "M3")):
        p.error("Adaptation applies to bridge maps")
    if len(args.split) != len(set(args.split)) or min(args.split) < 0:
        p.error("Invalid splits")
    if args.cutoff is not None and (args.validation or not 0 <= args.cutoff <= 1):
        p.error("Use a fixed cutoff for evaluation")
    initialize(args.root, args.model, args.generator, args.adapted)
    scale = None
    trained_samples = None
    if args.predictor:
        classifier = build_progression_predictor(CHANNELS[args.model], 9, args.model)
        classifier.load_weights(str(args.predictor))
        if args.model == "M3":
            if not args.scale:
                p.error("Supply --scale from M3 training")
            scale, trained_samples = scale_info(args.scale)
    M3_SD_SAMPLES = resolve_samples(args.samples, trained_samples, args.allow_sampling_override)
    mode = "validating" if args.validation else "testing"
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "run_info.json").write_text(json.dumps(dict(model=args.model, M3_samples=M3_SD_SAMPLES if args.model=="M3" else None, M3_training_samples=trained_samples), indent=2)+"\n")
    results = []
    for i in args.split:
        for j, x, c, target, maps, observed in batches(args.root, args.model, mode, i, adapted=bool(args.adapted)):
            if args.maps:
                np.savez(args.out / f"maps_{i:02d}_{j:06d}.npz", **maps)
            if args.predictor:
                inputs = compose(args.model, x, maps, scale, observed)
                probs = classifier([inputs, c], training=False).numpy().ravel()
                if not np.isfinite(probs).all():
                    raise ValueError("Nonfinite probability")
                for offset, prob in enumerate(probs):
                    row = dict(split=i, row=j + offset, probability=float(prob))
                    if args.validation:
                        row["target"] = int(target[offset])
                    if args.cutoff is not None:
                        row["prediction"] = int(prob >= args.cutoff)
                    results.append(row)
    if results:
        df = pd.DataFrame(results)
        if args.validation:
            threshold, _ = get_best_f1_cutoff(df.target, df.probability)
            if not np.isfinite(threshold):
                raise ValueError("Both outcome classes are required")
            (args.out / "threshold.txt").write_text(str(threshold))
        df.to_csv(args.out / "predictions.csv", index=False)


if __name__ == "__main__":
    main()
