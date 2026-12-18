# Author: Yi-Tien Li
# Revised: 2026-12-18
# https://hub.tmu.edu.tw/en/persons/yi-tien-li/
# Copyright (c) 2026. All rights reserved. See RIGHTS.md for applicable rights and terms.

"""Independent Phase 2 training with a common optimizer and validation protocol."""

import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss
import infer as imaging
from infer import tf, cdr_to_class
from networks import build_progression_predictor
from util import sample_weight_compute
from sampling import DEFAULT_SAMPLES, check_samples, route

global_epoch = 1
PAIRWISE_RANK_TARGET_RATIO = 0.05
PAIRWISE_RANK_WEIGHT_MIN = 0.005
PAIRWISE_RANK_WEIGHT_MAX = 0.10


def compute_progression_weights(z_array):
    base_class = cdr_to_class(z_array[:, 5])
    fut_class = cdr_to_class(z_array[:, 6])
    targets = (fut_class > base_class).astype(np.float32)
    uniques, counts = np.unique(targets, return_counts=True)
    weight_dict = {val: 1.0 / count for val, count in zip(uniques, counts)}
    sw_prog = np.array([weight_dict[val] for val in targets])
    return sw_prog / (np.mean(sw_prog) + 1e-08)


def build_safe_weights(z_all, mode_name, pids):
    pids = np.asarray(pids)
    if len(pids) != len(z_all):
        raise ValueError(f"{mode_name}: PID count {len(pids)} != data count {len(z_all)}")
    uniques, counts = np.unique(pids, return_counts=True)
    pid_weight_dict = {p: 1.0 / c for p, c in zip(uniques, counts)}
    sw_pid = np.array([pid_weight_dict[pid] for pid in pids])
    sw_pid = sw_pid / (np.mean(sw_pid) + 1e-08)
    yr = z_all[:, 2] - z_all[:, 1]
    sw0 = sample_weight_compute(yr, "yr", global_epoch, "Dual", mode_name, [0, 16], 16) ** 0.5
    sw1 = sample_weight_compute(z_all[:, 4], "APOE", global_epoch, "Dual", mode_name, [0, 2], 3) ** 0.5
    sw3 = sample_weight_compute((z_all[:, 1] - 50) / 10, "Age", global_epoch, "Dual", mode_name, [0, 5], 10) ** 0.5
    sw4 = sample_weight_compute(cdr_to_class(z_all[:, 5]), "CDR", global_epoch, "Dual", mode_name, [0, 5], 6) ** 0.5
    sw5 = sample_weight_compute(z_all[:, 9], "Race", global_epoch, "Dual", mode_name, [1, 3], 3) ** 0.5
    sw_prog = compute_progression_weights(z_all)
    sw_final = sw0 * sw1 * sw3 * sw4 * sw5 * sw_pid * sw_prog
    sw_final = sw_final / (np.mean(sw_final) + 1e-08)
    return np.clip(sw_final, 0.2, 5.0)


def weighted_bce_tf(y_true, y_pred, sample_weight):
    y_true = tf.reshape(tf.cast(y_true, tf.float32), (-1, 1))
    sample_weight = tf.reshape(tf.cast(sample_weight, tf.float32), (-1, 1))
    bce = tf.keras.backend.binary_crossentropy(y_true, y_pred)
    return tf.reduce_sum(bce * sample_weight) / (tf.reduce_sum(sample_weight) + 1e-08)


def pairwise_ranking_loss_tf(y_true, y_pred, sample_weight):
    y_true = tf.reshape(tf.cast(y_true, tf.float32), (-1,))
    y_pred = tf.reshape(tf.clip_by_value(tf.cast(y_pred, tf.float32), 1e-06, 1.0 - 1e-06), (-1,))
    sample_weight = tf.reshape(tf.cast(sample_weight, tf.float32), (-1,))
    logits = tf.math.log(y_pred) - tf.math.log1p(-y_pred)
    pos_mask, neg_mask = (y_true > 0.5, y_true <= 0.5)

    def _loss():
        pos, neg = (tf.boolean_mask(logits, pos_mask), tf.boolean_mask(logits, neg_mask))
        pos_w, neg_w = (tf.boolean_mask(sample_weight, pos_mask), tf.boolean_mask(sample_weight, neg_mask))
        pair_loss = tf.nn.softplus(-(tf.expand_dims(pos, 1) - tf.expand_dims(neg, 0)))
        pair_w = tf.sqrt(tf.maximum(tf.expand_dims(pos_w, 1) * tf.expand_dims(neg_w, 0), 1e-08))
        return tf.reduce_sum(pair_loss * pair_w) / (tf.reduce_sum(pair_w) + 1e-08)

    return tf.cond(
        tf.logical_and(tf.reduce_any(pos_mask), tf.reduce_any(neg_mask)),
        _loss,
        lambda: tf.constant(0.0, dtype=tf.float32),
    )


def read_partition(root, partition):
    paths = sorted(root.glob(f"patient_info_{partition}_??.npy"))
    if not paths:
        raise ValueError("Missing " + partition + " partition")
    blocks = {int(p.stem[-2:]): np.load(p) for p in paths}
    values = np.concatenate(list(blocks.values()))
    if values.ndim != 2 or values.shape[1] != 10 or not np.isfinite(values).all():
        raise ValueError("Invalid metadata")
    labels = imaging.build_cond_and_target_from_z(values)[1]
    if len(np.unique(labels)) != 2:
        raise ValueError("Both outcomes required in " + partition)
    return blocks, values


def estimate_scale(root, blocks):
    numerator = np.zeros(2, dtype=np.float64)
    denominator = np.zeros_like(numerator)
    for split in blocks:
        for _, x, _, _, maps, _ in imaging.batches(root, "M3", "training", split, need_reference=True):
            mask = np.any(x != 0, axis=-1)
            change = (maps["reference"] - x)[mask]
            sd = maps["sd"][mask]
            numerator += np.square(change, dtype=np.float64).sum(axis=0)
            denominator += np.square(sd, dtype=np.float64).sum(axis=0)
    if np.any(denominator <= 0) or np.any(numerator <= 0):
        raise ValueError("Degenerate SD scale")
    scale = np.sqrt(numerator / denominator).astype(np.float32)
    if not np.isfinite(scale).all():
        raise ValueError("Nonfinite scale")
    return scale


def iterate(root, model, partition, blocks, scale, batch, weights=None, rng=None):
    order = list(blocks)
    if rng is not None:
        rng.shuffle(order)
    for split in order:
        for j, x, c, y, maps, observed in imaging.batches(root, model, partition, split, batch):
            image = imaging.compose(model, x, maps, scale, observed)
            w = weights[split][j : j + len(x)] if weights is not None else np.ones(len(x), np.float32)
            yield image, c, y, w


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("model", choices=imaging.CHANNELS)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--generator")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    a = p.parse_args()
    imaging.M3_SD_SAMPLES = check_samples(a.samples)
    if min(a.epochs, a.patience, a.batch, a.lr) <= 0 or a.batch < 2:
        p.error("Use positive parameters and batch >= 2")
    train, z = read_partition(a.root, "training")
    val, v = read_partition(a.root, "validating")
    if np.intersect1d(z[:, 0], v[:, 0]).size:
        raise ValueError("Training and validation groups overlap")
    w = build_safe_weights(z, "training", z[:, 0]).astype(np.float32)
    weights = dict(zip(train, np.split(w, np.cumsum([len(b) for b in train.values()])[:-1])))
    rng = np.random.default_rng(a.seed)
    tf.random.set_seed(a.seed)
    import random

    random.seed(a.seed)
    a.out.mkdir(parents=True, exist_ok=False)
    model = build_progression_predictor(imaging.CHANNELS[a.model], 9, a.model)
    optimizer = tf.keras.optimizers.Adam(learning_rate=a.lr, clipnorm=1.0)
    imaging.initialize(a.root, a.model, a.generator)
    scale = None
    if a.model == "M3":
        scale = estimate_scale(a.root, train)
        np.savez(a.out / "scale.npz", scale=scale, route=route(a.samples), samples=a.samples)

    @tf.function(experimental_relax_shapes=True)
    def train_step(images, c, y, sw):
        with tf.GradientTape() as tape:
            prob = model([images, c], training=True)
            bce = weighted_bce_tf(y, prob, sw)
            rank = pairwise_ranking_loss_tf(y, prob, sw)
            ratio = tf.clip_by_value(
                PAIRWISE_RANK_TARGET_RATIO * tf.stop_gradient(bce / (rank + 1e-8)),
                PAIRWISE_RANK_WEIGHT_MIN,
                PAIRWISE_RANK_WEIGHT_MAX,
            )
            loss = bce + ratio * rank + tf.add_n(model.losses)
            tf.debugging.assert_all_finite(loss, "Invalid training loss")
        grad = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grad, model.trainable_variables))

    best = None
    history = []
    stale = 0
    for epoch in range(a.epochs):
        optimizer.learning_rate.assign(a.lr * 0.85**epoch)
        for images, c, y, sw in iterate(a.root, a.model, "training", train, scale, a.batch, weights, rng):
            train_step(images, c, y, sw)
        labels, probs = [], []
        for images, c, y, _ in iterate(a.root, a.model, "validating", val, scale, a.batch):
            labels.extend(y)
            probs.extend(model([images, c], training=False).numpy().ravel())
        score = (
            float(average_precision_score(labels, probs)),
            float(roc_auc_score(labels, probs)),
            -float(log_loss(labels, probs)),
        )
        threshold, _ = imaging.get_best_f1_cutoff(labels, probs)
        record = dict(epoch=epoch + 1, auprc=score[0], auroc=score[1], log_loss=-score[2], threshold=threshold)
        history.append(record)
        print(record, flush=True)
        if best is None or score > best:
            stale = 0
            best = score
            model.save_weights(str(a.out / "predictor.h5"))
            (a.out / "threshold.txt").write_text(str(threshold))
            (a.out / "selected.json").write_text(
                json.dumps(dict(model=a.model, protocol=route(a.samples) if a.model=="M3" else a.model, samples=a.samples if a.model=="M3" else None, **record), indent=2)
            )
        else:
            stale += 1
        (a.out / "validation.json").write_text(json.dumps(history, indent=2))
        if stale >= a.patience:
            break


if __name__ == "__main__":
    main()
