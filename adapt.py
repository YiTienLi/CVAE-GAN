"""Adapt the denoiser on separate target-domain partitions."""

import os

os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
import argparse, json, hashlib, time
from pathlib import Path
import numpy as np
import pandas as pd

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
import tensorflow as tf
from networks import cdr_to_class, build_decoder_adapter, build_latent_bridge_denoiser, build_generator

from tensorflow.keras.optimizers import Adam
from tensorflow.keras import backend as K


def histogram_weight(x, label, bounds, bins, method):
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all() or x.min() < bounds[0] - 1e-07 or x.max() > bounds[1] + 1e-07:
        raise ValueError("Out-of-range values for %s: %s, %s" % (label, x.min(), x.max()))
    x = np.clip(x, *bounds)
    h, edges = np.histogram(x, range=bounds, bins=bins, density=True)
    dictionary = (np.max(h) + 0.0001) / (h + 0.0001)
    if label in ("yr", "Age"):
        dictionary = dictionary**2
    w = dictionary[0] * np.ones(len(x))
    for i in range(len(dictionary)):
        w[x >= edges[i + 1]] = dictionary[i]
    return w


def compute_weights(q, method="legacy"):
    q = q.copy()
    settings = [
        (q.AGE_Y - q.AGE_X, "yr", [0, 16], 16),
        (q.APOE, "APOE", [0, 2], 3),
        (q.Future_CDR_Class, "CDRe", [0, 5], 6),
        ((q.AGE_X - 50) / 10, "Age", [0, 5], 10),
        (q.Base_CDR_Class, "CDR", [0, 5], 6),
        (q.RACE, "Race", [1, 3], 3),
    ]
    w = np.ones(len(q))
    for x, label, bounds, bins in settings:
        q["sw_" + label] = histogram_weight(x, label, bounds, bins, "legacy")
        w *= q["sw_" + label].to_numpy() ** (1.2 if label == "yr" else 1.0)
    pid = 1.0 / q.Group.map(q.Group.value_counts()).to_numpy()
    q["sw_pid"] = pid / (pid.mean() + 1e-08)
    w *= q.sw_pid.to_numpy()
    q["SampleWeight"] = w / (w.mean() + 1e-08)
    assert np.isfinite(q.SampleWeight).all() and (q.SampleWeight > 0).all()
    return q


def RACE_one_hot_encoding(z):
    code = z[:, 9].astype(int)
    if not np.isin(code, [1, 2, 3]).all() or not np.equal(z[:, 9], code).all():
        raise ValueError("Invalid race code")
    return np.concatenate([z[:, :9], np.eye(3)[code - 1]], axis=1)


rows, columns, heights, channel = (128, 96, 112, 2)
n_latent, k, conditions = (64, 100, 9)
ICV_standard = 1494388.967
model_type = "bridge"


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


def crop_norm_indices(arr_mm, indices, icv_values):
    raw = arr_mm[indices, 7:135, 12:108, :112, :]
    out = np.take(raw, [0, 2], axis=-1).astype(np.float32, copy=False)
    out = np.ascontiguousarray(out)
    out /= np.asarray(icv_values[indices], np.float32)[:, None, None, None, None]
    return out


def normalize_mu_common(mu):
    return (tf.cast(mu, tf.float32) - MU_COMMON_MEAN) / (MU_COMMON_STD + 1e-06)


def normalize_mu_x(mu_x):
    return normalize_mu_common(mu_x)


def normalize_mu_y(mu_y):
    return normalize_mu_common(mu_y)


def denormalize_mu_y(z_norm):
    return tf.cast(z_norm, tf.float32) * MU_COMMON_STD + MU_COMMON_MEAN


def repeat_decoder_code(z64):
    return tf.repeat(tf.expand_dims(tf.cast(z64, tf.float32), 1), k, axis=1)


def bridge_q_sample(target_x0, source_y, t, noise):
    mt = tf.reshape(tf.gather(m_t_schedule, t), [-1, 1])
    vart = tf.reshape(tf.gather(variance_t_schedule, t), [-1, 1])
    sigma = tf.sqrt(tf.maximum(vart, 0.0))
    z_t = (1.0 - mt) * target_x0 + mt * source_y + sigma * noise
    objective = mt * (source_y - target_x0) + sigma * noise
    return (z_t, objective)


def bridge_predict_x0(z_t, objective_hat):
    return z_t - objective_hat


def denoiser_forward(z, t, source_mu_norm, training=False):
    t_input = tf.cast(tf.expand_dims(t, 1), tf.float32)
    return denoiser([z, t_input, source_mu_norm], training=training)


def rmse_per_case(y_true, y_pred):
    return tf.sqrt(tf.reduce_mean(tf.square(y_pred - y_true), axis=[1, 2, 3, 4]) + 1e-10)


def delta_rmse_per_case(xb, y_true, y_pred):
    real_delta_abs = tf.abs(y_true - xb)
    return tf.sqrt(tf.reduce_mean((1.0 + 5.0 * real_delta_abs) * tf.square(y_pred - y_true), axis=[1, 2, 3, 4]) + 1e-10)


def weighted_mean_tf(values, weights):
    weights = tf.cast(weights, tf.float32)
    values = tf.cast(values, tf.float32)
    return tf.reduce_sum(values * weights) / (tf.reduce_sum(weights) + 1e-08)


def weighted_objective_tf(values, weights):
    return weighted_mean_tf(values, weights)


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


M3_PHASE2_SEED = 20261012


@tf.function
def sample_bridge(mu, ids, eta, stream):
    src = normalize_mu_x(mu)
    z = tf.identity(src)
    for j, ti in enumerate(BRIDGE_SAMPLE_TIMESTEPS):
        t = tf.fill([tf.shape(z)[0]], tf.cast(ti, tf.int32))
        x0 = z - denoiser_forward(z, t, src, training=False)
        if j == len(BRIDGE_SAMPLE_TIMESTEPS) - 1:
            z = x0
            break
        ni = BRIDGE_SAMPLE_TIMESTEPS[j + 1]
        mt, mn = (tf.gather(m_t_schedule, ti), tf.gather(m_t_schedule, ni))
        vt, vn = (tf.gather(variance_t_schedule, ti), tf.gather(variance_t_schedule, ni))
        s2 = (vt - vn * tf.square(1.0 - mt) / tf.maximum(tf.square(1.0 - mn), 1e-12)) * vn / tf.maximum(vt, 1e-12)
        s2 = tf.clip_by_value(s2, 0.0, tf.maximum(vn, 0.0))
        coeff = tf.sqrt(tf.maximum(vn - s2, 0.0) / tf.maximum(vt, 1e-12))
        mean = (1.0 - mn) * x0 + mn * src + coeff * (z - (1.0 - mt) * x0 - mt * src)
        seed0 = tf.cast(M3_PHASE2_SEED, tf.int32) + tf.cast(stream, tf.int32) * 1000 + j
        noise = tf.map_fn(
            lambda cid: tf.random.stateless_normal((n_latent,), seed=tf.stack([seed0, cid]), dtype=tf.float32),
            ids,
            dtype=tf.float32,
        )
        z = mean + tf.sqrt(s2) * eta * noise
        tf.debugging.assert_all_finite(z, "Nonfinite reverse bridge state")
    return z


@tf.function
def predict_future(mu, cb, xb, ids, eta, stream):
    muhat = denormalize_mu_y(sample_bridge(mu, ids, eta, stream))
    return decoder([repeat_decoder_code(adapter(muhat, training=False)), cb, xb], training=False)


@tf.function
def oracle_future(my, cb, xb):
    return decoder([repeat_decoder_code(adapter(my, training=False)), cb, xb], training=False)


def sha256(path):
    h = hashlib.sha256()
    with open(str(path), "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path, obj):
    with open(str(path), "w") as f:
        json.dump(obj, f, indent=2)


def load_meta(root):
    src = root / "Output_model_Diff_ShallowUncond_BridgeCalibratedFinal" / "meta" / "run_result.json"
    meta = json.loads(src.read_text())
    if (
        meta.get("model_type", "bridge") != "bridge"
        or meta.get("bridge_objective", "grad_xt_minus_x0") != "grad_xt_minus_x0"
    ):
        raise ValueError("Expected a Brownian bridge")
    for key in ["M1_base_generator", "common_adapter", "latent_normalization", "selected_checkpoint"]:
        if not Path(meta[key]).is_file():
            raise FileNotFoundError("%s: %s" % (key, meta[key]))
    for key in ["timesteps", "bridge_max_var", "bridge_sample_steps"]:
        assert key in meta, key
    if float(meta.get("bridge_eta", 0)) != 0:
        raise ValueError("Source deterministic configuration requires eta=0")
    return (meta, src)


class SourceArrays:
    def __init__(self, root):
        self.root = root
        self.arr = {}

    def partition(self, mode):
        frames = []
        for path in sorted(self.root.glob(f"patient_info_{mode}_??.npy")):
            split = path.stem[-2:]
            z = np.load(path, mmap_mode="r")
            x = np.load(self.root / "current_data" / mode / f"patient_img_{mode}_X_{split}.npy", mmap_mode="r")
            y = np.load(self.root / "future_data" / mode / f"patient_img_{mode}_Y_{split}.npy", mmap_mode="r")
            if len(z) != len(x) or x.shape != y.shape or x.shape[1:] != (145, 121, 121, 3):
                raise ValueError("Inconsistent target arrays")
            self.arr[mode, int(split)] = (x, y, z)
            q = pd.DataFrame(z, columns="Group AGE_X AGE_Y GENDER APOE CDR_X CDR_Y ICV_X ICV_Y RACE".split())
            q["Subset"] = mode
            q["Split_Index"] = int(split)
            q["Row_Index"] = np.arange(len(q))
            q["Case_Key"] = [f"{mode}_{split}_{i}" for i in range(len(q))]
            q["FollowUp_Yr"] = q.AGE_Y - q.AGE_X
            q["Base_CDR_Class"] = cdr_to_class(q.CDR_X.to_numpy())
            q["Future_CDR_Class"] = cdr_to_class(q.CDR_Y.to_numpy())
            q["Progression"] = (q.Future_CDR_Class > q.Base_CDR_Class).astype(int)
            frames.append(q)
        if not frames:
            raise ValueError(f"Missing target partition {mode}")
        return pd.concat(frames, ignore_index=True)

    def get(self, q):
        n = len(q)
        xb = np.empty((n, rows, columns, heights, channel), np.float32)
        yb = np.empty_like(xb)
        zz = np.empty((n, 10), np.float64)
        split_values = q.Split_Index.to_numpy()
        row_values = q.Row_Index.to_numpy(dtype=int)
        for s in np.unique(split_values):
            idx = np.flatnonzero(split_values == s)
            ii = row_values[idx]
            x, y, z = self.arr[q.Subset.iloc[0], s]
            zz[idx] = z[ii, :10]
            xb[idx] = crop_norm_indices(x, ii, z[:, 7] / ICV_standard)
            yb[idx] = crop_norm_indices(y, ii, z[:, 8] / ICV_standard)
        cond = build_cond_from_z(zz)[0]
        if not np.isfinite(xb).all() or not np.isfinite(yb).all():
            raise ValueError("Nonfinite images")
        return (xb, yb, cond)


def cache_latents(q, arrays, batch):
    mx = np.empty((len(q), n_latent), np.float32)
    my = np.empty_like(mx)
    for start in range(0, len(q), batch):
        stop = min(start + batch, len(q))
        xb, yb, cb = arrays.get(q.iloc[start:stop])
        mx[start:stop] = encoder([xb, cb], training=False)[0].numpy()
        my[start:stop] = encoder([yb, cb], training=False)[0].numpy()
        if start == 0 or stop == len(q) or stop % 50 == 0:
            print("Encoding %s: %d/%d" % (q.Subset.iloc[0], stop, len(q)), flush=True)
    return (mx, my)


def masks(root):
    a = np.squeeze(np.load(str(root / "TPM1_3.npy")))[7:135, 12:108, :112, :]
    m = [a[..., i] >= 0.5 for i in (0, 2)]
    if any((v.shape != (rows, columns, heights) or not v.any() for v in m)):
        raise ValueError("Invalid tissue masks")
    return m


def corr(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    den = np.sqrt(np.dot(a, a) * np.dot(b, b))
    return float(np.dot(a, b) / den) if den > 1e-15 else np.nan


def per_case(x, y, p, m, sd=None):
    err = p - y
    out = {
        "RMSE": float(np.sqrt(np.mean(err**2) + 1e-10)),
        "Delta_RMSE": float(np.sqrt(np.mean((1.0 + 5.0 * np.abs(y - x)) * err**2) + 1e-10)),
    }
    for i, name in enumerate(("GM", "CSF")):
        a, b, c = (x[..., i][m[i]], y[..., i][m[i]], p[..., i][m[i]])
        diff = c - b
        true = b - a
        pred = c - a
        out.update(
            {
                name + "_RMSE": float(np.sqrt(np.mean(diff**2) + 1e-10)),
                name + "_MAE": float(np.mean(np.abs(diff))),
                name + "_PCC": corr(b, c),
                name + "_Change_PCC": corr(true, pred),
                name + "_Observed_Mean_Change": float(true.mean()),
                name + "_Predicted_Mean_Change": float(pred.mean()),
                name + "_Observed_Change_RMS": float(np.sqrt(np.mean(true**2))),
                name + "_Predicted_Change_RMS": float(np.sqrt(np.mean(pred**2))),
            }
        )
        if sd is not None:
            s = sd[..., i][m[i]]
            out[name + "_Mean_SD"] = float(s.mean())
            out[name + "_SD_Error_PCC"] = corr(s, np.abs(diff))
    for i, name in enumerate(("GM", "CSF")):
        target = y[..., i][m[i]]
        mse = float(np.mean((p[..., i][m[i]] - target) ** 2))
        dr = max(float(target.max() - target.min()), 1e-08)
        out[name + "_PSNR"] = float(10.0 * np.log10(dr**2 / (mse + 1e-12)))
    ng, nc = (int(m[0].sum()), int(m[1].sum()))
    total = ng + nc
    gm_mse = float(np.mean(err[..., 0][m[0]] ** 2))
    csf_mse = float(np.mean(err[..., 1][m[1]] ** 2))
    out["Tissue_RMSE"] = float(np.sqrt((ng * gm_mse + nc * csf_mse) / total + 1e-12))
    out["Tissue_MAE"] = (ng * out["GM_MAE"] + nc * out["CSF_MAE"]) / total
    out["Mean_Tissue_PCC"] = float(np.nanmean([out["GM_PCC"], out["CSF_PCC"]]))
    out["Mean_Tissue_PSNR"] = (out["GM_PSNR"] + out["CSF_PSNR"]) / 2.0
    return out


def evaluate(q, mx, my, arrays, batch, mask, label, do_sd=False, oracle=False):
    rec = []
    for start in range(0, len(q), batch):
        stop = min(start + batch, len(q))
        sub = q.iloc[start:stop]
        xb, yb, cb = arrays.get(sub)
        ids = (
            20000000 + sub.Split_Index.to_numpy(dtype=np.int32) * 100000 + sub.Row_Index.to_numpy(dtype=np.int32)
        ).astype(np.int32)
        p = (
            oracle_future(my[start:stop], cb, xb).numpy()
            if oracle
            else predict_future(
                mx[start:stop], cb, xb, ids, tf.constant(0.0, tf.float32), tf.constant(0, tf.int32)
            ).numpy()
        )
        sd = None
        if do_sd:
            mean = None
            ss = None
            for s in range(1, 9):
                draw = predict_future(
                    mx[start:stop], cb, xb, ids, tf.constant(1.0, tf.float32), tf.constant(s, tf.int32)
                ).numpy()
                if mean is None:
                    mean = draw.copy()
                    ss = np.zeros_like(draw)
                else:
                    delta = draw - mean
                    mean += delta / s
                    ss += delta * (draw - mean)
            p = mean
            sd = np.sqrt(np.maximum(ss / 7.0, 0.0))
        for i, (_, r) in enumerate(sub.iterrows()):
            row = r[
                [
                    "Case_Key",
                    "Split_Index",
                    "Row_Index",
                    "Subset",
                    "FollowUp_Yr",
                    "Base_CDR_Class",
                    "Future_CDR_Class",
                    "Progression",
                ]
            ].to_dict()
            row["Model"] = label
            row.update(per_case(xb[i], yb[i], p[i], mask, None if sd is None else sd[i]))
            rec.append(row)
        if stop == len(q) or stop % 100 == 0:
            print("Evaluation %s: %d/%d" % (label, stop, len(q)), flush=True)
    return pd.DataFrame(rec)


def score(df):
    return float(df.RMSE.mean() + df.Delta_RMSE.mean())


def main():
    global encoder, decoder, generator, adapter, denoiser, MU_COMMON_MEAN, MU_COMMON_STD, TIMESTEPS, m_t_schedule, variance_t_schedule, BRIDGE_SAMPLE_TIMESTEPS, PIXEL_ANCHOR_LAMBDA, train_rng, diff_optimizer, diff_ema
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--run", default="bridge")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--eval-batch", type=int, default=2)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight-mode", choices=["legacy"], default="legacy")
    p.add_argument("--stage", choices=["train", "test", "all"], default="train")
    p.add_argument("--with-sd", action="store_true")
    p.add_argument("--preflight", action="store_true")
    args = p.parse_args()
    if (
        args.epochs < 1
        or args.patience < 1
        or args.batch < 1
        or (args.eval_batch < 1)
        or (args.lr is not None and args.lr <= 0)
    ):
        raise ValueError("Invalid training parameters")
    root = Path(args.root).resolve()
    out = (root / "Output_model_Adaptation" / args.run).resolve()
    if out.parent != (root / "Output_model_Adaptation").resolve():
        raise ValueError("Run must be a simple subfolder")
    arrays = SourceArrays(Path(args.data))
    tr = arrays.partition("training")
    va = arrays.partition("validating")
    if set(tr.Group) & set(va.Group):
        raise ValueError("Overlapping adaptation partitions")
    meta, meta_path = load_meta(root)
    signatures = {
        k: sha256(meta[k])
        for k in ["selected_checkpoint", "M1_base_generator", "common_adapter", "latent_normalization"]
    }
    signatures["training_and_validation"] = hashlib.sha256(pd.concat([tr, va]).to_csv(index=False).encode()).hexdigest()
    signatures["source_meta"] = sha256(meta_path)
    print("Data and checkpoint preflight passed.")
    if args.preflight:
        return
    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass
    K.clear_session()
    np.random.seed(20261130)
    tf.random.set_seed(20261130)
    train_rng = tf.random.Generator.from_seed(20261130)
    encoder, decoder, generator = build_generator(rows, columns, heights, channel, n_latent, conditions)
    generator.load_weights(meta["M1_base_generator"])
    encoder.trainable = False
    decoder.trainable = False
    generator.trainable = False
    adapter = build_decoder_adapter(n_latent)
    adapter.load_weights(meta["common_adapter"])
    adapter.trainable = False
    denoiser = build_latent_bridge_denoiser(n_latent)
    denoiser.load_weights(meta["selected_checkpoint"])
    norm = np.load(meta["latent_normalization"])
    mean = norm["common_mean"].astype(np.float32)
    std = norm["common_std"].astype(np.float32)
    assert mean.shape == std.shape == (64,) and np.isfinite(mean).all() and np.isfinite(std).all() and np.all(std > 0)
    MU_COMMON_MEAN = tf.constant(mean)
    MU_COMMON_STD = tf.constant(std)
    TIMESTEPS = int(meta["timesteps"])
    max_var = float(meta["bridge_max_var"])
    steps = int(meta["bridge_sample_steps"])
    assert 2 <= steps <= TIMESTEPS and max_var > 0
    mt = np.linspace(0.001, 0.999, TIMESTEPS)
    m_t_schedule = tf.constant(mt.astype(np.float32))
    variance_t_schedule = tf.constant((2.0 * (mt - mt**2) * max_var).astype(np.float32))
    BRIDGE_SAMPLE_TIMESTEPS = np.rint(np.linspace(TIMESTEPS - 1, 0, steps)).astype(int).tolist()
    PIXEL_ANCHOR_LAMBDA = float(meta.get("pixel_anchor_lambda", 1.0))
    mask = masks(root)
    if args.stage in ("train", "all"):
        if out.exists():
            raise FileExistsError("Run already exists; use a new --run or --stage test: " + str(out))
        out.mkdir(parents=True)
        (out / "meta").mkdir()
        (out / "checkpoints").mkdir()
        (out / "validation").mkdir()
        (out / "cache").mkdir()
        lr = args.lr if args.lr is not None else float(meta.get("model_initial_lr", 0.0001)) * 0.1
        config = dict(
            signatures=signatures,
            source_meta=str(meta_path),
            weight_mode=args.weight_mode,
            lr=lr,
            epochs=args.epochs,
            patience=args.patience,
            batch=args.batch,
            eval_batch=args.eval_batch,
            seed=20261130,
            trainable_parameters=int(sum((np.prod(v.shape) for v in denoiser.trainable_variables))),
            selection="validation mean RMSE + change-weighted RMSE; epoch 0 eligible",
            train_subjects=int(tr.Group.nunique()),
            validation_subjects=int(va.Group.nunique()),
        )
        write_json(out / "meta" / "config.json", config)
        tr = compute_weights(tr, args.weight_mode)
        va = compute_weights(va, args.weight_mode)
        for name, data in [("FineTune", tr), ("Validation", va)]:
            data.to_csv(out / ("Weights_%s.csv" % name), index=False)
            w = data.SampleWeight.to_numpy()
            print(
                "%s weight ESS %.2f/%d; min %.4g max %.4g" % (name, w.sum() ** 2 / (w @ w), len(w), w.min(), w.max()),
                flush=True,
            )
        tx, ty = cache_latents(tr, arrays, args.eval_batch)
        vx, vy = cache_latents(va, arrays, args.eval_batch)
        np.savez_compressed(
            str(out / "cache" / "FineTune.npz"), mu_x=tx, mu_y=ty, case_key=tr.Case_Key.to_numpy(dtype=str)
        )
        np.savez_compressed(
            str(out / "cache" / "Validation.npz"), mu_x=vx, mu_y=vy, case_key=va.Case_Key.to_numpy(dtype=str)
        )
        oracle = evaluate(va, vx, vy, arrays, args.eval_batch, mask, "Adapter_Oracle", oracle=True)
        oracle.to_csv(out / "validation" / "Adapter_Oracle.csv", index=False)
        diff_optimizer = Adam(learning_rate=lr, clipnorm=1.0)
        diff_ema = DenoiserEMA(denoiser.trainable_variables, float(meta.get("ema_decay", 0.995)))
        baseline = evaluate(va, vx, vy, arrays, args.eval_batch, mask, "ZeroShot")
        baseline.to_csv(out / "validation" / "Epoch000.csv", index=False)
        best_score = score(baseline)
        best_epoch = 0
        best_path = out / "checkpoints" / "Selected_Bridge.h5"
        denoiser.save_weights(str(best_path))
        log = [
            dict(
                Epoch=0,
                Validation_Score=best_score,
                Val_RMSE=baseline.RMSE.mean(),
                Val_Delta_RMSE=baseline.Delta_RMSE.mean(),
            )
        ]
        stale = 0
        pd.DataFrame(log).to_csv(out / "Training_Log.csv", index=False)
        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            inds = np.random.RandomState(20261130 + epoch).permutation(len(tr))
            vals = []
            for start in range(0, len(inds), args.batch):
                ii = inds[start : start + args.batch]
                xb, yb, cb = arrays.get(tr.iloc[ii])
                v = train_denoiser_step(tx[ii], ty[ii], cb, xb, yb, tr.SampleWeight.to_numpy(dtype=np.float32)[ii])
                vals.append([float(x.numpy()) for x in v])
            raw = swap_denoiser_to_ema()
            try:
                v = evaluate(va, vx, vy, arrays, args.eval_batch, mask, "Epoch%03d" % epoch)
                v.to_csv(out / "validation" / ("Epoch%03d.csv" % epoch), index=False)
                sc = score(v)
                denoiser.save_weights(str(out / "checkpoints" / ("Epoch%03d.h5" % epoch)))
                if sc < best_score:
                    best_score = sc
                    best_epoch = epoch
                    stale = 0
                    denoiser.save_weights(str(best_path))
                else:
                    stale += 1
            finally:
                restore_denoiser_trainable(raw)
            m = np.mean(vals, axis=0)
            log.append(
                dict(
                    Epoch=epoch,
                    Bridge_L1=m[0],
                    Pixel_Loss=m[1],
                    Train_RMSE=m[2],
                    Train_Delta_RMSE=m[3],
                    Gradient_Norm=m[4],
                    Val_RMSE=v.RMSE.mean(),
                    Val_Delta_RMSE=v.Delta_RMSE.mean(),
                    Validation_Score=sc,
                    Seconds=time.time() - t0,
                )
            )
            pd.DataFrame(log).to_csv(out / "Training_Log.csv", index=False)
            print("Epoch %d: validation %.7f; best epoch %d" % (epoch, sc, best_epoch), flush=True)
            if stale >= args.patience:
                break
        result = dict(meta)
        result.update(
            selected_checkpoint=str(best_path),
            source_selected_checkpoint=meta["selected_checkpoint"],
            adaptation="Bridge only",
            best_epoch=best_epoch,
            validation_score=best_score,
            source_validation_score=log[0]["Validation_Score"],
            source_signatures=signatures,
            selected_sha256=sha256(best_path),
            test_used_for_selection=False,
            weight_mode=args.weight_mode,
        )
        write_json(out / "meta" / "run_result.json", result)
        print("Selected:", best_path, "epoch", best_epoch, flush=True)
    if args.stage in ("test", "all"):
        result = json.loads((out / "meta" / "run_result.json").read_text())
        assert result["source_signatures"] == signatures
        assert sha256(result["selected_checkpoint"]) == result["selected_sha256"]
        te = arrays.partition("testing")
        if set(te.Group) & (set(tr.Group) | set(va.Group)):
            raise ValueError("Overlapping held-out groups")
        dest = out / ("Test_With_SD" if args.with_sd else "Test_Deterministic")
        dest.mkdir(exist_ok=False)
        ex, ey = cache_latents(te, arrays, args.eval_batch)
        denoiser.load_weights(meta["selected_checkpoint"])
        a = evaluate(te, ex, ey, arrays, args.eval_batch, mask, "ZeroShot", args.with_sd)
        a.to_csv(dest / "ZeroShot.csv", index=False)
        denoiser.load_weights(result["selected_checkpoint"])
        b = evaluate(te, ex, ey, arrays, args.eval_batch, mask, "Adapted", args.with_sd)
        b.to_csv(dest / "Adapted.csv", index=False)
        print("Test results:", dest, flush=True)


if __name__ == "__main__":
    main()
