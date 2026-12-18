# Author: Yi-Tien Li
# Revised: 2026-12-18
# https://hub.tmu.edu.tw/en/persons/yi-tien-li/
# Copyright (c) 2026. All rights reserved. See RIGHTS.md for applicable rights and terms.

"""Train the conditional generative model with optional brain-age consistency."""

import os
import argparse

import gc
import glob
import numpy as np

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
import tensorflow as tf
from networks import cdr_to_class, build_generator
from tensorflow.keras.callbacks import ReduceLROnPlateau, Callback
from tensorflow.keras import regularizers
from tensorflow.keras.models import Model
try:
    from tensorflow.keras.optimizers.legacy import Adam
except ImportError:
    from tensorflow.keras.optimizers import Adam
from tensorflow.keras import backend as K
from util import sample_weight_compute, RACE_one_hot_encoding

K.clear_session()
run_mode = "CVAE"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--brain-age-weights", help="Authorized pretrained brain-age NPY weights; enables biological loss")
parser.add_argument("--epochs", type=int, default=5)
args = parser.parse_args()
if args.epochs < 1: parser.error("Epochs must be positive")
USE_BIOLOGICAL_LOSS = args.brain_age_weights is not None
USE_DISCRIMINATOR = True
DISC_START_SPLIT = 0
BIO_START_SPLIT = 0
LR_DECAY_PER_SPLIT = 0.85


print(f"[INFO] Model mode: {run_mode}")
filepath = os.path.join(os.environ["CVAE_ROOT"], "")
dst = os.path.join(os.environ["CVAE_ROOT"], "")
log_file = filepath
BRAIN_AGE_WEIGHTS_PATH = os.path.abspath(args.brain_age_weights) if USE_BIOLOGICAL_LOSS else None
if USE_BIOLOGICAL_LOSS and not os.path.isfile(BRAIN_AGE_WEIGHTS_PATH):
    raise FileNotFoundError(BRAIN_AGE_WEIGHTS_PATH)
global_epoch = "1"
training_data_count = int(os.environ.get("N_SPLITS", "20"))
ICV_standard = 1494388.967
n_latent = 64
k = 100
epochs = args.epochs
initial_learning_rate = 0.0001
log2pi = tf.math.log(2 * np.pi)
model_name = "GlobalEpoch_" + str(global_epoch).zfill(3) + "_"
img_folder = "Output_model_CVAE"
npy_folder = img_folder
for folder in [img_folder]:
    for sub in ["unet", "dis"]:
        path = os.path.join(dst, folder, "model", sub)
        if not os.path.exists(path):
            os.makedirs(path)


try:
    print("[INFO] Loading templates for Global & Regional RMSE...")
    template = np.load(filepath + "TPM1_3.npy")
    template = np.squeeze(template)
    template = template[7:135, 12:108, :112, [0, 2]]
    template = np.expand_dims(template, axis=0)
    template = tf.cast(template, tf.float32)
    mask = tf.cast(template >= 0.5, tf.float32)
    label = np.load(filepath + "Brain_Labels.npy", mmap_mode="r")
    if label.shape != (145, 121, 121, 116):
        raise ValueError("Brain_Labels.npy must contain 116 binary regional masks; run prepare_templates.py")
    label = label[7:135, 12:108, :112, :]
    flat_masks = label.reshape(-1, 116)
    # Store the binary one-hot masks sparsely for memory-efficient regional means.
    voxel_ids, region_ids = np.nonzero(flat_masks)
    indices = np.column_stack([region_ids, voxel_ids]).astype(np.int64)
    region_mask = tf.sparse.reorder(tf.SparseTensor(indices=indices, values=np.ones(len(indices), dtype=np.float32), dense_shape=[116, flat_masks.shape[0]]))
    region_counts = tf.sparse.reduce_sum(region_mask, axis=1)
    label = region_mask
    del flat_masks, voxel_ids, region_ids, indices
    USE_SPATIAL_LOSS = True
except Exception:
    raise


def ba_swish(x):
    return tf.keras.backend.sigmoid(0.5 * x) * x


def build_brain_age_model():

    def channel_attention(input_xs, reduction_ratio=0.125):
        channel = int(input_xs.shape[-1])
        maxpool_channel = tf.keras.layers.GlobalMaxPooling3D()(input_xs)
        maxpool_channel = tf.keras.layers.Reshape((1, 1, 1, channel))(maxpool_channel)
        avgpool_channel = tf.keras.layers.GlobalAveragePooling3D()(input_xs)
        avgpool_channel = tf.keras.layers.Reshape((1, 1, 1, channel))(avgpool_channel)
        Dense_One = tf.keras.layers.Dense(units=int(channel * reduction_ratio), activation="selu")
        Dense_Two = tf.keras.layers.Dense(units=int(channel), activation="selu")
        mlp_1_max = tf.keras.layers.Dropout(0.05)(Dense_One(maxpool_channel))
        mlp_2_max = tf.keras.layers.Reshape((1, 1, 1, channel))(tf.keras.layers.Dropout(0.05)(Dense_Two(mlp_1_max)))
        mlp_1_avg = tf.keras.layers.Dropout(0.05)(Dense_One(avgpool_channel))
        mlp_2_avg = tf.keras.layers.Reshape((1, 1, 1, channel))(tf.keras.layers.Dropout(0.05)(Dense_Two(mlp_1_avg)))
        ca_feature = tf.keras.layers.Activation("sigmoid")(tf.keras.layers.Add()([mlp_2_max, mlp_2_avg]))
        return tf.keras.layers.Multiply()([ca_feature, input_xs])

    def spatial_attention(channel_refined_feature):
        maxpool_spatial = tf.keras.layers.Lambda(lambda x: K.max(x, axis=4, keepdims=True))(channel_refined_feature)
        avgpool_spatial = tf.keras.layers.Lambda(lambda x: K.mean(x, axis=4, keepdims=True))(channel_refined_feature)
        max_avg = tf.keras.layers.Concatenate(axis=4)([maxpool_spatial, avgpool_spatial])
        return tf.keras.layers.Conv3D(1, (3, 3, 3), padding="same", activation="sigmoid", use_bias=False)(max_avg)

    def ba_cbam(input_xs):
        channel_ref = channel_attention(input_xs, reduction_ratio=0.5)
        spatial_ref = spatial_attention(channel_ref)
        return tf.keras.layers.Add()([tf.keras.layers.Multiply()([channel_ref, spatial_ref]), input_xs])

    def layer_block(inputimg, kernel_size, feature):
        mod = tf.keras.layers.Conv3D(int(feature), kernel_size=kernel_size, padding="same")(inputimg)
        mod = tf.keras.layers.BatchNormalization()(mod)
        mod = tf.keras.layers.Concatenate(axis=-1)([mod, inputimg])
        mod = tf.keras.layers.Activation("selu")(mod)
        mod = tf.keras.layers.MaxPooling3D(pool_size=(2, 2, 2), padding="same")(mod)
        return ba_cbam(mod)

    input_pickle = tf.keras.layers.Input(shape=(5,), name="ba_pickle")
    input_img = tf.keras.layers.Input(shape=(145, 121, 121, 2), name="ba_img")
    k_list = []
    for i in range(2):
        kernel_size = (2 * (i + 1) + 1, 2 * (i + 1) + 1, 2 * (i + 1) + 1)
        mod = input_img
        for j in range(5):
            mod = layer_block(mod, kernel_size, 2 ** (j + 4))
        k_list.append(mod)
    opt = tf.keras.layers.Concatenate(axis=-1)(k_list)
    opt = tf.keras.layers.Conv3D(1024, kernel_size=(1, 1, 1), padding="same")(opt)
    opt = tf.keras.layers.BatchNormalization()(opt)
    opt = tf.keras.layers.Activation("selu")(opt)
    opt = tf.keras.layers.GlobalAveragePooling3D()(opt)
    opt = tf.keras.layers.Dropout(0.02)(opt)
    out_1 = tf.keras.layers.Concatenate(axis=1)([opt, input_pickle])
    for i in range(2):
        out_1 = tf.keras.layers.Dense(128)(out_1)
        out_1 = tf.keras.layers.Activation(ba_swish)(out_1)
        out_1 = tf.keras.layers.Dropout(0.02)(out_1)
    out_1 = tf.keras.layers.Dense(1, activation="linear", name="final_pred")(out_1)
    ba_model = Model(inputs=[input_img, input_pickle], outputs=out_1, name="BrainAge_Model")
    ba_model.trainable = False
    return ba_model


def build_discriminator(rows, columns, heights, channel):
    input_img = tf.keras.layers.Input(shape=(rows, columns, heights, channel), name="Dis_in")
    enc = tf.keras.layers.Conv3D(
        32, (5, 5, 5), strides=(2, 2, 2), name="dis_c1", kernel_regularizer=regularizers.l2(0.0001)
    )(input_img)
    enc = tf.keras.layers.BatchNormalization(name="dis_bn1")(enc)
    enc = tf.keras.layers.Activation("selu", name="dis_selu1")(enc)
    enc2 = tf.keras.layers.Conv3D(
        64, (5, 5, 5), strides=(2, 2, 2), name="dis_c2", kernel_regularizer=regularizers.l2(0.0001)
    )(enc)
    enc2 = tf.keras.layers.BatchNormalization(name="dis_bn2")(enc2)
    enc2 = tf.keras.layers.Activation("selu", name="dis_selu2")(enc2)
    enc3 = tf.keras.layers.Conv3D(
        128, (5, 5, 5), strides=(2, 2, 2), name="dis_c3", kernel_regularizer=regularizers.l2(0.0001)
    )(enc2)
    enc3 = tf.keras.layers.BatchNormalization(name="dis_bn3")(enc3)
    enc3 = tf.keras.layers.Activation("selu", name="dis_selu3")(enc3)
    enc4 = tf.keras.layers.Conv3D(
        256, (5, 5, 5), strides=(2, 2, 2), name="dis_c4", kernel_regularizer=regularizers.l2(0.0001)
    )(enc3)
    enc4 = tf.keras.layers.BatchNormalization(name="dis_bn4")(enc4)
    enc4 = tf.keras.layers.Activation("selu", name="dis_selu4")(enc4)
    enc4_flat = tf.keras.layers.Flatten(name="dis_out_Fmap")(enc4)
    enc5 = tf.keras.layers.Dropout(0.5, name="dis_drop")(enc4_flat)
    dec = tf.keras.layers.Dense(64, activation="selu", name="dis_d1", kernel_regularizer=regularizers.l2(0.0001))(enc5)
    dec = tf.keras.layers.Dense(1, activation="linear", name="dis_out_TF", kernel_regularizer=regularizers.l2(0.0001))(
        dec
    )
    return Model(input_img, [dec, enc4_flat], name="Discriminator")


class CVAE_GAN_Advanced(tf.keras.Model):

    def __init__(self, generator, discriminator, ba_model=None, **kwargs):
        super().__init__(**kwargs)
        self.generator = generator
        self.discriminator = discriminator
        self.ba_model = ba_model
        self.d_weight = tf.Variable(0.0, trainable=False, dtype=tf.float32)
        self.bio_weight = tf.Variable(0.0, trainable=False, dtype=tf.float32)
        self.kl_weight = tf.Variable(0.0, trainable=False, dtype=tf.float32)
        self.d_update_flag = tf.Variable(1.0, trainable=False, dtype=tf.float32)
        self.d_step = tf.Variable(0, dtype=tf.int64, trainable=False)
        self.log_var_rmse = tf.Variable(0.0, trainable=True, dtype=tf.float32, name="log_var_rmse")
        self.log_var_delta = tf.Variable(-1.6094, trainable=True, dtype=tf.float32, name="log_var_delta")
        self.log_var_grmse = tf.Variable(0.0, trainable=True, dtype=tf.float32, name="log_var_grmse")
        self.log_var_rrmse = tf.Variable(0.0, trainable=True, dtype=tf.float32, name="log_var_rrmse")
        self.log_var_bio = tf.Variable(0.6931, trainable=True, dtype=tf.float32, name="log_var_bio") if ba_model is not None else None

    def compile(self, g_optimizer, d_optimizer, **kwargs):
        super().compile(**kwargs)
        self.g_optimizer = g_optimizer
        self.d_optimizer = d_optimizer
        self.optimizer = self.g_optimizer
        self.loss_tracker_g = tf.keras.metrics.Mean(name="g_loss")
        self.loss_tracker_d = tf.keras.metrics.Mean(name="d_loss")
        self.rmse_tracker = tf.keras.metrics.Mean(name="rmse")
        self.grmse_tracker = tf.keras.metrics.Mean(name="g_rmse")
        self.rrmse_tracker = tf.keras.metrics.Mean(name="r_rmse")
        self.kl_tracker = tf.keras.metrics.Mean(name="kl")
        self.bio_tracker = tf.keras.metrics.Mean(name="bio_loss")
        self.fmap_tracker = tf.keras.metrics.Mean(name="fmap_loss")
        self.delta_rmse_tracker = tf.keras.metrics.Mean(name="delta_rmse")

    @property
    def metrics(self):
        base_metrics = [
            self.loss_tracker_g,
            self.loss_tracker_d,
            self.rmse_tracker,
            self.grmse_tracker,
            self.rrmse_tracker,
            self.kl_tracker,
            self.fmap_tracker,
            self.delta_rmse_tracker,
        ]
        if self.ba_model is not None:
            base_metrics.append(self.bio_tracker)
        return base_metrics

    def pad_for_ba_model(self, img):
        paddings = tf.constant([[0, 0], [7, 10], [12, 13], [0, 9], [0, 0]])
        return tf.pad(img, paddings, "CONSTANT")

    def calc_spatial_loss(self, y_true, y_pred, space_mask):
        space_mask = tf.cast(space_mask, tf.float32)
        sq_diff = tf.reduce_mean(tf.square(y_pred - y_true), axis=-1, keepdims=True)
        masked_sq_diff = sq_diff * space_mask
        region_sum = tf.reduce_sum(masked_sq_diff, axis=[1, 2, 3])
        region_vol = tf.reduce_sum(space_mask, axis=[1, 2, 3]) + 1e-08
        region_mse = region_sum / region_vol
        return tf.reduce_mean(region_mse, axis=1)

    def calc_regional_loss(self, y_true, y_pred, labels):
        # Average squared error within each binary anatomical mask, then across regions.
        error = tf.reshape(tf.reduce_mean(tf.square(y_pred-y_true), axis=-1), [tf.shape(y_true)[0], -1])
        sums = tf.sparse.sparse_dense_matmul(labels, tf.transpose(error))
        region_mse = tf.math.divide_no_nan(sums, region_counts[:, None])
        return tf.math.divide_no_nan(tf.reduce_sum(region_mse, axis=0), tf.reduce_sum(tf.cast(region_counts > 0, tf.float32)))

    def train_step(self, data):
        if len(data) == 3:
            x, y, sample_weight = data
            sample_weight = tf.cast(sample_weight, tf.float32)
        elif len(data) == 2:
            x, y = data
            sample_weight = None
        else:
            x = data[0]
            y = None
            sample_weight = None
        X_b, cond_b = x
        Y_b = y
        batch_sz = tf.shape(Y_b)[0]
        gender_b = cond_b[:, 2:3]
        icv_b = cond_b[:, 5:6]
        race_b = cond_b[:, 6:9]
        ba_pickle_b = tf.concat([gender_b, race_b, icv_b], axis=1)
        with tf.GradientTape() as tape_d, tf.GradientTape() as tape_g:
            mean_b, logsigma_b, latent_b, fake_Y = self.generator([X_b, cond_b], training=True)
            D_real_tf, D_real_fmap = self.discriminator(Y_b, training=True)
            D_fake_tf, D_fake_fmap = self.discriminator(fake_Y, training=True)
            d_loss_real = tf.reduce_mean(tf.nn.relu(1.0 - D_real_tf))
            d_loss_fake = tf.reduce_mean(tf.nn.relu(1.0 + D_fake_tf))
            d_loss = (d_loss_real + d_loss_fake) * self.d_weight
            adv_loss_batch = -tf.reduce_mean(D_fake_tf, axis=[1])
            fmap_loss_batch = tf.sqrt(tf.reduce_mean(tf.square(D_fake_fmap - D_real_fmap), axis=[1]))
            rmse_batch = tf.sqrt(tf.reduce_mean(tf.square(fake_Y - Y_b), axis=[1, 2, 3, 4]))
            real_delta_abs = tf.abs(Y_b - X_b)
            attention_mask = 1.0 + 5.0 * real_delta_abs
            delta_rmse_batch = tf.sqrt(tf.reduce_mean(attention_mask * tf.square(fake_Y - Y_b), axis=[1, 2, 3, 4]))
            free_bits = 1.0
            kl_batch = -0.5 * tf.reduce_sum(1 + logsigma_b - tf.square(mean_b) - tf.exp(logsigma_b), axis=1)
            kl_clipped = tf.clip_by_value(kl_batch, free_bits, 50.0)
            g_rmse_batch = self.calc_spatial_loss(Y_b, fake_Y, mask) if USE_SPATIAL_LOSS else tf.zeros([batch_sz])
            r_rmse_batch = self.calc_regional_loss(Y_b, fake_Y, label) if USE_SPATIAL_LOSS else tf.zeros([batch_sz])
            loss_rmse_w = tf.exp(-self.log_var_rmse) * rmse_batch + self.log_var_rmse
            loss_delta_w = tf.exp(-self.log_var_delta) * delta_rmse_batch + self.log_var_delta
            loss_grmse_w = tf.exp(-self.log_var_grmse) * g_rmse_batch + self.log_var_grmse
            loss_rrmse_w = tf.exp(-self.log_var_rrmse) * r_rmse_batch + self.log_var_rrmse
            g_loss_batch = (
                loss_rmse_w
                + loss_delta_w
                + loss_grmse_w
                + loss_rrmse_w
                + 0.001 * self.kl_weight * kl_clipped
                + 0.1 * adv_loss_batch * self.d_weight
                + 0.1 * fmap_loss_batch * self.d_weight
            )
            bio_batch = tf.zeros([batch_sz])
            if self.ba_model is not None:
                padded_fake_Y = self.pad_for_ba_model(fake_Y)
                padded_true_Y = self.pad_for_ba_model(Y_b)
                pred_bio_fake = self.ba_model([padded_fake_Y, ba_pickle_b], training=False)
                pred_bio_true = self.ba_model([padded_true_Y, ba_pickle_b], training=False)
                error = pred_bio_fake - pred_bio_true
                bio_raw = tf.reduce_mean(
                    tf.where(tf.abs(error) < 1.0, 0.5 * tf.square(error), tf.abs(error) - 0.5), axis=1
                )
                loss_bio_w = tf.exp(-self.log_var_bio) * bio_raw + self.log_var_bio
                g_loss_batch += loss_bio_w * self.bio_weight
                bio_batch = bio_raw
            if sample_weight is not None:
                g_loss = tf.reduce_sum(g_loss_batch * sample_weight) / (tf.reduce_sum(sample_weight) + 1e-08)
            else:
                g_loss = tf.reduce_mean(g_loss_batch)
        if self.discriminator.trainable:
            d_grads = tape_d.gradient(d_loss, self.discriminator.trainable_variables)
            d_grads = [g * self.d_update_flag if g is not None else None for g in d_grads]
            self.d_optimizer.apply_gradients(zip(d_grads, self.discriminator.trainable_variables))
            self.loss_tracker_d.update_state(d_loss)
        if self.generator.trainable:
            g_vars = self.generator.trainable_variables + [
                self.log_var_rmse,
                self.log_var_delta,
                self.log_var_grmse,
                self.log_var_rrmse,
            ]
            if self.ba_model is not None:
                g_vars.append(self.log_var_bio)
            g_grads = tape_g.gradient(g_loss, g_vars)
            valid_g_grads_vars = [(grad, var) for grad, var in zip(g_grads, g_vars) if grad is not None]
            self.g_optimizer.apply_gradients(valid_g_grads_vars)
        self.loss_tracker_g.update_state(g_loss_batch, sample_weight=sample_weight)
        self.rmse_tracker.update_state(rmse_batch, sample_weight=sample_weight)
        self.delta_rmse_tracker.update_state(delta_rmse_batch, sample_weight=sample_weight)
        self.kl_tracker.update_state(kl_batch, sample_weight=sample_weight)
        self.fmap_tracker.update_state(fmap_loss_batch, sample_weight=sample_weight)
        if USE_SPATIAL_LOSS:
            self.grmse_tracker.update_state(g_rmse_batch, sample_weight=sample_weight)
            self.rrmse_tracker.update_state(r_rmse_batch, sample_weight=sample_weight)
        if self.ba_model is not None:
            self.bio_tracker.update_state(bio_batch * self.bio_weight, sample_weight=sample_weight)
        res = {
            "g_loss": self.loss_tracker_g.result(),
            "rmse": self.rmse_tracker.result(),
            "delta_rmse": self.delta_rmse_tracker.result(),
            "kl": self.kl_tracker.result(),
            "d_loss": self.loss_tracker_d.result(),
            "fmap_loss": self.fmap_tracker.result(),
        }
        if USE_SPATIAL_LOSS:
            res.update({"g_rmse": self.grmse_tracker.result(), "r_rmse": self.rrmse_tracker.result()})
        if self.ba_model is not None:
            res["bio_loss"] = self.bio_tracker.result()
        return res

    def test_step(self, data):
        if len(data) == 3:
            x, y, sample_weight = data
            sample_weight = tf.cast(sample_weight, tf.float32)
        elif len(data) == 2:
            x, y = data
            sample_weight = None
        else:
            x = data[0]
            y = None
            sample_weight = None
        X_b, cond_b = x
        Y_b = y
        batch_sz = tf.shape(Y_b)[0]
        gender_b = cond_b[:, 2:3]
        icv_b = cond_b[:, 5:6]
        race_b = cond_b[:, 6:9]
        ba_pickle_b = tf.concat([gender_b, race_b, icv_b], axis=1)
        mean_b, logsigma_b, latent_z = self.generator.get_layer("Encoder")([X_b, cond_b], training=False)
        z_inference = tf.repeat(tf.expand_dims(latent_z, 1), k, axis=1) if len(latent_z.shape) == 2 else latent_z
        fake_Y = self.generator.get_layer("Decoder")([z_inference, cond_b, X_b], training=False)
        D_real_tf, D_real_fmap = self.discriminator(Y_b, training=False)
        D_fake_tf, D_fake_fmap = self.discriminator(fake_Y, training=False)
        d_loss_real = tf.reduce_mean(tf.nn.relu(1.0 - D_real_tf))
        d_loss_fake = tf.reduce_mean(tf.nn.relu(1.0 + D_fake_tf))
        d_loss = (d_loss_real + d_loss_fake) * self.d_weight
        self.loss_tracker_d.update_state(d_loss)
        adv_loss_batch = -tf.reduce_mean(D_fake_tf, axis=[1])
        fmap_loss_batch = tf.sqrt(tf.reduce_mean(tf.square(D_fake_fmap - D_real_fmap), axis=[1]))
        rmse_batch = tf.sqrt(tf.reduce_mean(tf.square(fake_Y - Y_b), axis=[1, 2, 3, 4]))
        real_delta_abs = tf.abs(Y_b - X_b)
        attention_mask = 1.0 + 5.0 * real_delta_abs
        delta_rmse_batch = tf.sqrt(tf.reduce_mean(attention_mask * tf.square(fake_Y - Y_b), axis=[1, 2, 3, 4]))
        free_bits = 1.0
        kl_batch = -0.5 * tf.reduce_sum(1 + logsigma_b - tf.square(mean_b) - tf.exp(logsigma_b), axis=1)
        kl_clipped = tf.clip_by_value(kl_batch, free_bits, 50.0)
        g_rmse_batch = self.calc_spatial_loss(Y_b, fake_Y, mask) if USE_SPATIAL_LOSS else tf.zeros([batch_sz])
        r_rmse_batch = self.calc_regional_loss(Y_b, fake_Y, label) if USE_SPATIAL_LOSS else tf.zeros([batch_sz])
        loss_rmse_w = tf.exp(-self.log_var_rmse) * rmse_batch + self.log_var_rmse
        loss_delta_w = tf.exp(-self.log_var_delta) * delta_rmse_batch + self.log_var_delta
        loss_grmse_w = tf.exp(-self.log_var_grmse) * g_rmse_batch + self.log_var_grmse
        loss_rrmse_w = tf.exp(-self.log_var_rrmse) * r_rmse_batch + self.log_var_rrmse
        g_loss_batch = (
            loss_rmse_w
            + loss_delta_w
            + loss_grmse_w
            + loss_rrmse_w
            + 0.001 * self.kl_weight * kl_clipped
            + 0.1 * adv_loss_batch * self.d_weight
            + 0.1 * fmap_loss_batch * self.d_weight
        )
        bio_batch = tf.zeros([batch_sz])
        if self.ba_model is not None:
            padded_fake_Y = self.pad_for_ba_model(fake_Y)
            padded_true_Y = self.pad_for_ba_model(Y_b)
            pred_bio_fake = self.ba_model([padded_fake_Y, ba_pickle_b], training=False)
            pred_bio_true = self.ba_model([padded_true_Y, ba_pickle_b], training=False)
            error = pred_bio_fake - pred_bio_true
            bio_batch = tf.reduce_mean(
                tf.where(tf.abs(error) < 1.0, 0.5 * tf.square(error), tf.abs(error) - 0.5), axis=1
            )
            loss_bio_w = tf.exp(-self.log_var_bio) * bio_batch + self.log_var_bio
            g_loss_batch += loss_bio_w * self.bio_weight
        self.loss_tracker_g.update_state(g_loss_batch, sample_weight=sample_weight)
        self.rmse_tracker.update_state(rmse_batch, sample_weight=sample_weight)
        self.kl_tracker.update_state(kl_batch, sample_weight=sample_weight)
        self.delta_rmse_tracker.update_state(delta_rmse_batch, sample_weight=sample_weight)
        self.fmap_tracker.update_state(fmap_loss_batch, sample_weight=sample_weight)
        if USE_SPATIAL_LOSS:
            self.grmse_tracker.update_state(g_rmse_batch, sample_weight=sample_weight)
            self.rrmse_tracker.update_state(r_rmse_batch, sample_weight=sample_weight)
        if self.ba_model is not None:
            self.bio_tracker.update_state(bio_batch * self.bio_weight, sample_weight=sample_weight)
        res = {
            "g_loss": self.loss_tracker_g.result(),
            "rmse": self.rmse_tracker.result(),
            "delta_rmse": self.delta_rmse_tracker.result(),
            "kl": self.kl_tracker.result(),
            "d_loss": self.loss_tracker_d.result(),
            "fmap_loss": self.fmap_tracker.result(),
        }
        if USE_SPATIAL_LOSS:
            res.update({"g_rmse": self.grmse_tracker.result(), "r_rmse": self.rrmse_tracker.result()})
        if self.ba_model is not None:
            res["bio_loss"] = self.bio_tracker.result()
        return res

    @tf.function
    def inference_step(self, X_b, cond_b):
        mean_b, _, latent_z = self.generator.get_layer("Encoder")([X_b, cond_b], training=False)
        z_inference = tf.repeat(tf.expand_dims(latent_z, 1), k, axis=1) if len(latent_z.shape) == 2 else latent_z
        fake_Y = self.generator.get_layer("Decoder")([z_inference, cond_b, X_b], training=False)
        return fake_Y


class UnifiedCSVLogger(Callback):

    def __init__(self, filename, train_split, val_split_1, val_split_2, val_split_3):
        super().__init__()
        self.filename = filename
        self.train_split = train_split
        self.val_split_1 = val_split_1
        self.val_split_2 = val_split_2
        self.val_split_3 = val_split_3
        self.file_exists = os.path.exists(filename)

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        keys = list(logs.keys())
        if not self.file_exists:
            with open(self.filename, "w") as f:
                f.write("epoch,train_split,val_split_1,val_split_2,val_split_3," + ",".join(keys) + "\n")
            self.file_exists = True
        with open(self.filename, "a") as f:
            row = [str(epoch), self.train_split, self.val_split_1, self.val_split_2, self.val_split_3]
            row += [f"{logs[k]:.6f}" if isinstance(logs[k], float) else str(logs[k]) for k in keys]
            f.write(",".join(row) + "\n")


splits_order = np.random.permutation(training_data_count)
temp_idx = str(splits_order[0]).zfill(2)
temp_X = np.load(filepath + f"current_data/training/patient_img_training_X_{temp_idx}.npy", mmap_mode="r")
temp_X = temp_X[:, 7:135, 12:108, :112, [0, 2]]
rows, columns, heights = temp_X.shape[1:4]
channel = 2
conditions = 9
ba_model = None
if USE_BIOLOGICAL_LOSS:
    print("[INFO] Loading fixed brain-age regressor")
    ba_model = build_brain_age_model()
    loaded_weights = np.load(BRAIN_AGE_WEIGHTS_PATH, allow_pickle=True)
    ba_model.set_weights(list(loaded_weights))
    ba_model.trainable = False
encoder, decoder, G = build_generator(rows, columns, heights, channel, n_latent, conditions)
D = build_discriminator(rows, columns, heights, channel)
cvae_gan = CVAE_GAN_Advanced(generator=G, discriminator=D, ba_model=ba_model)
g_optimizer = Adam(learning_rate=initial_learning_rate, clipnorm=1.0)
d_optimizer = Adam(learning_rate=4 * initial_learning_rate, clipnorm=1.0)
cvae_gan.compile(g_optimizer=g_optimizer, d_optimizer=d_optimizer)


if glob.glob(os.path.join(dst, img_folder, "model", "*", "*.h5")):
    raise FileExistsError("Use a fresh training directory for the generator.")


class KLAnnealingCallback(Callback):

    def __init__(self):
        super().__init__()

    def on_epoch_begin(self, epoch, logs=None):
        new_weight = min(1.0, epoch / 10.0)
        tf.keras.backend.set_value(self.model.kl_weight, new_weight)


class SaveSubModels(Callback):

    def __init__(self, split_num):
        super().__init__()
        self.split_num = split_num

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        val_rmse_val = logs.get("val_rmse", 0.0)
        if epoch % 6 == 0 or epoch == epochs - 1:
            gen_filename = f"CVAEmodel_{str(global_epoch).zfill(3)}_split{self.split_num}_gen_epoch{epoch:03d}_valrmse{val_rmse_val:.4f}.h5"
            dis_filename = f"CVAEmodel_{str(global_epoch).zfill(3)}_split{self.split_num}_dis_epoch{epoch:03d}_valrmse{val_rmse_val:.4f}.h5"
            self.model.generator.save_weights(os.path.join(dst, img_folder, "model/unet", gen_filename))
            self.model.discriminator.save_weights(os.path.join(dst, img_folder, "model/dis", dis_filename))
            weights_dict = {
                "log_var_rmse": K.get_value(self.model.log_var_rmse),
                "log_var_delta": K.get_value(self.model.log_var_delta),
                "log_var_grmse": K.get_value(self.model.log_var_grmse),
                "log_var_rrmse": K.get_value(self.model.log_var_rrmse),
            }
            if self.model.ba_model is not None:
                weights_dict["log_var_bio"] = K.get_value(self.model.log_var_bio)
            weights_dict_actual = {k: np.exp(-v) for k, v in weights_dict.items()}
            weight_filename = (
                f"UncertaintyWeights_{str(global_epoch).zfill(3)}_split{self.split_num}_epoch{epoch:03d}.npy"
            )
            np.save(os.path.join(dst, img_folder, "model/unet", weight_filename), weights_dict_actual)
            print(f"  [INFO] Loss weights saved: {weights_dict_actual}")


print("\n========== Computing sample weights ==========")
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
global_sw_train = {}
global_sw_val = {}
curr_t, curr_v = 0, 0
for i in range(training_data_count):
    idx_str = str(i).zfill(2)
    global_sw_train[idx_str] = sw_all_t[curr_t : curr_t + len_train[i]]
    global_sw_val[idx_str] = sw_all_v[curr_v : curr_v + len_val[i]]
    curr_t += len_train[i]
    curr_v += len_val[i]
gc.collect()


def load_val_split(split_str, sw_dict):
    X_v = np.load(filepath + "current_data/validating/patient_img_validating_X_" + split_str + ".npy")
    Y_v = np.load(filepath + "future_data/validating/patient_img_validating_Y_" + split_str + ".npy")
    z_v = np.load(filepath + "patient_info_validating_" + split_str + ".npy")
    ICV_X_v = z_v[:, 7] / ICV_standard
    ICV_Y_v = z_v[:, 8] / ICV_standard
    X_v /= ICV_X_v[:, None, None, None, None].astype(np.float32)
    Y_v /= ICV_Y_v[:, None, None, None, None].astype(np.float32)
    X_v = X_v[:, 7:135, 12:108, :112, [0, 2]]
    Y_v = Y_v[:, 7:135, 12:108, :112, [0, 2]]
    yr_v = z_v[:, 2] - z_v[:, 1]
    Gender_v = z_v[:, 3]
    APOE_v = z_v[:, 4]
    CDR_v = cdr_to_class(z_v[:, 5])
    ICV_X_val_v = z_v[:, 7] / ICV_standard
    Age_v = (z_v[:, 1] - 50) / 10
    sw_v = sw_dict[split_str]
    z_v_oh = RACE_one_hot_encoding(z_v)
    Race_oh_v = z_v_oh[:, 9:]
    cond_v = np.concatenate(
        (
            np.expand_dims(yr_v, 1),
            np.expand_dims(Age_v, 1),
            np.expand_dims(Gender_v, 1),
            np.expand_dims(APOE_v, 1),
            np.expand_dims(CDR_v, 1),
            np.expand_dims(ICV_X_val_v, 1),
            Race_oh_v,
        ),
        axis=1,
    )

    return X_v, Y_v, cond_v, sw_v


current_lr = initial_learning_rate


def fast_val_generator():
    for idx in range(training_data_count):
        split_str = str(idx).zfill(2)
        X_v, Y_v, cond_v, sw_v = load_val_split(split_str, global_sw_val)
        for i in range(len(X_v)):
            yield ((X_v[i], cond_v[i]), Y_v[i], sw_v[i])


fast_val_dataset = (
    tf.data.Dataset.from_generator(
        fast_val_generator,
        output_types=((tf.float32, tf.float32), tf.float32, tf.float32),
        output_shapes=(((rows, columns, heights, channel), (conditions,)), (rows, columns, heights, channel), ()),
    )
    .batch(8)
    .prefetch(tf.data.experimental.AUTOTUNE)
)


total_training_epochs = training_data_count * epochs
for step_count, train_idx in enumerate(splits_order):
    train_split_str = str(train_idx).zfill(2)
    print(f"\n>>> Training block: {train_split_str} (Progress: {step_count + 1}/{training_data_count})")
    current_batch_size = 6
    if USE_DISCRIMINATOR and step_count >= DISC_START_SPLIT:
        K.set_value(cvae_gan.d_weight, 1.0)
        current_batch_size = 1
        print("  [INFO] Discriminator training enabled (hinge)")
    else:
        K.set_value(cvae_gan.d_weight, 0.0)
        print("  [INFO] Discriminator training disabled")
    if USE_BIOLOGICAL_LOSS and step_count >= BIO_START_SPLIT:
        K.set_value(cvae_gan.bio_weight, 1.0)
        current_batch_size = 1
        print("  [INFO] Brain-age consistency enabled")
    else:
        K.set_value(cvae_gan.bio_weight, 0.0)
        print("  [INFO] Brain-age consistency disabled")
    K.set_value(cvae_gan.g_optimizer.learning_rate, current_lr)
    K.set_value(cvae_gan.d_optimizer.learning_rate, current_lr * 20)
    print(f"  [INFO] Training batch size: {current_batch_size}")
    X = np.load(filepath + "current_data/training/patient_img_training_X_" + train_split_str + ".npy")
    Y = np.load(filepath + "future_data/training/patient_img_training_Y_" + train_split_str + ".npy")
    z = np.load(filepath + "patient_info_training_" + train_split_str + ".npy")
    ICV_X_raw = z[:, 7] / ICV_standard
    ICV_Y_raw = z[:, 8] / ICV_standard
    X /= ICV_X_raw[:, None, None, None, None].astype(np.float32)
    Y /= ICV_Y_raw[:, None, None, None, None].astype(np.float32)
    shuffle_idx = np.random.permutation(np.arange(z.shape[0]))
    X, Y, z = (X[shuffle_idx, :], Y[shuffle_idx, :], z[shuffle_idx, :])
    X = X[:, 7:135, 12:108, :112, [0, 2]]
    Y = Y[:, 7:135, 12:108, :112, [0, 2]]
    yr = z[:, 2] - z[:, 1]
    Gender = z[:, 3]
    APOE = z[:, 4]
    CDR = cdr_to_class(z[:, 5])
    ICV_X = z[:, 7] / ICV_standard
    Age = (z[:, 1] - 50) / 10
    sw = global_sw_train[train_split_str][shuffle_idx]
    z_oh = RACE_one_hot_encoding(z)
    Race_oh = z_oh[:, 9:]
    cond = np.concatenate(
        (
            np.expand_dims(yr, 1),
            np.expand_dims(Age, 1),
            np.expand_dims(Gender, 1),
            np.expand_dims(APOE, 1),
            np.expand_dims(CDR, 1),
            np.expand_dims(ICV_X, 1),
            Race_oh,
        ),
        axis=1,
    )
    train_dataset = tf.data.Dataset.from_tensor_slices(((X, cond), Y, sw))
    train_dataset = (
        train_dataset.shuffle(buffer_size=len(X)).batch(current_batch_size).prefetch(tf.data.experimental.AUTOTUNE)
    )
    reduce_lr = ReduceLROnPlateau(monitor="val_g_loss", factor=0.8, patience=1, min_lr=1e-05, verbose=1)
    unified_csv_filename = os.path.join(
        dst, img_folder, f"model_{img_folder}_" + str(global_epoch).zfill(3) + "_Unified_GAN_csvlog.csv"
    )
    unified_logger = UnifiedCSVLogger(unified_csv_filename, train_split_str, "All_Val", "-", "-")
    kl_cb = KLAnnealingCallback()
    history = cvae_gan.fit(
        train_dataset,
        epochs=epochs,
        validation_data=fast_val_dataset,
        callbacks=[reduce_lr, unified_logger, SaveSubModels(train_split_str), kl_cb],
    )
    current_lr *= LR_DECAY_PER_SPLIT
    print(f"Block {train_split_str} complete; next learning rate: {current_lr:.2e}")
