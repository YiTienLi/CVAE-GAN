# Author: Yi-Tien Li
# Revised: 2026-12-17
# https://hub.tmu.edu.tw/en/persons/yi-tien-li/
# Copyright (c) 2026. All rights reserved. See RIGHTS.md for applicable rights and terms.

"""Network constructors shared by training, adaptation and inference."""

import os
import numpy as np

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras import regularizers, backend as K

k = 100
n_latent = 64


def cdr_to_class(cdr_array):
    cdr_class = np.zeros(cdr_array.shape)
    thresh = [0, 0.5, 3, 4.5, 9.5, 16]
    for ii in range(len(thresh)):
        cdr_class[cdr_array >= thresh[ii]] = ii
    return cdr_class


def swish(x):
    return tf.keras.backend.sigmoid(0.1 * x) * x


def cbam_module(input_xs, reduction_ratio=0.25, prefix="cbam"):
    channel = int(input_xs.shape[-1])
    maxpool_channel = tf.keras.layers.Reshape((1, 1, 1, channel), name=f"{prefix}_max_reshape")(
        tf.keras.layers.GlobalMaxPooling3D(name=f"{prefix}_gmp")(input_xs)
    )
    avgpool_channel = tf.keras.layers.Reshape((1, 1, 1, channel), name=f"{prefix}_avg_reshape")(
        tf.keras.layers.GlobalAveragePooling3D(name=f"{prefix}_gap")(input_xs)
    )
    Dense_One = tf.keras.layers.Dense(
        units=int(channel * reduction_ratio),
        activation=swish,
        name=f"{prefix}_d1",
        kernel_regularizer=regularizers.l2(0.0001),
    )
    Dense_Two = tf.keras.layers.Dense(
        units=int(channel), activation=swish, name=f"{prefix}_d2", kernel_regularizer=regularizers.l2(0.0001)
    )
    mlp_2_max = Dense_Two(Dense_One(maxpool_channel))
    mlp_2_avg = Dense_Two(Dense_One(avgpool_channel))
    ca_feature = tf.keras.layers.Activation("sigmoid", name=f"{prefix}_ca_sig")(
        tf.keras.layers.Add(name=f"{prefix}_ca_add")([mlp_2_max, mlp_2_avg])
    )
    channel_ref = tf.keras.layers.Multiply(name=f"{prefix}_ca_mul")([ca_feature, input_xs])
    maxpool_sp = tf.keras.layers.Lambda(lambda x: K.max(x, axis=4, keepdims=True), name=f"{prefix}_sp_max")(channel_ref)
    avgpool_sp = tf.keras.layers.Lambda(lambda x: K.mean(x, axis=4, keepdims=True), name=f"{prefix}_sp_avg")(
        channel_ref
    )
    max_avg = tf.keras.layers.Concatenate(axis=4, name=f"{prefix}_sp_concat")([maxpool_sp, avgpool_sp])
    sp_ref = tf.keras.layers.Conv3D(
        1,
        (3, 3, 3),
        padding="same",
        activation="sigmoid",
        use_bias=False,
        name=f"{prefix}_sp_conv",
        kernel_regularizer=regularizers.l2(0.0001),
    )(max_avg)
    return tf.keras.layers.Add(name=f"{prefix}_out_add")(
        [tf.keras.layers.Multiply(name=f"{prefix}_sp_mul")([channel_ref, sp_ref]), input_xs]
    )


def sampling(args):
    mean, logsigma = args
    local_mu = K.repeat(mean, k)
    local_sigma = K.repeat(logsigma, k)
    epsilon = K.random_normal(shape=(K.shape(mean)[0], k, n_latent), mean=0.0, stddev=1.0)
    return local_mu + K.exp(local_sigma / 2) * epsilon


def build_decoder_adapter(n_latent=64):
    inp = tf.keras.layers.Input(shape=(n_latent,), name="adapter_mu_in")
    h = tf.keras.layers.Dense(128, activation=swish, name="adapter_dense1")(inp)
    h = tf.keras.layers.Dense(128, activation=swish, name="adapter_dense2")(h)
    out = tf.keras.layers.Dense(
        n_latent, activation="linear", kernel_initializer="zeros", bias_initializer="zeros", name="adapter_out"
    )(h)
    return Model(inp, out, name="DecoderAdapter")


def sinusoidal_timestep_embedding(t, dim=64, max_period=10000.0):
    t = tf.cast(tf.reshape(t, [-1]), tf.float32)
    half = dim // 2
    freqs = tf.exp(
        -tf.math.log(tf.constant(max_period, tf.float32))
        * tf.cast(tf.range(half), tf.float32)
        / tf.cast(max(half - 1, 1), tf.float32)
    )
    args = t[:, None] * freqs[None, :]
    emb = tf.concat([tf.cos(args), tf.sin(args)], axis=-1)
    if dim % 2:
        emb = tf.pad(emb, [[0, 0], [0, 1]])
    return emb


def build_latent_bridge_denoiser(n_latent=64):
    z_in = tf.keras.layers.Input(shape=(n_latent,), name="diff_z_in")
    t_in = tf.keras.layers.Input(shape=(1,), name="diff_t_in")
    source_in = tf.keras.layers.Input(shape=(n_latent,), name="diff_source_mu_in")
    z_emb = tf.keras.layers.Dense(256, activation=swish, name="diff_z_proj")(z_in)
    t_fourier = tf.keras.layers.Lambda(lambda x: sinusoidal_timestep_embedding(x, dim=64), name="diff_t_sinusoidal")(
        t_in
    )
    t_emb = tf.keras.layers.Dense(256, activation=swish, name="diff_t1")(t_fourier)
    t_emb = tf.keras.layers.Dense(256, activation=swish, name="diff_t2")(t_emb)
    src_emb = tf.keras.layers.Dense(256, activation=swish, name="diff_src_proj")(source_in)
    h = tf.keras.layers.Add(name="diff_base_add")([z_emb, t_emb, src_emb])
    x1 = tf.keras.layers.Dense(256, activation=swish, name="diff_mlp_1")(h)
    x2 = tf.keras.layers.Dense(256, activation=swish, name="diff_mlp_2")(x1)
    x = tf.keras.layers.Add(name="diff_res_block")([h, x2])
    out_obj = tf.keras.layers.Dense(n_latent, activation="linear", name="bridge_out_grad")(x)
    return Model([z_in, t_in, source_in], out_obj, name="Latent_Bridge_Denoiser")


def build_progression_predictor(input_channels, conditions, mode="M0"):
    input_img = tf.keras.layers.Input(shape=(128, 96, 112, input_channels), name="prog_img_in")
    input_cond = tf.keras.layers.Input(shape=(conditions,), name="prog_cond_in")
    scaled_img = input_img
    enc = tf.keras.layers.Conv3D(
        32, (3, 3, 3), padding="same", activation=swish, kernel_regularizer=regularizers.l2(0.0001), name="prog_c1_1"
    )(scaled_img)
    enc = tf.keras.layers.LayerNormalization(name="prog_ln1_1")(enc)
    enc = cbam_module(enc, 0.25, prefix="prog_cbam1")
    enc = tf.keras.layers.Conv3D(
        32, (3, 3, 3), padding="same", activation=swish, kernel_regularizer=regularizers.l2(0.0001), name="prog_c1_2"
    )(enc)
    enc = tf.keras.layers.LayerNormalization(name="prog_ln1_2")(enc)
    enc2 = tf.keras.layers.Conv3D(
        64,
        (3, 3, 3),
        strides=(2, 2, 2),
        padding="same",
        activation=swish,
        kernel_regularizer=regularizers.l2(0.0001),
        name="prog_c2",
    )(enc)
    enc2 = tf.keras.layers.LayerNormalization(name="prog_ln2")(enc2)
    enc2 = cbam_module(enc2, 0.25, prefix="prog_cbam2")
    enc3 = tf.keras.layers.Conv3D(
        128,
        (3, 3, 3),
        strides=(2, 2, 2),
        padding="same",
        activation=swish,
        kernel_regularizer=regularizers.l2(0.0001),
        name="prog_c3",
    )(enc2)
    enc3 = tf.keras.layers.LayerNormalization(name="prog_ln3")(enc3)
    enc3 = cbam_module(enc3, 0.25, prefix="prog_cbam3")
    enc4 = tf.keras.layers.Conv3D(
        256,
        (3, 3, 3),
        strides=(2, 2, 2),
        padding="same",
        activation=swish,
        kernel_regularizer=regularizers.l2(0.0001),
        name="prog_c4",
    )(enc3)
    enc4 = tf.keras.layers.LayerNormalization(name="prog_ln4")(enc4)
    enc4 = cbam_module(enc4, 0.25, prefix="prog_cbam4")
    gap = tf.keras.layers.GlobalAveragePooling3D(name="prog_gap")(enc4)
    img_emb = tf.keras.layers.Dense(
        64, activation=swish, kernel_regularizer=regularizers.l2(0.0001), name="prog_img_emb"
    )(gap)
    img_emb = tf.keras.layers.Dropout(0.3, name="prog_img_drop")(img_emb)
    tab_emb = tf.keras.layers.Dense(32, activation=swish, name="prog_tab_emb1")(input_cond)
    tab_emb = tf.keras.layers.Dense(32, activation=swish, name="prog_tab_emb2")(tab_emb)
    concat_feat = tf.keras.layers.Concatenate(axis=-1, name="prog_concat")([img_emb, tab_emb])
    d = tf.keras.layers.Dense(64, activation=swish, kernel_regularizer=regularizers.l2(0.0001), name="prog_fc1")(
        concat_feat
    )
    d = tf.keras.layers.Dropout(0.4, name="prog_fc1_drop")(d)
    out_progression = tf.keras.layers.Dense(1, activation="sigmoid", name="progression_pred")(d)
    return Model([input_img, input_cond], out_progression, name=f"ProgPredictor_{mode}")


def build_generator(rows, columns, heights, channel, n_latent, conditions):
    input_img = tf.keras.layers.Input(shape=(rows, columns, heights, channel), name="Enc_img_in")
    input_cond = tf.keras.layers.Input(shape=(conditions,), name="Enc_cond_in")
    enc = tf.keras.layers.Conv3D(
        16, (3, 3, 3), padding="same", activation=swish, name="enc_c1_1", kernel_regularizer=regularizers.l2(0.0001)
    )(input_img)
    enc = cbam_module(enc, 0.25, prefix="enc_cbam1")
    enc = tf.keras.layers.Conv3D(
        16, (3, 3, 3), padding="same", activation=swish, name="enc_c1_2", kernel_regularizer=regularizers.l2(0.0001)
    )(enc)
    enc2 = tf.keras.layers.Conv3D(
        32,
        (3, 3, 3),
        strides=(2, 2, 2),
        padding="same",
        activation=swish,
        name="enc_c2_1",
        kernel_regularizer=regularizers.l2(0.0001),
    )(enc)
    enc2 = cbam_module(enc2, 0.25, prefix="enc_cbam2")
    enc2 = tf.keras.layers.Conv3D(
        32, (3, 3, 3), padding="same", activation=swish, name="enc_c2_2", kernel_regularizer=regularizers.l2(0.0001)
    )(enc2)
    enc3 = tf.keras.layers.Conv3D(
        64,
        (3, 3, 3),
        strides=(2, 2, 2),
        padding="same",
        activation=swish,
        name="enc_c3_1",
        kernel_regularizer=regularizers.l2(0.0001),
    )(enc2)
    enc3 = cbam_module(enc3, 0.25, prefix="enc_cbam3")
    enc3 = tf.keras.layers.Conv3D(
        64, (3, 3, 3), padding="same", activation=swish, name="enc_c3_2", kernel_regularizer=regularizers.l2(0.0001)
    )(enc3)
    enc4 = tf.keras.layers.Conv3D(
        128,
        (3, 3, 3),
        strides=(2, 2, 2),
        padding="same",
        activation=swish,
        name="enc_c4_1",
        kernel_regularizer=regularizers.l2(0.0001),
    )(enc3)
    enc4 = cbam_module(enc4, 0.25, prefix="enc_cbam4")
    enc4 = tf.keras.layers.Conv3D(
        128, (3, 3, 3), padding="same", activation=swish, name="enc_c4_2", kernel_regularizer=regularizers.l2(0.0001)
    )(enc4)
    enc5 = tf.keras.layers.Conv3D(
        256,
        (3, 3, 3),
        strides=(2, 2, 2),
        padding="same",
        activation=swish,
        name="enc_c5_1",
        kernel_regularizer=regularizers.l2(0.0001),
    )(enc4)
    enc5 = cbam_module(enc5, 0.25, prefix="enc_cbam5")
    enc5 = tf.keras.layers.Conv3D(
        256, (3, 3, 3), padding="same", activation=swish, name="enc_c5_2", kernel_regularizer=regularizers.l2(0.0001)
    )(enc5)
    n_x_conv = enc5.shape
    x = tf.keras.layers.Flatten(name="enc_flat")(enc5)
    n_x_flattened = tf.keras.backend.int_shape(x)
    x_encoded = tf.keras.layers.Dense(
        n_latent, activation=swish, name="enc_dense", kernel_regularizer=regularizers.l2(0.0001)
    )(x)
    mean = tf.keras.layers.Dense(
        n_latent, activation="linear", name="enc_mean", kernel_regularizer=regularizers.l2(0.0001)
    )(x_encoded)
    logsigma_raw = tf.keras.layers.Dense(
        n_latent, activation="linear", name="enc_logsigma_raw", kernel_regularizer=regularizers.l2(0.0001)
    )(x_encoded)
    logsigma = tf.keras.layers.Lambda(lambda x: tf.clip_by_value(x, -20.0, 10.0), name="enc_logsigma")(logsigma_raw)
    latent = tf.keras.layers.Lambda(sampling, output_shape=(k, n_latent), name="enc_latent")([mean, logsigma])
    encoder = Model([input_img, input_cond], [mean, logsigma, latent], name="Encoder")
    latent_in = tf.keras.layers.Input(shape=(k, n_latent), name="Dec_latent_in")
    cond_in = tf.keras.layers.Input(shape=(conditions,), name="Dec_cond_in")
    x_in = tf.keras.layers.Input(shape=(rows, columns, heights, channel), name="Dec_img_residual_in")
    input_latent_c = tf.keras.layers.GlobalAveragePooling1D(name="dec_gap")(latent_in)
    dec_input = tf.keras.layers.Concatenate(axis=-1, name="dec_concat_in")([input_latent_c, cond_in])
    dec = tf.keras.layers.Dense(
        np.prod(n_x_flattened[1:]), activation=swish, name="dec_dense1", kernel_regularizer=regularizers.l2(0.0001)
    )(dec_input)
    dec = tf.keras.layers.Reshape(tuple(n_x_conv[1:]), name="dec_reshape")(dec)
    dec = tf.keras.layers.Conv3DTranspose(
        256, (3, 3, 3), strides=(2, 2, 2), padding="same", name="dec_up1", kernel_regularizer=regularizers.l2(0.0001)
    )(dec)
    dec = tf.keras.layers.Activation(swish, name="dec_sw1_1")(dec)
    dec = tf.keras.layers.Conv3D(
        256, (3, 3, 3), padding="same", activation=swish, name="dec_c1", kernel_regularizer=regularizers.l2(0.0001)
    )(dec)
    dec2 = tf.keras.layers.Conv3DTranspose(
        128, (3, 3, 3), strides=(2, 2, 2), padding="same", name="dec_up2", kernel_regularizer=regularizers.l2(0.0001)
    )(dec)
    dec2 = tf.keras.layers.Activation(swish, name="dec_sw2_1")(dec2)
    dec2 = tf.keras.layers.Conv3D(
        128, (3, 3, 3), padding="same", activation=swish, name="dec_c2", kernel_regularizer=regularizers.l2(0.0001)
    )(dec2)
    dec3 = tf.keras.layers.Conv3DTranspose(
        64, (3, 3, 3), strides=(2, 2, 2), padding="same", name="dec_up3", kernel_regularizer=regularizers.l2(0.0001)
    )(dec2)
    dec3 = tf.keras.layers.Activation(swish, name="dec_sw3_1")(dec3)
    dec3 = tf.keras.layers.Conv3D(
        64, (3, 3, 3), padding="same", activation=swish, name="dec_c3", kernel_regularizer=regularizers.l2(0.0001)
    )(dec3)
    dec4 = tf.keras.layers.Conv3DTranspose(
        32, (3, 3, 3), strides=(2, 2, 2), padding="same", name="dec_up4", kernel_regularizer=regularizers.l2(0.0001)
    )(dec3)
    dec4 = tf.keras.layers.Activation(swish, name="dec_sw4_1")(dec4)
    dec4 = tf.keras.layers.Conv3D(
        32, (3, 3, 3), padding="same", activation=swish, name="dec_c4", kernel_regularizer=regularizers.l2(0.0001)
    )(dec4)
    dec4 = tf.keras.layers.Conv3D(
        channel,
        (1, 1, 1),
        activation="linear",
        padding="same",
        name="dec_c_final",
        kernel_regularizer=regularizers.l2(0.0001),
    )(dec4)
    out = tf.keras.layers.Add(name="dec_residual_add")([dec4, x_in])
    out = tf.keras.layers.Activation("relu", name="dec_out_img")(out)
    decoder = Model([latent_in, cond_in, x_in], out, name="Decoder")
    gen_img_in = tf.keras.layers.Input(shape=(rows, columns, heights, channel), name="Gen_img_in")
    gen_cond_in = tf.keras.layers.Input(shape=(conditions,), name="Gen_cond_in")
    g_mean, g_logsigma, g_latent = encoder([gen_img_in, gen_cond_in])
    g_out = decoder([g_latent, gen_cond_in, gen_img_in])
    generator = Model([gen_img_in, gen_cond_in], [g_mean, g_logsigma, g_latent, g_out], name="Generator")
    return (encoder, decoder, generator)
