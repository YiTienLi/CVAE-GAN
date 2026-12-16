"""Exercise all five inference paths on one synthetic pair in a temporary directory."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import nibabel as nib
from prepare import prepare


def data(root):
    source = Path(__file__).resolve().parent / "example"
    prepare(source / "pairs.csv", root / "arrays")
    frame = pd.read_csv(source / "pairs.csv")
    assert len(frame) == 5
    assert set(frame.columns) == set(
        "Partition Split_Index X Y AGE_X AGE_Y GENDER APOE CDR_X CDR_Y ICV_X ICV_Y RACE".split()
    )
    for name, g in frame.groupby("Partition"):
        mode = name.lower()
        z = np.load(root / "arrays" / f"patient_info_{mode}_00.npy")
        np.testing.assert_allclose(z[:, 1:], g.iloc[:, 4:].to_numpy())
        for key, folder in [("X", "current_data"), ("Y", "future_data")]:
            a = np.load(root / "arrays" / folder / mode / f"patient_img_{mode}_{key}_00.npy", mmap_mode="r")
            for j, path in enumerate(g[key]):
                for ch, tissue in enumerate(("GM", "WM", "CSF")):
                    img = nib.load(source / path / f"vbm_{tissue}.nii.gz")
                    assert not img.header.extensions
                    v = img.get_fdata().astype(np.float32)
                    np.testing.assert_array_equal(a[j, ..., ch], v.transpose(1, 0, 2)[::-1])
    print("PASS five synthetic pairs and all 30 maps", flush=True)


def models(r):
    import infer as m

    tf = m.tf
    tf.random.set_seed(16)
    import random

    random.seed(16)

    for n in [2, 4, 6]:
        model = m.build_progression_predictor(n, 9)
        model.save_weights(str(r / f"{n}.h5"))
    _, _, g = m.build_generator(128, 96, 112, 2, 64, 9)
    g.save_weights(str(r / "g.h5"))
    common = r / "Output_model_Diff_Common"
    common.mkdir()
    adapter = m.build_decoder_adapter()
    out = adapter.get_layer("adapter_out")
    out.kernel.assign(tf.random.normal(out.kernel.shape, stddev=0.1))
    adapter.save_weights(str(common / "a.h5"))
    m.build_latent_bridge_denoiser().save_weights(str(r / "b.h5"))
    np.savez(r / "norm.npz", common_mean=np.zeros(64), common_std=np.ones(64))
    np.savez(r / "scale.npz", scale=np.ones(2), route="mean8_sd7")
    meta = r / "Output_model_Diff_ShallowUncond_BridgeCalibratedFinal/meta"
    meta.mkdir(parents=True)
    (meta / "run_result.json").write_text(
        json.dumps(
            dict(
                model_type="bridge",
                M1_base_generator=str(r / "g.h5"),
                common_adapter=str(common / "a.h5"),
                selected_checkpoint=str(r / "b.h5"),
                latent_normalization=str(r / "norm.npz"),
                timesteps=200,
                bridge_sample_steps=50,
                bridge_max_var=1.0021991618853576,
            )
        )
    )


def run(root):
    r = root / "arrays"
    subprocess.run([sys.executable, __file__, "--fixtures", str(r)], check=True)
    for model, n in [("M0", 2), ("M1", 4), ("M2", 4), ("M3", 6), ("Oracle", 4)]:
        cmd = [
            sys.executable,
            str(Path(__file__).with_name("infer.py")),
            str(r),
            model,
            "--predictor",
            str(r / f"{n}.h5"),
            "--out",
            str(r / model),
        ]
        if model in ["M1", "M2", "M3"]:
            cmd += ["--maps"]
        if model == "M1":
            cmd += ["--generator", str(r / "g.h5")]
        if model == "M3":
            cmd += ["--scale", str(r / "scale.npz")]
        subprocess.run(cmd, check=True)
        p = pd.read_csv(r / model / "predictions.csv")
        assert len(p) == 1 and p.probability.between(0, 1).all()
        print("PASS", model, flush=True)

    with np.load(r / "M3/maps_00_000000.npz") as b:
        assert set(b.files) == {"mean", "sd", "latent_sd"}
        assert b["mean"].shape == b["sd"].shape == (1, 128, 96, 112, 2)
        assert np.isfinite(b["mean"]).all() and (b["sd"] >= 0).all() and b["sd"].max() > 0
    from infer import moments, compose

    raw = np.arange(8 * 12, dtype=np.float32).reshape(8, 1, 2, 3, 2)
    mean, sd = moments(iter(raw))
    np.testing.assert_allclose(mean, raw.mean(axis=0))
    np.testing.assert_allclose(sd, raw.std(axis=0, ddof=1))
    x = np.zeros_like(mean)
    v = compose("M3", x, dict(mean=mean, sd=sd, reference=x), [2, 3])
    np.testing.assert_allclose(v, np.concatenate([x, mean, sd * [2, 3]], axis=-1))
    print("PASS eight-draw sample statistics and six-channel M3 composition")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--networks", action="store_true")
    parser.add_argument("--fixtures", type=Path, help=argparse.SUPPRESS)
    parser.add_argument(
        "--demo", type=Path, help="Prepare a new local directory with synthetic arrays and random networks"
    )
    args = parser.parse_args()
    if args.demo:
        root = args.demo.resolve()
        root.mkdir(parents=True, exist_ok=False)
        data(root)
        models(root / "arrays")
        print("Created random weights for software testing only.")
    elif args.fixtures:
        models(args.fixtures)
    else:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data(root)
            if args.networks:
                run(root)
