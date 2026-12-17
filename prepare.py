# Author: Yi-Tien Li
# Revised: 2026-12-17
# https://hub.tmu.edu.tw/en/persons/yi-tien-li/
# Copyright (c) 2026. All rights reserved. See RIGHTS.md for applicable rights and terms.

"""Construct training arrays from explicitly authorized visit pairs."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib

STANDARD = 1494388.967
FIELDS = "AGE_X AGE_Y GENDER APOE CDR_X CDR_Y ICV_X ICV_Y RACE".split()
KEYS = "Partition Split_Index Group X Y".split()
SHAPE = (145, 121, 121, 3)


def validate(df):
    if df.empty or df[KEYS + FIELDS].isna().any().any():
        raise ValueError("Incomplete pair metadata")
    if not df.Partition.isin(["Training", "Validating", "Testing"]).all():
        raise ValueError("Invalid dataset")
    if df.groupby("Group").Partition.nunique().max() > 1:
        raise ValueError("Participant overlap")
    if df.duplicated(["X", "Y"]).any() or (df.X == df.Y).any():
        raise ValueError("Duplicate pair or same visit")
    if not np.isfinite(df[FIELDS].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite metadata")
    if not df.Split_Index.isin(range(21)).all() or ((df.Partition != "Testing") & (df.Split_Index == 20)).any():
        raise ValueError("Invalid split")
    if not df.GENDER.isin([0, 1]).all() or not df.RACE.isin([1, 2, 3]).all() or not df.APOE.isin([0, 1, 2]).all():
        raise ValueError("Invalid categorical code")
    if (df.AGE_Y <= df.AGE_X).any() or (df[["ICV_X", "ICV_Y"]] <= 0).any().any():
        raise ValueError("Invalid interval or ICV")
    if not df[["CDR_X", "CDR_Y"]].isin(np.arange(0, 18.5, 0.5)).all().all():
        raise ValueError("Invalid CDR-SB")
    owners = {}
    for r in df.itertuples():
        for key in (r.X, r.Y):
            if owners.setdefault(key, r.Group) != r.Group:
                raise ValueError("Visit maps to multiple participants")


def load_visit(folder, ref):
    data = np.empty(SHAPE, np.float32)
    for i, tissue in enumerate(("GM", "WM", "CSF")):
        path = folder / f"vbm_{tissue}.nii"
        img = nib.load(path if path.exists() else str(path) + ".gz")
        if img.shape != (121, 145, 121) or not np.allclose(img.header.get_zooms(), 1.5):
            raise ValueError("Expected 1.5 mm SPM grid")
        if ref is None:
            ref = img.affine.copy()
        if not np.allclose(ref, img.affine, atol=1e-5):
            raise ValueError("Grid mismatch")
        data[..., i] = np.flip(img.get_fdata().astype(np.float32).swapaxes(0, 1), 0)
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite map")
    return data, ref


def prepare(manifest, out):
    df = pd.read_csv(manifest, dtype={"Group": str, "X": str, "Y": str})
    if "Group" not in df:
        raise ValueError("Group is required for participant-disjoint analysis")
    if "case" not in df: df["case"] = ["case-%05d" % (i+1) for i in range(len(df))]
    if df.case.duplicated().any(): raise ValueError("Duplicate case identifiers")
    df = df[["case"] + KEYS + FIELDS].copy()
    for key in ["X", "Y"]:
        df[key] = df[key].map(lambda p: str((manifest.parent / p).resolve()))
    validate(df)
    df.Split_Index = df.Split_Index.astype(int)
    out.mkdir(parents=True, exist_ok=False)
    ref = None
    df["subject"] = pd.factorize(df.Group)[0] + 1
    df['Row_Index']=df.groupby(['Partition','Split_Index'],sort=False).cumcount()
    df[['Partition','Split_Index','Row_Index','subject']+FIELDS].to_csv(out/'master_paired_summary.csv',index=False)
    for ds, q in df.groupby('Partition',sort=False):
        q[['Split_Index','Row_Index','case']].to_csv(out/(ds.lower()+'_index.csv'),index=False)
    for (ds, index), q in df.groupby(["Partition", "Split_Index"], sort=False):
        split = f"{index:02d}"
        mode = ds.lower()
        for key, sub in [("X", "current_data"), ("Y", "future_data")]:
            folder = out / sub / mode
            folder.mkdir(parents=True, exist_ok=True)
            dest = folder / f"patient_img_{mode}_{key}_{split}.npy"
            arr = np.lib.format.open_memmap(dest, mode="w+", dtype=np.float32, shape=(len(q),) + SHAPE)
            for j, (_, r) in enumerate(q.iterrows()):
                arr[j], ref = load_visit(Path(r[key]), ref)
            arr.flush()
            del arr
        np.save(out / f"patient_info_{mode}_{split}.npy", q[["subject"] + FIELDS].to_numpy(dtype=np.float64))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pairs", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    prepare(args.pairs, args.output)
