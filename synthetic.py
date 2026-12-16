"""Generate five paired, purely mathematical tissue phantoms with no source imaging."""

from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib


def generate(root):
    root.mkdir(parents=True, exist_ok=False)
    x, y, z = np.ogrid[-60:61, -72:73, -60:61]
    records = []
    for i, part in enumerate(["Training", "Training", "Validating", "Validating", "Testing"]):
        age = 60 + 3 * i
        years = 1 + i % 3
        names = []
        for visit in range(2):
            name = f"volume{2*i+visit:02d}"
            names.append(name)
            path = root / name
            path.mkdir()
            loss = visit * (0.01 + 0.018 * (i % 2)) * years
            d = np.sqrt((x / (45 + i)) ** 2 + ((y - 4) / (57 - i)) ** 2 + ((z + 2) / 45) ** 2)
            edge = 0.94 - loss + 0.027 * np.cos(0.34 * x) * np.sin(0.3 * y) * np.cos(0.4 * z)
            core = np.clip((edge - d) * 30 + 0.5, 0, 1)
            vent = np.clip(
                (0.24 + loss - np.sqrt(((abs(x) - 7) / 23) ** 2 + ((y - 4) / 60) ** 2 + (z / 32) ** 2)) * 35 + 0.5, 0, 1
            )
            wm = np.clip((edge - 0.145 - d) * 26 + 0.5, 0, 1) * (1 - vent)
            gm = np.maximum(core - wm - vent, 0)
            csf = np.maximum(np.clip((1 - d) * 35 + 0.5, 0, 1) - core, 0) + vent
            for key, v in zip(("GM", "WM", "CSF"), (gm, wm, csf)):
                img = nib.Nifti1Image(np.rint(v * 255).astype(np.uint8), np.diag([1.5, 1.5, 1.5, 1.0]))
                img.header.set_slope_inter(1 / 255, 0)
                nib.save(img, path / f"vbm_{key}.nii.gz")
        icv = 1400000 + 20000 * i
        records.append(
            [part, 0, *names, age, age + years, i % 2, i % 3, 0, 1 if i % 2 else 0, icv, icv + 1000, 1 + i % 3]
        )
    fields = "Partition Split_Index X Y AGE_X AGE_Y GENDER APOE CDR_X CDR_Y ICV_X ICV_Y RACE".split()
    pd.DataFrame(records, columns=fields).to_csv(root / "pairs.csv", index=False)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    generate(p.parse_args().out)
