# Author: Yi-Tien Li
# Revised: 2026-12-18
# https://hub.tmu.edu.tw/en/persons/yi-tien-li/
# Copyright (c) 2026. All rights reserved. See RIGHTS.md for applicable rights and terms.

"""Anatomical slice orientation and Matplotlib-compatible square axes."""
import numpy as np


def axial_slice(volume, affine):
    """Return an axial slice in neurological RAS display coordinates."""
    import nibabel as nib
    image = nib.as_closest_canonical(nib.Nifti1Image(np.asarray(volume), np.asarray(affine)), enforce_diag=True)
    data = np.asanyarray(image.dataobj)
    return data[:, :, data.shape[2] // 2].T


def square_axes(ax):
    if hasattr(ax, "set_box_aspect"):
        ax.set_box_aspect(1)
    else:
        ratio = ax.get_data_ratio()
        if np.isfinite(ratio) and ratio > 0:
            ax.set_aspect(1.0 / ratio, adjustable="box")
