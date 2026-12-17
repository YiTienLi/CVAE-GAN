# Author: Yi-Tien Li
# Revised: 2026-12-17
# https://hub.tmu.edu.tw/en/persons/yi-tien-li/
# Copyright (c) 2026. All rights reserved. See RIGHTS.md for applicable rights and terms.

"""Point estimates for binary progression on one fixed evaluation set."""

import argparse
import json
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    balanced_accuracy_score,
    f1_score,
    recall_score,
)


def metrics(y, raw, threshold):
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Invalid validation threshold")
    if set(y) != {0, 1}:
        raise ValueError("Both binary outcome classes are required")
    for p in (raw,):
        if not np.isfinite(p).all() or np.min(p) < 0 or np.max(p) > 1:
            raise ValueError("Invalid probabilities")
    pred = np.asarray(raw) >= threshold
    return dict(
        AUPRC=average_precision_score(y, raw),
        AUROC=roc_auc_score(y, raw),
        pAUROC80=roc_auc_score(y, raw, max_fpr=0.2),
        Brier=brier_score_loss(y, raw),
        balanced_accuracy=balanced_accuracy_score(y, pred),
        F1=f1_score(y, pred),
        sensitivity=recall_score(y, pred),
        specificity=recall_score(y, pred, pos_label=0),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("predictions")
    p.add_argument("labels", help="CSV with split,row,target")
    p.add_argument("--threshold", type=float, required=True)
    args = p.parse_args()
    labels = pd.read_csv(args.labels)[["split", "row", "target"]]
    d = pd.read_csv(args.predictions).merge(
        labels, on=["split", "row"], how="outer", validate="one_to_one", indicator=True
    )
    if not d._merge.eq("both").all():
        raise ValueError("Label and prediction rows differ")
    print(json.dumps(metrics(d.target, d.probability, args.threshold), indent=2))
