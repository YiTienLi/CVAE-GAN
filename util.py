# Author: Yi-Tien Li
# Revised: 2026-12-17
# https://hub.tmu.edu.tw/en/persons/yi-tien-li/
# Copyright (c) 2026. All rights reserved. See RIGHTS.md for applicable rights and terms.

"""Shared cohort weighting and categorical encoding."""

import numpy as np


def sample_weight_compute(parameter, parameter_label, global_epoch, model_type, data_type, histogram_range, bin_num):
    if (
        not np.isfinite(parameter).all()
        or np.min(parameter) < histogram_range[0]
        or np.max(parameter) > histogram_range[1]
    ):
        raise ValueError(f"Invalid {parameter_label} values for weighting, expected {histogram_range}")
    h = np.histogram(parameter, range=histogram_range, bins=bin_num, density=1)
    sw_dic = (np.max(h[0]) + 0.0001) / (h[0] + 0.0001)
    if (parameter_label == "yr") | (parameter_label == "Age"):
        sw_dic = np.square(sw_dic)
    sw = sw_dic[0] * np.ones(len(parameter))
    for ii in range(len(sw_dic)):
        sw[parameter >= h[1][ii + 1]] = sw_dic[ii]
    return sw


def RACE_one_hot_encoding(patient_label_data):
    one_hot = np.array([1, 0, 0]).reshape(1, 3)
    for i in range(0, len(patient_label_data)):
        if patient_label_data[i][9] == 1:
            one_hot = np.append(one_hot, np.array([1, 0, 0]).reshape(1, 3), axis=0)
        elif patient_label_data[i][9] == 2:
            one_hot = np.append(one_hot, np.array([0, 1, 0]).reshape(1, 3), axis=0)
        elif patient_label_data[i][9] == 3:
            one_hot = np.append(one_hot, np.array([0, 0, 1]).reshape(1, 3), axis=0)
        else:
            raise Exception("[INVALID_PATIENT_INFORMATION]: Only 1 to 3 is allowed in the RACE information.")
    one_hot = np.delete(one_hot, 0, 0)
    patient_label_data = np.concatenate((patient_label_data[:, :9], one_hot), axis=1)
    return patient_label_data
