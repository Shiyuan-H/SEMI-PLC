import numpy as np


def sigmoid_rampup(current, rampup_length):
    """Sigmoid rampup from 0 to 1"""
    if current >= rampup_length:
        return 1.0
    else:
        phase = current / rampup_length
        return float(1 / (1 + np.exp(-10.0 * (phase - 0.5))))  # ?? steepness ???


def sigmoid_rampdown(current, rampdown_length):
    """Sigmoid rampdown from 1 to 0"""
    if current >= rampdown_length:
        return 0.0
    else:
        phase = current / rampdown_length
        return float(1 / (1 + np.exp(10.0 * (phase - 0.5))))  # ?? steepness ???
