import numpy as np


def policy(obs, step):
    return np.clip(-3 * obs[2:8] - .12 * obs[11:], -1, 1)
