import numpy as np


def policy(obs, step):
    action = -3 * obs[2:8] - .12 * obs[11:]
    action[2::3] -= 2 * obs[1] + .4 * obs[8]
    return np.clip(action, -1, 1)
