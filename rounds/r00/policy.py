import numpy as np

rng = np.random.default_rng(42)


def policy(obs, step):
    return rng.uniform(-1, 1, 6)
