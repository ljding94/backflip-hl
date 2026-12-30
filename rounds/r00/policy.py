from random import Random


def policy(obs, step):
    rng = Random(step)
    return [rng.uniform(-1, 1) for _ in range(3)]
