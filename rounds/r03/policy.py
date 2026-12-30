import math
import numpy as np


def policy(obs, step):
    phase = step * .09
    action = []
    for leg in (0, 3):
        swing = math.sin(phase)
        lift = math.cos(phase)
        hip, knee, foot = obs[2+leg:5+leg]
        dh, dk, df = obs[11+leg:14+leg]
        action.extend([
            4 * (.18*swing - hip) - .25*dh - 1.5*obs[1] - .2*obs[10],
            4 * (-.35*max(lift, 0) - knee) - .18*dk,
            2 * (.2*lift - foot) - .08*df - obs[1] - .2*obs[8],
        ])
        phase += math.pi
    return np.clip(action, -1, 1)
