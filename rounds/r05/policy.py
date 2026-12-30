import math
import numpy as np


def policy(obs, step):
    # Timing, swing, knee lift, ankle wave and balance gains.
    (w, h, a, b, k, c, f, g, j, l, q, r, s, t, u, v) = [0.089, 0.1226, 0.2008, -0.4698, 0.5338, -0.0949, 0.7379, 0.1839, 0.1264, 1.5392, 0.7394, -0.0011, 0.2251, 5.2433, 0.5101, -0.2044]
    y, dx, dy = obs[1], obs[8], obs[10]
    sn = math.sin(step * w)
    cs = math.cos(step * w)
    hip = b - q*y - r*dy + s*dx
    foot = j - t*y - u*dx + v*dy
    swing = h*sn + a*cs
    lift = k*cs + c*sn
    ankle = f*cs + g*sn
    action = []
    for offset, sign in [(0, 1), (3, -1)]:
        thigh, knee, heel = obs[2+offset:5+offset]
        dh, dk, df = obs[11+offset:14+offset]
        action.extend([
            hip + sign*swing - 4*thigh - .25*dh,
            -max(sign*lift, 0) - 4*knee - .18*dk,
            foot + sign*ankle - l*heel - .08*df,
        ])
    return np.clip(action, -1, 1)
