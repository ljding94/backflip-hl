import math
import numpy as np


def policy(obs, step):
    # Timing, swing, knee lift, ankle wave and balance gains.
    (w, h, a, b, k, c, f, g, j, l, q, r, s, t, u, v) = [0.107648, 0.300924, 1.006774, 0.060525, -1.371861, 0.632901, 0.879852, 0.226947, 0.780752, 0.661352, 2.159559, 0.053652, 0.433342, 2.391565, 0.215317, 0.074147]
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
            hip + sign*swing - 2*thigh - .065*dh,
            -max(sign*lift, 0) - 2*knee - .045*dk,
            foot + sign*ankle - l*heel - .015*df,
        ])
    return np.clip(action, -1, 1)
