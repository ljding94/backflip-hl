import math
import numpy as np


def policy(obs, step):
    height, pitch = obs[:2]
    speed, rise, spin = obs[8:11]
    phase = 0.105 * step
    s, c = math.sin(phase), math.cos(phase)

    # Both legs respond to torso motion.
    low = 1.2 - height
    hip = 0.568 - 3.253*pitch - 0.064*spin + 0.411*speed
    hip += 0.041*low - 0.551*rise
    foot = 2.526 - 2.006*pitch - 0.358*speed + 0.087*spin
    foot += -2.978*low + 0.475*rise
    extend = -0.227*low - 0.01*rise

    def leg(i, side):
        thigh, knee, ankle = obs[2+i:5+i]
        dh, dk, da = obs[11+i:14+i]
        # Opposite phases with flexion only on the lifting knee.
        swing = side * (0.3*s + 0.289*c)
        lift = side * (0.319*s - 1.354*c)
        push = side * (-0.037*s + 1.469*c)
        return [
            hip + swing - 2*thigh - 0.065*dh,
            extend - max(lift, 0) - 2*knee - 0.045*dk,
            foot + push + 0.351*ankle - 0.015*da,
        ]

    return np.clip(leg(0, 1) + leg(3, -1), -1, 1)
