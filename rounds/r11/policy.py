import math
import numpy as np


def policy(obs, step):
    height, pitch = obs[:2]
    speed, rise, spin = obs[8:11]
    phase = 0.1039 * step
    s, c = math.sin(phase), math.cos(phase)

    # Both legs respond to torso motion.
    low = 1.2 - height
    hip = 0.3603 - 2.8683*pitch - 0.0585*spin + 0.4138*speed
    hip += 0.2476*low - 0.3509*rise
    foot = 1.5196 - 1.8529*pitch - 0.2353*speed + 0.0522*spin
    foot += -1.6098*low + 0.3102*rise
    extend = 0.9876*low - 0.2381*rise

    def leg(i, side):
        thigh, knee, ankle = obs[2+i:5+i]
        dh, dk, da = obs[11+i:14+i]
        # Opposite phases with flexion only on the lifting knee.
        swing = side * (0.3395*s + 0.5576*c)
        lift = side * (0.4538*s - 1.3329*c)
        push = side * (0.3063*s + 1.013*c)
        return [
            hip + swing - 2*thigh - 0.065*dh,
            extend - max(lift, 0) - 2*knee - 0.045*dk,
            foot + push - 0.1736*ankle - 0.015*da,
        ]

    return np.clip(leg(0, 1) + leg(3, -1), -1, 1)
