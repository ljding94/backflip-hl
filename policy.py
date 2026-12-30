import math
import numpy as np


def policy(obs, step):
    pitch, speed, spin = obs[1], obs[8], obs[10]
    phase = 0.107648 * step
    s, c = math.sin(phase), math.cos(phase)

    # Both legs correct the same torso motion.
    hip = 0.060525 - 2.159559*pitch - 0.053652*spin + 0.433342*speed
    foot = 0.780752 - 2.391565*pitch - 0.215317*speed + 0.074147*spin

    def leg(i, side):
        thigh, knee, ankle = obs[2+i:5+i]
        dh, dk, da = obs[11+i:14+i]
        # Opposite phases. Only the lifting knee gets a flexion pulse.
        swing = side * (0.300924*s + 1.006774*c)
        lift = side * (0.632901*s - 1.371861*c)
        push = side * (0.226947*s + 0.879852*c)
        return [
            hip + swing - 2*thigh - 0.065*dh,
            -max(lift, 0) - 2*knee - 0.045*dk,
            foot + push - 0.661352*ankle - 0.015*da,
        ]

    return np.clip(leg(0, 1) + leg(3, -1), -1, 1)
