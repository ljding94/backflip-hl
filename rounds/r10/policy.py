import math
import numpy as np


def policy(obs, step):
    height, pitch = obs[:2]
    speed, rise, spin = obs[8:11]
    phase = 0.1036 * step
    s, c = math.sin(phase), math.cos(phase)

    # Both legs respond to torso motion.
    low = 1.2 - height
    hip = 0.053 - 2.3382*pitch - 0.0386*spin + 0.4106*speed
    hip += -0.2278*low - 0.0434*rise
    foot = 0.9226 - 1.8693*pitch - 0.2266*speed + 0.0768*spin
    foot += -0.4882*low + 0.0469*rise
    extend = -0.0134*low - 0.11*rise

    def leg(i, side):
        thigh, knee, ankle = obs[2+i:5+i]
        dh, dk, da = obs[11+i:14+i]
        # Opposite phases with flexion only on the lifting knee.
        swing = side * (0.41*s + 0.9709*c)
        lift = side * (0.7083*s - 1.3574*c)
        push = side * (0.3232*s + 0.8951*c)
        return [
            hip + swing - 2*thigh - 0.065*dh,
            extend - max(lift, 0) - 2*knee - 0.045*dk,
            foot + push - 0.6754*ankle - 0.015*da,
        ]

    return np.clip(leg(0, 1) + leg(3, -1), -1, 1)
