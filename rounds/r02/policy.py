# Hip, knee and ankle torques in twentieths, held for five steps each.
PULSES = (
    (10, -20, 20), (3, 20, -8), (20, 20, -14),
    (20, 12, -2), (20, 20, -20), (3, -20, -15),
    (-20, -20, -20), (-20, -20, -20), (-18, -20, -20),
    (-3, -20, 13), (-20, -13, 20), (-20, -20, 20),
    (-20, -20, 20), (-14, -20, 5), (20, -20, 13),
    (1, 20, -2), (20, 20, 20), (-3, 20, 20),
    (20, 4, 16), (20, -20, -16), (20, -20, 4),
    (11, 11, 20), (11, 1, 0),
)


def policy(obs, step):
    # Allow the stance to settle between jumps.
    cycle, phase = divmod(step + 230, 320)
    if phase < 5 * len(PULSES) and cycle:
        return [value / 20 for value in PULSES[phase // 5]]

    # Brace the leg and damp horizontal motion through the ankle.
    tilt = obs[1] + cycle * 6.2831853
    ankle = -tilt - obs[5] / 4
    return [.2, .2, max(-1, min(1, ankle))]
