# Hip, knee and ankle torques in twentieths, held for five steps each.
PULSES = (
    (20, 2, -14), (20, 20, -20), (20, -20, -20),
    (-20, -20, -20), (-20, -20, -20), (-20, -20, -20),
    (-10, -20, 20), (-13, -13, 20), (-20, -18, 20),
    (-20, -20, 20), (20, -20, 1), (20, -20, 15),
    (-20, 20, -9), (20, 20, 20), (20, 20, 12),
    (20, -20, 3), (2, -20, -20), (20, -20, 0),
    (20, 17, 20), (13, -6, -16),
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
