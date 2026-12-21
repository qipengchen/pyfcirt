"""Independent subjective-state single-item equations."""

import numpy as np
from scipy.special import logsumexp


def subjective_log_probs(theta, loading, location, threshold):
    """Enumerate all 2K subjective PCM states before collapsing mirrored states."""
    free_steps = list(threshold[1:])
    steps = [0.0, *free_steps, 0.0, *[-value for value in reversed(free_steps)]]
    state_logs = [
        loading * (state * (theta - location) - sum(steps[: state + 1]))
        for state in range(len(steps))
    ]
    denominator = logsumexp(state_logs)
    return np.array(
        [
            np.logaddexp(state_logs[k], state_logs[-1 - k]) - denominator
            for k in range(len(threshold))
        ]
    )
