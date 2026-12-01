from dataclasses import dataclass
from typing import Optional

import numpy as np

from .backend import array_module, to_numpy
from .geometry import Capsules
from .predictor import NoisyTruth
from .recording import Recording
from .risk import cvar
from .ssm import SSMParameters, capsule_motion, pair_cost


@dataclass(frozen=True)
class MonitorResult:
    """
    One monitor run over a recording. Each cycle looks at the window [t, t + window_s]. The loss of one sampled
    future is its worst Z over the window, the body points and the capsules. The plan passes when CVaR <= 0.
    """
    cycles:     np.ndarray      # (N,) sample index of each cycle in the recording
    time:       np.ndarray      # (N,) [s]
    losses:     np.ndarray      # (N, M) loss of every sampled future [m], float32
    var:        np.ndarray      # (N,) VaR_alpha of the losses [m]
    cvar:       np.ndarray      # (N,) CVaR_alpha of the losses [m]
    true_loss:  np.ndarray      # (N,) loss of the recorded future [m]
    d_now:      np.ndarray      # (N,) closest surface distance at t, recorded [m]
    gap:        np.ndarray      # (N,) a gap lies inside the window
    alpha:      float
    window_s:   float


def window_length(recording: Recording, window_s: float) -> int:
    """Samples K in the window [t, t + window_s] of a cycle, both ends included."""
    return int(round(window_s / float(np.median(np.diff(recording.time))))) + 1


def run_monitor(recording: Recording, capsules: Capsules, params: SSMParameters, predictor: NoisyTruth,
                window_s: float, n_samples: int, alpha: float, device: str = "cpu", chunk: int = 4,
                seed: int = 0, cycles: Optional[np.ndarray] = None, batch: int = 250) -> MonitorResult:
    """
    Runs the monitor at every sample of the recording whose window ends inside it, or at `cycles` if given.
    `chunk` cycles are computed at once, their sampled futures `batch` at a time; memory grows with chunk * batch.
    Positions and losses are float32.
    """
    xp   = array_module(device)
    rng  = xp.random.default_rng(seed)
    k    = window_length(recording, window_s)
    if cycles is None:
        cycles = np.arange(len(recording.time) - k + 1)

    motion = [xp.asarray(array, dtype=xp.float32) for array in capsule_motion(recording, capsules)]
    human  = xp.asarray(recording.human, dtype=xp.float32)
    radii  = xp.asarray(capsules.radii, dtype=xp.float32)
    lead   = np.arange(k)

    losses, var, risk, true_loss, d_now = [], [], [], [], []
    for first in range(0, len(cycles), chunk):
        idx = xp.asarray(cycles[first:first + chunk, None] + lead)                 # (C, K)
        future = human[idx]                                                         # (C, K, J, 3)
        starts, ends, v_starts, v_ends = (array[idx] for array in motion)           # (C, K, S, 3)

        samples = predictor.sample(future, n_samples, rng, xp)                     # (C, M, K, J, 3)
        loss = []
        for i in range(0, n_samples, batch):
            z, _, _ = pair_cost(samples[:, i:i + batch], starts[:, None], ends[:, None], v_starts[:, None],
                                v_ends[:, None], radii, params)                     # (C, B, K, J, S)
            loss.append(z.max(axis=(2, 3, 4)))
        loss = xp.concatenate(loss, axis=1)                                         # (C, M)
        v, c = cvar(loss, alpha, xp)

        z_true, d_true, _ = pair_cost(future, starts, ends, v_starts, v_ends, radii, params)   # (C, K, J, S)
        for out, array in ((losses, loss), (var, v), (risk, c), (true_loss, z_true.max(axis=(1, 2, 3))),
                           (d_now, d_true[:, 0].min(axis=(1, 2)))):
            out.append(to_numpy(array))

    gap = np.array([recording.gap[i:i + k].any() for i in cycles])
    return MonitorResult(cycles    = cycles,
                         time      = recording.time[cycles],
                         losses    = np.concatenate(losses),
                         var       = np.concatenate(var),
                         cvar      = np.concatenate(risk),
                         true_loss = np.concatenate(true_loss),
                         d_now     = np.concatenate(d_now),
                         gap       = gap,
                         alpha     = alpha,
                         window_s  = window_s)
