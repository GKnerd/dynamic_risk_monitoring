from dataclasses import dataclass
from typing import Dict, List

import numpy as np


@dataclass(frozen=True)
class NoisyTruth:
    """
    Test bench in place of a predictor: the recorded future plus noise. Per sample and body point, one offset
    eps ~ N(0, sigma^2 I) is drawn; it grows linearly with lead time, from 0 now to eps at the end of the window.
    The recorded future lies at the centre of the samples, so this tests the monitor, not the risk.
    """
    sigma: np.ndarray       # (J,) spread of the offset at the end of the window [m]

    @classmethod
    def from_config(cls, sigma_m: Dict[str, float], body_points: List[str]) -> "NoisyTruth":
        missing = sorted(set(body_points) - set(sigma_m))
        if missing:
            raise ValueError(f"predictor.sigma_m has no value for {missing}.")
        return cls(sigma=np.array([sigma_m[name] for name in body_points], dtype=float))

    def sample(self, future, n_samples: int, rng, xp=np):
        """
        `future` (C, K, J, 3): recorded positions at lead 0 .. K-1 for C cycles. `rng` is a generator of `xp`
        (`xp.random.default_rng`). Returns (C, M, K, J, 3) in the dtype of `future`.
        """
        C, K, J, _ = future.shape
        offset = (rng.standard_normal((C, n_samples, 1, J, 3), dtype=future.dtype)
                  * xp.asarray(self.sigma, dtype=future.dtype)[:, None])
        lead   = xp.linspace(0.0, 1.0, K, dtype=future.dtype)[:, None, None]
        return future[:, None] + offset * lead
