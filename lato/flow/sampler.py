# Euler sampler for rectified-flow models.
# Adapted from TRELLIS (https://github.com/microsoft/TRELLIS), MIT License.

from typing import Any, Optional

import numpy as np
import torch
from tqdm import tqdm


class FlowEulerSampler:
    """Integrate a velocity-prediction flow model from t=1 (noise) to t=0 (data).

    The model is trained with x_t = (1 - t) * x_0 + (sigma_min + (1 - sigma_min) * t) * eps
    and predicts v = eps' - x_0, so each Euler step is x_{t_prev} = x_t - (t - t_prev) * v.
    """

    def __init__(self, sigma_min: float = 1e-5):
        self.sigma_min = sigma_min

    def _inference_model(self, model, x_t, t: float, cond=None, **kwargs):
        t = torch.tensor([1000 * t] * x_t.shape[0], device=x_t.device, dtype=torch.float32)
        if cond is not None and cond.shape[0] == 1 and x_t.shape[0] > 1:
            cond = cond.repeat(x_t.shape[0], *([1] * (len(cond.shape) - 1)))
        return model(x_t, t, cond, **kwargs)

    @torch.no_grad()
    def sample(
        self,
        model,
        noise,
        cond: Optional[Any] = None,
        steps: int = 50,
        rescale_t: float = 1.0,
        verbose: bool = True,
        **kwargs,
    ):
        sample = noise
        t_seq = np.linspace(1, 0, steps + 1)
        t_seq = rescale_t * t_seq / (1 + (rescale_t - 1) * t_seq)
        for i in tqdm(range(steps), desc="Sampling", disable=not verbose):
            t, t_prev = t_seq[i], t_seq[i + 1]
            pred_v = self._inference_model(model, sample, t, cond, **kwargs)
            sample = sample - (t - t_prev) * pred_v
        return sample
