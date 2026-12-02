"""
advisor - Snoopy's recommendation for the current decision of a SnoopyEnv (demo GUI, D69).

    adv = Advisor("runs/<run>/best_model.zip")        # RQ1 model (goal w) or the RQ2 style model (+ theta)
    rec = adv.recommend(env, mask, w=None, theta=None) # Recommendation(action, probs)

The input is built from the env's decision exactly as in training (SnoopyPolicy.obs_for), so
recommend(...).action equals the policy's deterministic action in the env. mask restricts the options
(e.g. to those still open in a live run); probs are the policy's probabilities over the allowed options.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Recommendation:
    action: int
    probs: np.ndarray          # 4 values, 0 for options not allowed


class Advisor:
    def __init__(self, path: str, name: str = "Snoopy"):
        from snoopy.ppo_policy import SnoopyPolicy
        self.policy = SnoopyPolicy(path, name=name)
        self.path = path

    @property
    def style(self) -> bool:
        return self.policy.obs_variant == "style"

    def obs(self, env, w=None, theta=None) -> np.ndarray:
        th = theta if theta is not None else (np.zeros(8) if self.style else None)
        return self.policy.obs_for(env, w, th)

    def probs(self, obs: np.ndarray, mask) -> np.ndarray:
        import torch as th
        mask = np.asarray(mask, dtype=bool)
        with th.no_grad():
            logits = self.policy.model.policy.get_distribution(
                th.as_tensor(np.asarray(obs, dtype=np.float32)[None])).distribution.logits.numpy()[0]
        z = np.where(mask, logits, -np.inf)
        z = np.exp(z - z[mask].max())
        return z / z.sum()

    def recommend(self, env, mask=None, w=None, theta=None) -> Recommendation:
        mask = env.action_masks() if mask is None else np.asarray(mask, dtype=bool)
        p = self.probs(self.obs(env, w, theta), mask)
        return Recommendation(int(np.argmax(p)), p)
