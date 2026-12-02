"""
ppo_policy - a trained MaskablePPO model behind the common Policy interface, so evaluation,
probes and the GUI treat Snoopy exactly like a rule.

    pol = SnoopyPolicy("runs/<run>/best_model.zip")
    a = pol.act(obs, mask, ctx, env)        # deterministic, only valid actions
    a = pol.act_env(env, w=None, theta=None)  # builds the input this model needs from env's decision
    A = pol.act_batch(O, M)                 # many observations at once (probes)

Compatibility (D69): every model knows its input variant (model_meta.json "obs_variant", else
derived from the input size). When the env's observation has another variant (e.g. an RQ1 model in a
style env, or the style model in the RQ1 env), act() rebuilds the right input from the env's current
decision, so any model can be used in any SnoopyEnv. theta (style models) defaults to self.theta
(zeros = no personal style); other models ignore it.
"""

import dataclasses
import json
import os

import numpy as np

from snoopy.obs_builder import OBS_SIZE, GOAL_SLICE, build_obs
from snoopy.policies import Policy


class SnoopyPolicy(Policy):
    uses_goal = True
    competitor = True

    def __init__(self, path: str, name: str = "Snoopy", device: str = "cpu", theta=None):
        from sb3_contrib import MaskablePPO
        self.path = path
        self.name = name
        self.model = MaskablePPO.load(path, device=device)
        meta = os.path.join(os.path.dirname(path), "model_meta.json")
        self.meta = json.load(open(meta, encoding="utf-8")) if os.path.exists(meta) else {}
        n = self.obs_size
        self.obs_variant = self.meta.get("obs_variant") or next(v for v, k in OBS_SIZE.items() if k == n)
        if OBS_SIZE[self.obs_variant] != n:
            raise ValueError(f"model input size {n} does not match variant {self.obs_variant}")
        self.theta = None if theta is None else np.asarray(theta, dtype=float)

    @property
    def obs_size(self) -> int:
        return int(self.model.observation_space.shape[0])

    def obs_for(self, env, w=None, theta=None) -> np.ndarray:
        """This model's input for env's current decision, with goal w (default env's goal) and theta."""
        ctx = env.ctx
        if w is not None:
            ctx = dataclasses.replace(ctx, goal_w=np.asarray(w, dtype=np.float32))
        th = theta if theta is not None else self.theta
        if th is None and getattr(env, "obs_variant", None) == "style":
            th = env.theta
        return build_obs(self.obs_variant, ctx, env.table, th)

    def act(self, obs, mask, ctx=None, env=None) -> int:
        if env is not None and (getattr(env, "obs_variant", None) != self.obs_variant or self.theta is not None):
            obs = self.obs_for(env)
        a, _ = self.model.predict(np.asarray(obs, dtype=np.float32), deterministic=True,
                                  action_masks=np.asarray(mask, dtype=bool))
        return int(a)

    def act_env(self, env, w=None, theta=None) -> int:
        a, _ = self.model.predict(self.obs_for(env, w, theta), deterministic=True, action_masks=env.action_masks())
        return int(a)

    def act_batch(self, obs, masks) -> np.ndarray:
        a, _ = self.model.predict(np.asarray(obs, dtype=np.float32), deterministic=True,
                                  action_masks=np.asarray(masks, dtype=bool))
        return np.asarray(a, dtype=int)

    def probs_batch(self, obs, masks) -> np.ndarray:
        """Policy probabilities over the 4 actions (0 for masked ones), one row per observation."""
        import torch as th
        obs = np.atleast_2d(np.asarray(obs, dtype=np.float32))
        masks = np.atleast_2d(np.asarray(masks, dtype=bool))
        with th.no_grad():
            logits = self.model.policy.get_distribution(th.as_tensor(obs)).distribution.logits.numpy()
        z = np.where(masks, logits, -np.inf)
        z = np.exp(z - z.max(axis=1, keepdims=True))
        return z / z.sum(axis=1, keepdims=True)

    @staticmethod
    def set_goal(obs: np.ndarray, w) -> np.ndarray:
        """Copy of observation(s) with the KPI goal weights replaced (any variant)."""
        o = np.array(obs, dtype=np.float32, copy=True)
        o[..., GOAL_SLICE] = np.asarray(w, dtype=np.float32)
        return o
