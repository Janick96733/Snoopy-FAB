"""
wrappers - training-only wrappers around SnoopyEnv.

GoalRewardNorm (D61): divides each reward by the running standard deviation of the episode
return of the episode's goal, so no goal dominates the policy gradient because its rewards
happen to be larger or more spread out. Within one goal this is a positive constant factor,
so the best actions for that goal do not change. The scale of an episode is fixed when it
starts; statistics are updated when it ends. Rewards in `info` (episode_reward) stay unscaled.
"""

import math

import gymnasium as gym

# ---------------- toggles ----------------
MIN_EPISODES = 50          # per goal; scale 1.0 until this many episodes were seen
MIN_STD = 0.05             # floor for the scale
# -----------------------------------------


class GoalRewardNorm(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.stats = {}            # goal -> [n, mean, M2] of the unscaled episode return
        self._goal, self._ret, self._scale = None, 0.0, 1.0

    def _key(self, info):
        g = info.get("goal")
        return g if g in ("delay", "passenger", "punctuality", "balanced") else "custom"

    def scale(self, key) -> float:
        n, _, m2 = self.stats.get(key, (0, 0.0, 0.0))
        if n < MIN_EPISODES:
            return 1.0
        return max(math.sqrt(m2 / (n - 1)), MIN_STD)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._goal, self._ret = self._key(info), 0.0
        self._scale = self.scale(self._goal)
        return obs, info

    def step(self, action):
        obs, r, terminated, truncated, info = self.env.step(action)
        self._ret += r
        if terminated or truncated:
            n, mean, m2 = self.stats.get(self._goal, (0, 0.0, 0.0))
            n += 1
            d = self._ret - mean
            mean += d / n
            m2 += d * (self._ret - mean)
            self.stats[self._goal] = [n, mean, m2]
            info = dict(info, reward_scale=self._scale)
        return obs, r / self._scale, terminated, truncated, info

    def action_masks(self):
        return self.env.action_masks()
