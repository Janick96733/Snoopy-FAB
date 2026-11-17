"""
env_obs - observation builder that hands the env itself to the policy.

FAB calls policy.act_many(handles, observations) and never passes the env. Snoopy plans on the whole
network, so every agent's observation is the same reference to the env (no copy, no cost).
"""

from flatland.core.env_observation_builder import ObservationBuilder


class EnvObservationBuilder(ObservationBuilder):
    def reset(self):
        pass

    def get(self, handle: int = 0):
        return self.env
