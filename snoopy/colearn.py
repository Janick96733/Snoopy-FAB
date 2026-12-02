"""
colearn - "Learn my style" in the demo GUI: Snoopy adapts to a dispatcher during a session (RQ2 Study 2,
option 5, D69). No oracle; the same inference as tools/evaluate_rq2_style.py.

Predict, then observe (prequential): before each choice of the dispatcher,
  Snoopy A = the style model with theta = 0 (Snoopy unchanged) and
  Snoopy B = the style model with the theta inferred from the dispatcher's earlier decisions
predict the choice; after it, both are scored. The running agreement of A and B is the demo's evidence
that Snoopy learned something (B above A), measured only on decisions not yet used for fitting.
After the choice, theta is refitted (style_inference.infer_theta on all, or the last WINDOW, decisions).

profile()      theta per style term (what Snoopy thinks matters to this dispatcher)
kpi_cost()     KPI cost under the goal of Snoopy with the inferred theta vs theta = 0 on KPI_SEEDS test
               scenarios (plan only): the price of the dispatcher's style
fast_forward() a simulated dispatcher (snoopy/simdispatcher.py archetype) makes n decisions on simhuman
               scenarios through the same predict / observe loop
sim_choose()   the choice of a simulated dispatcher in a given decision (GUI: it decides on the map, live run)
"""

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np

from snoopy import config as C
from snoopy.style import N_TERMS, STYLE_TERMS

# ---------------- toggles ----------------
WINDOW = None                 # None = fit on all decisions; N = only the last N (follows a change of behaviour)
REFIT_EVERY = 1               # live decisions between refits
FF_REFIT_EVERY = 10           # fast-forward: decisions between refits (refitting every time is slow)
KPI_SEEDS = 5                 # test scenarios for the KPI cost of the style
# -----------------------------------------

LABELS = {"reroute": "rerouting", "extra_minutes": "extra minutes", "class_minutes": "minutes x train class",
          "passenger_minutes": "passenger minutes", "connection_broken": "breaking a connection",
          "late_train_minutes": "delaying a late train", "freight_minutes": "delaying freight",
          "fcfs_when_busy": "first come first served when busy"}


@dataclass
class Prediction:
    a: int                      # Snoopy A (theta = 0)
    b: int                      # Snoopy B (inferred theta)
    probs_a: np.ndarray
    probs_b: np.ndarray


class LearningSession:
    def __init__(self, style_model_path: str, goal_w=None, seed: int = 0):
        from snoopy.advisor import Advisor
        self.adv = Advisor(style_model_path, name="Snoopy (style)")
        if not self.adv.style:
            raise ValueError(f"{style_model_path} is not a style model (input {self.adv.policy.obs_variant})")
        self.w = np.asarray(C.GOAL_PRESETS["balanced"] if goal_w is None else goal_w, dtype=float)
        self.seed = seed
        self.theta = np.zeros(N_TERMS)
        self.tau = 1.0
        self.obs: List[np.ndarray] = []
        self.masks: List[np.ndarray] = []
        self.choices: List[int] = []
        self.hits_a: List[bool] = []
        self.hits_b: List[bool] = []
        self.history: List[np.ndarray] = []           # theta after each refit (for the GUI)
        self._sim = {}                                # archetype -> (person, rng) for sim_choose (kept per session)

    def __len__(self):
        return len(self.choices)

    def set_goal(self, w):
        self.w = np.asarray(w, dtype=float)

    # ── predict, observe, refit ───────────────────────────────────────────
    def predict(self, env, mask=None) -> Prediction:
        mask = env.action_masks() if mask is None else np.asarray(mask, dtype=bool)
        o = self.adv.obs(env, self.w, np.zeros(N_TERMS))
        pa = self.adv.probs(o, mask)
        pb = self.adv.probs(self._with_theta(o), mask)
        return Prediction(int(np.argmax(pa)), int(np.argmax(pb)), pa, pb)

    def observe(self, env, choice: int, mask=None, pred: Optional[Prediction] = None, refit: bool = True) -> Dict:
        """Record the dispatcher's choice (pred: the prediction made BEFORE the choice; made now if None)."""
        mask = env.action_masks() if mask is None else np.asarray(mask, dtype=bool)
        if not mask[choice]:
            raise ValueError(f"choice {choice} is not allowed")
        pred = pred or self.predict(env, mask)
        self.obs.append(self.adv.obs(env, self.w, np.zeros(N_TERMS)))
        self.masks.append(mask.copy())
        self.choices.append(int(choice))
        self.hits_a.append(pred.a == choice)
        self.hits_b.append(pred.b == choice)
        if refit and len(self) % REFIT_EVERY == 0:
            self.refit()
        return dict(a=pred.a, b=pred.b, hit_a=pred.a == choice, hit_b=pred.b == choice)

    def refit(self):
        from snoopy.style_inference import infer_theta
        if not self.choices:
            return
        sl = slice(-WINDOW, None) if WINDOW else slice(None)
        r = infer_theta(self.adv.policy.model, np.stack(self.obs[sl]), np.stack(self.masks[sl]),
                        np.asarray(self.choices[sl]), seed=self.seed, test=False)   # demo: no style test (D86)
        self.theta, self.tau = np.asarray(r["theta"], dtype=float), r["tau"]
        self.history.append(self.theta.copy())

    def _with_theta(self, o: np.ndarray) -> np.ndarray:
        from snoopy.style_inference import with_theta
        return with_theta(o[None], self.theta)[0]

    # ── what the GUI shows ────────────────────────────────────────────────
    def agreement(self) -> Dict[str, float]:
        n = max(len(self), 1)
        return dict(a=sum(self.hits_a) / n, b=sum(self.hits_b) / n, n=len(self))

    def curve(self, window: int = 0):
        """Running agreement of A and B after each decision (window > 0: over the last `window` decisions)."""
        out = []
        for i in range(1, len(self) + 1):
            lo = max(0, i - window) if window else 0
            out.append((float(np.mean(self.hits_a[lo:i])), float(np.mean(self.hits_b[lo:i]))))
        return out

    def profile(self):
        """[(label, theta value)] in STYLE_TERMS order (negative = avoids, positive = prefers)."""
        return [(LABELS[t], float(v)) for t, v in zip(STYLE_TERMS, self.theta)]

    def kpi_cost(self, n_seeds: int = KPI_SEEDS, env=None) -> Dict[str, float]:
        """Mean KPI cost under the goal of Snoopy with theta = 0 and with the inferred theta (plan only)."""
        from snoopy.env import SnoopyEnv
        from snoopy.metrics import METRIC_NAMES
        env = env or SnoopyEnv(split="test", obs_variant="style")
        lo = C.SEED_SPLITS["test"][0]
        out = {}
        for name, th in (("theta0", np.zeros(N_TERMS)), ("style", self.theta)):
            costs = []
            for s in range(lo, lo + n_seeds):
                env.reset(options={"scenario_seed": s, "goal": list(self.w), "theta": list(th)})
                done = False
                while not done:
                    a = int(np.argmax(self.adv.probs(self.adv.obs(env, self.w, th), env.action_masks())))
                    _, _, t, u, info = env.step(a)
                    done = t or u
                m = np.asarray([info["final_metrics"][k] for k in METRIC_NAMES]) / np.asarray(C.METRIC_SCALES)
                fail = info["unsolvable"] + info["truncated"] + info["invalid_action"]
                costs.append(float(m @ self.w + C.UNSOLVABLE_PENALTY * fail))
            out[name] = float(np.mean(costs))
        return out

    # ── simulated dispatcher ──────────────────────────────────────────────
    def sim_choose(self, env, mask, archetype: str, seed: int = 0) -> int:
        """The choice of a simulated dispatcher of `archetype` in env's current decision (a SnoopyEnv, e.g. the
        live plan engine). mask: the options it may take (e.g. those still open); the others are invisible to
        its rule. One person per archetype is kept for the session, so its parameters stay the same."""
        from snoopy import simdispatcher as SD
        from snoopy import style as ST
        if archetype not in SD.ARCHETYPES:
            raise ValueError(f"{archetype}: one of {SD.ARCHETYPES}")
        if archetype not in self._sim:
            self._sim[archetype] = (SD.make_population({archetype: 1}, seed=seed)[0],
                                    np.random.default_rng(20_000 + seed))
        person, rng = self._sim[archetype]
        mask = np.asarray(mask, dtype=bool)
        ctx = env.ctx
        facts = [f if mask[k] else None for k, f in enumerate(ST.option_facts(ctx, env.table))]
        busy = facts[int(np.flatnonzero(mask)[0])].busy
        return int(SD.choose(person, facts, mask, ctx.time_of_day, busy, rng))

    def fast_forward(self, archetype: str, n: int, env=None, seed: int = 0,
                     progress: Callable[[int, int], bool] = None) -> int:
        """A simulated dispatcher of `archetype` makes n decisions (simhuman scenarios), each through
        predict / observe. progress(i, n) is called after each decision; returning False stops early.
        Returns the number of decisions made."""
        from snoopy import simdispatcher as SD
        from snoopy import style as ST
        from snoopy.env import SnoopyEnv
        if archetype not in SD.ARCHETYPES:
            raise ValueError(f"{archetype}: one of {SD.ARCHETYPES}")
        person = SD.make_population({archetype: 1}, seed=seed)[0]
        env = env or SnoopyEnv(split="simhuman", obs_variant="style", scenario_kind=person.scenario_kind)
        rng = np.random.default_rng(10_000 + seed)
        done_n = 0
        for s in SD.person_seeds(person.pid + 1000 * seed):
            if done_n >= n:
                break
            env.reset(options={"scenario_seed": int(s), "goal": list(self.w)})
            done = False
            while not done and done_n < n:
                mask, ctx = env.action_masks(), env.ctx
                facts = ST.option_facts(ctx, env.table)
                a = SD.choose(person, facts, mask, ctx.time_of_day, facts[int(np.flatnonzero(mask)[0])].busy, rng)
                pred = self.predict(env, mask)
                self.observe(env, a, mask, pred, refit=False)
                done_n += 1
                if done_n % FF_REFIT_EVERY == 0 or done_n == n:
                    self.refit()
                if progress is not None and progress(done_n, n) is False:
                    self.refit()
                    return done_n
                _, _, t, u, _ = env.step(a)
                done = t or u
        return done_n
