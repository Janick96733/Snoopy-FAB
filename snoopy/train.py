"""
train - Phase 4d: MaskablePPO on SnoopyEnv with periodic validation, best checkpoint and
logging to Weights & Biases + the local run folder (D53). Used by tools/train_ppo.py
(final runs, T1.4 holdout run) and tools/tune_ppo.py (short tuning trials).

Run folder runs/<date>_<name>/:
  meta.json, code/      run logger (code hash, config, package versions, code copy)
  model_meta.json       purpose, hyperparameters, seed, holdout, observation size
  progress.csv          SB3 training log (rollout reward, losses, entropy, fps, episode stats)
  val.csv               one row per validation check (cost per goal, best-rule cost, ratio)
  best_model.zip        checkpoint with the lowest validation score
  last_model.zip        checkpoint at the end
  wandb/                W&B files (offline runs: `wandb sync runs/<run>/wandb/offline-run-*`)

Training envs (D60, D61): scenarios from the cache, paired episodes (same scenario under several
goals), rewards divided per goal by GoalRewardNorm (config.REWARD_NORM).

Goal probes (D62, snoopy/goal_probes.py): at the start, decisions along the best rule's trajectories
on VAL_PROBE_SEEDS validation seeds are branched with the oracle once; every validation check then
logs val/switch_rate, val/switch_on_disagreement, val/acc_<goal>, val/acc_on_disagreement (and the
best rule's values as rule_probe_*), so goal conditioning is visible during training.

Validation (master 4d): VAL_SEEDS validation seeds x four presets, plan metrics (no Flatland,
fast), cost = w . (final metrics / scales) + penalty if unsolvable / truncated / invalid
(same units as the reward). Score = mean over goals of cost / best-rule cost on the same seeds:
1.0 = as good as the best rule (B8), lower is better. Runs in a worker pool while training waits.

Style runs (RQ2 Study 2, D69; train(theta="random") or a fixed theta vector for one person):
obs variant "style", reward = KPI reward + beta * theta . style terms. Validation runs every theta of
val_thetas (default: theta = 0 plus a fixed set of drawn thetas; one fixed theta for person runs).
total cost = KPI cost + penalty - beta * style return (reward units, lower is better).
total_gain = mean over thetas and presets of (Snoopy's total cost - best rule's total cost): negative =
better than the rule (which ignores the style). The KPI ratios per goal are reported at theta = 0
(at the person's theta for person runs). Probes add val/style_acc, style_follow, style_switch.
Score (best checkpoint) of random-theta runs = style_select_score (independent of beta): -style_follow if
every KPI ratio at theta = 0 is within STYLE_SELECT kpi_tolerance of RQ1_VAL_RATIOS, else 1 + the largest
excess (val/kpi_excess). Person runs (one fixed theta): score = total_gain.
"""

import csv
import json
import os
import sys
import time
from multiprocessing import get_context
from typing import Dict, Optional

import numpy as np

from snoopy import config as C
from snoopy.env import SnoopyEnv
from snoopy.evaluate import evaluate
from snoopy.obs_builder import OBS_SIZE
from snoopy import goal_probes
from snoopy.policies import BestRule, LateFirst
from snoopy.run_logger import RunLogger, code_hash

GOALS = list(C.GOAL_PRESETS)


# ---------------- environments ----------------

def _env_factory(split: str, holdout: Optional[str], paired_goals: int, reward_norm: Optional[str],
                 preset_prob: float, obs_variant: str = None, theta=None, style_beta: float = None,
                 style_cfg: Dict = None, disruptions=False):
    """Settings are passed in (not read from config in the worker process), so values changed at
    runtime in the main process reach the spawned environment processes too."""
    def _make():
        env = SnoopyEnv(split=split, holdout=holdout, paired_goals=paired_goals, preset_prob=preset_prob,
                        obs_variant=obs_variant, theta=theta, style_beta=style_beta, style_cfg=style_cfg,
                        disruptions=disruptions)
        if reward_norm == "per_goal":
            from snoopy.wrappers import GoalRewardNorm
            env = GoalRewardNorm(env)
        return env
    return _make


# ---------------- validation workers ----------------

_V: Dict = {}


def _val_init(holdout, obs_variant=None, style_beta=None, disruptions=False):
    import torch
    torch.set_num_threads(1)
    _V["env"] = SnoopyEnv(split="val", holdout=holdout, obs_variant=obs_variant, style_beta=style_beta,
                          disruptions=disruptions)


def _val_job(args):
    kind, path, key, seeds, goals = args[:5]
    theta = args[5] if len(args) > 5 else None
    if kind == "probe":
        return goal_probes.collect(_V["env"], seeds, LateFirst())
    if kind == "rule":
        pol = BestRule()
    else:
        if _V.get("key") != key:
            from snoopy.ppo_policy import SnoopyPolicy
            _V["pol"], _V["key"] = SnoopyPolicy(path), key
        pol = _V["pol"]
    return evaluate(_V["env"], pol, seeds, goals=goals, flatland=False, theta=theta)


def episode_cost(row) -> float:
    return row["cost"] + C.UNSOLVABLE_PENALTY * (row["unsolvable"] + row["truncated"] + row["invalid"])


def style_select_score(ratio: Dict[str, float], follow: float):
    """Checkpoint / tuning score of style runs (lower is better), independent of beta: -style_follow if every KPI
    ratio at theta = 0 is within STYLE_SELECT kpi_tolerance of RQ1_VAL_RATIOS, else 1 + the largest excess.
    Returns (score, excess)."""
    tol = C.STYLE_SELECT["kpi_tolerance"]
    excess = max(ratio[g] / C.RQ1_VAL_RATIOS[g] - 1 - tol for g in C.RQ1_VAL_RATIOS if g in ratio)
    if excess <= 0:
        return -float(follow), float(excess)
    return 1.0 + float(excess), float(excess)


def total_cost(row, beta: float) -> float:
    """KPI cost + penalty - beta * style return (style runs; equals episode_cost when there is no style)."""
    return episode_cost(row) - beta * row.get("style_return", 0.0)


class LinearSchedule:
    """Learning rate decaying linearly from start to end over training (SB3 passes progress_remaining 1 -> 0)."""

    def __init__(self, start: float, end: float):
        self.start, self.end = float(start), float(end)

    def __call__(self, progress_remaining: float) -> float:
        return self.end + (self.start - self.end) * progress_remaining


def default_val_thetas(n: int = 6, seed: int = 12345) -> Dict[str, list]:
    """theta = 0 (KPI competence) plus n thetas from the training distribution (fixed seed; never all-zero,
    independent of theta0_share, so every run is validated on the same thetas)."""
    from snoopy.style import draw_theta, N_TERMS
    rng = np.random.default_rng(seed)
    cfg = {**C.STYLE, "theta0_share": 0.0}
    out = {"theta0": [0.0] * N_TERMS}
    out.update({f"theta{i + 1}": draw_theta(rng, cfg).tolist() for i in range(n)})
    return out


def mean_costs(rows, goals=None) -> Dict[str, float]:
    return {g: float(np.mean([episode_cost(r) for r in rows if r["goal"] == g])) for g in (goals or GOALS)}


# ---------------- Weights & Biases ----------------

def _wandb_init(run_dir, name, group, config, mode):
    if mode == "disabled":
        return None
    try:
        import wandb
    except ImportError:
        print("wandb not installed: logging locally only (pip install wandb)")
        return None
    for m in ([mode, "offline"] if mode == "online" else [mode]):
        try:
            run = wandb.init(project=C.WANDB_PROJECT, entity=C.WANDB_ENTITY, name=name, group=group,
                             config=config, dir=run_dir, mode=m)
            run.define_metric("global_step")
            run.define_metric("*", step_metric="global_step")
            if m != mode:
                print(f"W&B {mode} failed, logging offline; later: wandb sync {run_dir}/wandb/offline-run-*")
            return run
        except Exception as e:  # noqa: BLE001 - no login, no network
            print(f"W&B init ({m}) failed: {e!r}")
    return None


def _wandb_writer(run):
    from stable_baselines3.common.logger import KVWriter

    class _W(KVWriter):
        def write(self, key_values, key_excluded, step=0):
            data = {k: float(v) for k, v in key_values.items()
                    if isinstance(v, (int, float, np.integer, np.floating))}
            data["global_step"] = step
            run.log(data)

        def close(self):
            pass
    return _W()


# ---------------- callback ----------------

def _make_callback(trainer):
    from stable_baselines3.common.callbacks import BaseCallback

    class ValCallback(BaseCallback):
        def __init__(self):
            super().__init__()
            self.t = trainer
            self.last_val = -10 ** 12
            self.ep = []

        def _on_training_start(self):
            self.t.validate(self.model, 0)
            self.last_val = 0

        def _on_step(self):
            for info, done in zip(self.locals["infos"], self.locals["dones"]):
                if done:
                    self.ep.append(info)
            return True

        def _on_rollout_start(self):                   # after the previous update
            if self.num_timesteps - self.last_val >= self.t.val_every:
                self.t.validate(self.model, self.num_timesteps)
                self.last_val = self.num_timesteps

        def _on_rollout_end(self):
            if not self.ep:
                return
            for k in ("unsolvable", "truncated", "invalid_action"):
                self.logger.record(f"episode/{k}_rate", float(np.mean([bool(i.get(k)) for i in self.ep])))
            self.logger.record("episode/decisions", float(np.mean([i.get("n_decisions", 0) for i in self.ep])))
            self.logger.record("episode/held_out_auto", float(np.mean([i.get("n_auto", 0) for i in self.ep])))
            for g in GOALS + ["dirichlet"]:
                rs = [i["episode_reward"] for i in self.ep if i.get("goal") == g]
                if rs:
                    self.logger.record(f"episode/reward_{g}", float(np.mean(rs)))
            self.logger.record("time/elapsed_min", (time.time() - self.t.t0) / 60)
            self.ep = []

        def _on_training_end(self):
            if self.num_timesteps > self.last_val:
                self.t.validate(self.model, self.num_timesteps)

    return ValCallback()


def _cache_status() -> str:
    from scenarios.cache import open_cache
    c = open_cache(C.SCENARIO_CACHE, C.MAP_PATH)
    if c is None:
        print(f"scenario cache {C.SCENARIO_CACHE}: missing or stale -> scenarios are built (slow); "
              f"run tools/build_scenario_cache.py", flush=True)
        return "off"
    n = c.count(C.SCENARIO_KIND, range(C.SEED_SPLITS["train"][0], C.SEED_SPLITS["train"][0] + C.TRAIN_POOL))
    c.close()
    print(f"scenario cache: {n} of {C.TRAIN_POOL} training scenarios cached", flush=True)
    return f"{n}/{C.TRAIN_POOL}"


# ---------------- trainer ----------------

class _Trainer:
    def __init__(self, run_dir, pool, val_seeds, val_every, wandb_run, probe_seeds, val_goals=None,
                 val_thetas=None, style_beta=0.0):
        self.run_dir, self.pool, self.val_every, self.wb = run_dir, pool, val_every, wandb_run
        self.goals = val_goals or {g: tuple(w) for g, w in C.GOAL_PRESETS.items()}   # name -> weights
        self.thetas, self.beta = val_thetas, style_beta                              # style runs only
        lo = C.SEED_SPLITS["val"][0]
        seeds = list(range(lo, lo + val_seeds))
        self.chunks = [seeds[i:i + 5] for i in range(0, len(seeds), 5)]
        sseeds = seeds[:C.VAL_STYLE_SEEDS]
        self.style_chunks = [sseeds[i:i + 5] for i in range(0, len(sseeds), 5)]
        self.t0 = time.time()
        self.best, self.best_step, self.history = float("inf"), None, []
        rows = self._rows("rule", None, None)
        kpi_rows = self._kpi_rows(rows)
        self.rule = mean_costs(kpi_rows, self.goals)
        self.rule_total = self._totals(rows)
        print("best-rule validation cost:", {g: round(v, 3) for g, v in self.rule.items()}, flush=True)
        self.probes, self.rule_probe = None, {}
        if probe_seeds:
            pseeds = list(range(lo, lo + probe_seeds))
            recs = [r for rs in pool.map(_val_job, [("probe", None, None, pseeds[i:i + 2], None)
                                                     for i in range(0, len(pseeds), 2)]) for r in rs]
            self.probes = goal_probes.stack(recs)
            self.rule_probe = goal_probes.metrics(self.probes["rule"], self.probes)
            print(f"goal probes: {len(recs)} decisions, oracle disagreement "
                  f"{self.rule_probe['disagreement_share']:.0%}; best rule: switch on disagreement "
                  f"{self.rule_probe['switch_on_disagreement']:.0%}, acc on disagreement "
                  f"{self.rule_probe['acc_on_disagreement']:.0%}", flush=True)

    def _rows(self, kind, path, key):
        """Validation rows; style runs: one block per theta (row["theta_name"])."""
        if not self.thetas:
            return [r for rs in self.pool.map(_val_job, [(kind, path, key, ch, self.goals) for ch in self.chunks])
                    for r in rs]
        jobs, names = [], []
        for n, th in self.thetas.items():
            chunks = self.chunks if n in ("theta0", "person") else self.style_chunks
            jobs += [(kind, path, key, ch, self.goals, th) for ch in chunks]
            names += [n] * len(chunks)
        return [dict(r, theta_name=n) for n, rs in zip(names, self.pool.map(_val_job, jobs)) for r in rs]

    def _kpi_rows(self, rows):
        """Rows for the KPI ratios: theta = 0 if validated, else the first theta (person runs)."""
        if not self.thetas:
            return rows
        name = "theta0" if "theta0" in self.thetas else next(iter(self.thetas))
        return [r for r in rows if r["theta_name"] == name]

    def _totals(self, rows):
        if not self.thetas:
            return {}
        return {(n, g): float(np.mean([total_cost(r, self.beta) for r in rows
                                       if r["theta_name"] == n and r["goal"] == g]))
                for n in self.thetas for g in self.goals}

    def validate(self, model, step):
        t = time.time()
        path = os.path.join(self.run_dir, "val_model.zip")
        model.save(path)
        rows = self._rows("snoopy", path, step)
        kpi_rows = self._kpi_rows(rows)
        cost = mean_costs(kpi_rows, self.goals)
        ratio = {g: cost[g] / self.rule[g] if self.rule[g] > 0 else float("nan") for g in self.goals}
        style = {}
        if self.thetas:
            tot = self._totals(rows)
            diff = {k: tot[k] - self.rule_total[k] for k in tot}
            score = float(np.mean(list(diff.values())))
            style = {f"style_gain_{n}": float(np.mean([diff[(n, g)] for g in self.goals])) for n in self.thetas}
            style["total_gain"] = score
        else:
            score = float(np.mean(list(ratio.values())))
        bad = float(np.mean([r["unsolvable"] or r["truncated"] or r["invalid"] for r in rows]))
        probe = {}
        if self.probes is not None:
            probe = goal_probes.metrics(goal_probes.model_actions(model, self.probes), self.probes)
            if self.thetas and "style_feat" in self.probes:
                probe.update(goal_probes.style_metrics(model, self.probes, self.thetas))
        if self.thetas and "theta0" in self.thetas and probe.get("style_follow") == probe.get("style_follow"):
            score, style["kpi_excess"] = style_select_score(ratio, probe["style_follow"])
        rec = dict(step=step, score=score, unresolved_rate=bad, val_minutes=(time.time() - t) / 60,
                   **{f"cost_{g}": cost[g] for g in self.goals}, **{f"rule_{g}": self.rule[g] for g in self.goals},
                   **{f"ratio_{g}": ratio[g] for g in self.goals}, **style,
                   **probe, **{f"rule_probe_{k}": v for k, v in self.rule_probe.items()})
        self.history.append(rec)
        new_file = not os.path.exists(os.path.join(self.run_dir, "val.csv"))
        with open(os.path.join(self.run_dir, "val.csv"), "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rec))
            if new_file:
                w.writeheader()
            w.writerow(rec)
        if score < self.best:
            self.best, self.best_step = score, step
            model.save(os.path.join(self.run_dir, "best_model.zip"))
        if self.wb is not None:
            self.wb.log({**{f"val/{k}": v for k, v in rec.items() if k != "step"}, "val/best_score": self.best,
                         "global_step": step})
        os.remove(path)
        print(f"  step {step:>8}  val score {score:.3f} (best {self.best:.3f} @ {self.best_step})  "
              + "  ".join(f"{g} {ratio[g]:.2f}" for g in GOALS)
              + (f"  mixes {np.mean([ratio[g] for g in self.goals if g not in GOALS]):.2f}"
                 if len(self.goals) > len(GOALS) else "")
              + f"  unresolved {bad:.1%}"
              + (f"  switch on disagreement {probe['switch_on_disagreement']:.0%}" if probe else "")
              + (f"  style follow {probe['style_follow']:.0%} acc {probe['style_acc']:.0%}"
                 if "style_follow" in probe else "")
              + f"  [{(time.time() - self.t0) / 60:.0f} min]", flush=True)


def train(name: str, hp: Dict = None, seed: int = 0, total_steps: int = None, holdout: Optional[str] = None,
          purpose: str = "final", group: str = None, wandb_mode: str = None, val_every: int = None,
          val_seeds: int = None, workers: int = None, probe_seeds: int = None, preset_prob: float = None,
          val_goals: Dict = None, obs_variant: str = None, theta=None, val_thetas: Dict = None,
          meta_extra: Dict = None, style: Dict = None, disruptions=None) -> Dict:
    """Train one MaskablePPO model. Returns run folder, best score and step, last score.
    preset_prob: share of episodes with a preset goal (rest Dirichlet; default config.PRESET_PROB).
    val_goals: {name: weights} scored at validation (default: the presets); the score averages them all.
    Style runs (RQ2 Study 2): theta = "random" (drawn per episode) or a fixed vector (one person);
    obs_variant defaults to "style" then; val_thetas {name: theta} (default: theta = 0 + 6 drawn thetas,
    or the fixed theta). style: overrides of config.STYLE for this run (theta0_share, beta, ...).
    Checkpoint selection of random-theta style runs: style_select_score (config.STYLE_SELECT).
    disruptions (D74): None = config.DISRUPTIONS["enabled"], True = on with config.DISRUPTIONS, False = off, or a
    dict; resolved here and passed to the training and validation envs (validation then meets the same delays)."""
    import torch
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.logger import Logger, CSVOutputFormat
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

    torch.set_num_threads(1)
    style_run = theta is not None
    hp = {**C.PPO, **(C.STYLE_PPO if style_run else {}), **(hp or {})}
    style_cfg = {**C.STYLE, **(style or {})}
    total = total_steps or C.TOTAL_STEPS
    n_envs = int(hp["n_envs"])
    n_steps = max(int(hp["rollout"]) // n_envs, 1)
    workers = workers or n_envs
    preset_prob = C.PRESET_PROB if preset_prob is None else preset_prob
    val_goals = {g: tuple(w) for g, w in (val_goals or C.GOAL_PRESETS).items()}
    obs_variant = obs_variant or ("style" if style_run else C.OBS_VARIANT)
    style_beta = style_cfg["beta"] if obs_variant == "style" else 0.0
    if style_run and isinstance(theta, str) and theta != "random":
        raise ValueError('theta: None, "random" or a vector')
    theta_cfg = theta if theta is None or isinstance(theta, str) else [float(x) for x in theta]
    if style_run and val_thetas is None:
        val_thetas = default_val_thetas() if theta == "random" else {"person": theta_cfg}
    if disruptions is None:
        disruptions = C.DISRUPTIONS["enabled"]
    disruptions = dict(C.DISRUPTIONS, enabled=True) if disruptions is True else \
        (dict(disruptions) if disruptions else False)
    extra = dict(purpose=purpose, hp=hp, seed=seed, total_steps=total, holdout=holdout, group=group)
    rl = RunLogger(name, extra=extra)
    rl.close()
    run_dir = rl.dir
    for f in ("decisions.jsonl", "episodes.jsonl"):           # not used during training
        p = os.path.join(run_dir, f)
        if os.path.exists(p) and os.path.getsize(p) == 0:
            os.remove(p)
    meta = dict(run_id=rl.run_id, purpose=purpose, hp=hp, n_steps_per_env=n_steps, seed=seed,
                total_steps=total, holdout=holdout, group=group, obs_variant=obs_variant,
                obs_size=OBS_SIZE[obs_variant], code_hash=code_hash(), goals=GOALS,
                theta=theta_cfg, style=style_cfg if obs_variant == "style" else None,
                val_thetas=val_thetas,
                val_goals={g: list(w) for g, w in val_goals.items()}, preset_prob=preset_prob, metric_scales=C.METRIC_SCALES, paired_goals=C.PAIRED_GOALS,
                reward_norm=C.REWARD_NORM, train_pool=C.TRAIN_POOL,
                scenario_cache=_cache_status(), disruptions=disruptions or None, **(meta_extra or {}))
    json.dump(meta, open(os.path.join(run_dir, "model_meta.json"), "w", encoding="utf-8"), indent=1)
    print(f"run {rl.run_id}: {purpose}, seed {seed}, {total} decisions, hp {hp}", flush=True)

    wb = _wandb_init(run_dir, rl.run_id, group, meta, wandb_mode or C.WANDB_MODE)
    factories = [_env_factory("train", holdout, C.PAIRED_GOALS, C.REWARD_NORM, preset_prob, obs_variant, theta_cfg,
                              style_beta, style_cfg, disruptions) for _ in range(n_envs)]
    venv = VecMonitor(SubprocVecEnv(factories) if n_envs > 1 else DummyVecEnv(factories))
    pool = get_context("spawn").Pool(workers, initializer=_val_init,
                                     initargs=(holdout, obs_variant, style_beta, disruptions))
    try:
        lr = LinearSchedule(hp["learning_rate"], hp["learning_rate_end"]) if hp.get("learning_rate_end") \
            else hp["learning_rate"]
        model = MaskablePPO("MlpPolicy", venv, learning_rate=lr, n_steps=n_steps,
                            batch_size=hp["batch_size"], n_epochs=hp["n_epochs"], gamma=hp["gamma"],
                            gae_lambda=hp["gae_lambda"], clip_range=hp["clip_range"], ent_coef=hp["ent_coef"],
                            policy_kwargs=dict(net_arch=list(hp["net_arch"])), seed=seed, device="cpu", verbose=0)
        outputs = [CSVOutputFormat(os.path.join(run_dir, "progress.csv"))]
        if wb is not None:
            outputs.append(_wandb_writer(wb))
        model.set_logger(Logger(run_dir, outputs))
        trainer = _Trainer(run_dir, pool, val_seeds or C.VAL_SEEDS, val_every or C.VAL_EVERY, wb,
                           C.VAL_PROBE_SEEDS if probe_seeds is None else probe_seeds, val_goals, val_thetas,
                           style_beta)
        model.learn(total, callback=_make_callback(trainer))
        model.save(os.path.join(run_dir, "last_model.zip"))
    finally:
        pool.close()
        pool.join()
        venv.close()
        if wb is not None:
            wb.finish()
    h = trainer.history
    result = dict(run_dir=run_dir, run_id=rl.run_id, best_score=trainer.best, best_step=trainer.best_step,
                  last_score=h[-1]["score"], minutes=(time.time() - trainer.t0) / 60,
                  best_ratios={g: min(h, key=lambda r: r["score"])[f"ratio_{g}"] for g in val_goals},
                  best_probe={k: min(h, key=lambda r: r["score"]).get(k) for k in
                              ("switch_on_disagreement", "acc_on_disagreement", "acc_passenger",
                               "style_acc", "style_follow", "style_switch")})
    json.dump(result, open(os.path.join(run_dir, "result.json"), "w", encoding="utf-8"), indent=1)
    print(f"done {rl.run_id}: best score {trainer.best:.3f} at step {trainer.best_step}, "
          f"{result['minutes']:.0f} min", flush=True)
    sys.stdout.flush()
    return result
