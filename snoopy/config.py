"""
config - all Snoopy toggles and parameters in one place (hardcoded, no CLI flags).
Every run copies these values into its run folder (snoopy/run_logger.py).
"""

# ---------------- environment ----------------
MAP_PATH = "maps/snoopy_map_s17_pool20.pkl"
SCENARIO_KIND = "stage_b"
MAX_DECISIONS = 30                 # decision cap per episode (truncation + penalty)
UNSOLVABLE_PENALTY = 5.0           # reward units; no valid option, cap reached, or invalid action (D47)
HORIZON = 300                      # steps; normalization of conflict time
OBS_VARIANT = "minimal"            # "minimal" (29 values, D40, D52) or "full" (43, input ablation in 4c)

# ---------------- scenario cache + training pool (D60) ----------------
SCENARIO_CACHE = "cache/scenarios.sqlite"   # built by tools/build_scenario_cache.py; None = always build
TRAIN_POOL = 30_000                # training draws scenario seeds 0 ... TRAIN_POOL - 1 (cached)

# ---------------- goals ----------------
GOAL_PRESETS = {
    "delay":       (1.0, 0.0, 0.0),
    "passenger":   (0.0, 1.0, 0.0),
    "punctuality": (0.0, 0.0, 1.0),
    "balanced":    (1 / 3, 1 / 3, 1 / 3),
}
PRESET_PROB = 1.0                  # 1.0 = presets only (Phase 4, D41): RQ1 final / holdout runs
# RQ2 Study 2 (D69): decision style theta over snoopy/style.py STYLE_TERMS, on top of a KPI preset.
# train_ppo MODE "style": obs variant "style", KPI preset drawn uniformly, theta drawn per episode.
STYLE = dict(theta0_share=0.25,     # share of episodes with theta = 0 (no personal style); otherwise:
             theta_sd=1.5,          # theta per term ~ normal(0, theta_sd) ...
             zero_prob=0.3,         # ... set to 0 with this probability ("does not matter to me")
             theta_clip=3.0,        # ... clipped to +-theta_clip (input: theta / theta_clip)
             beta=0.2)              # style reward = beta * theta . style terms of the chosen option
STYLE_PPO = dict(learning_rate=1e-3,       # style runs: learning rate decays linearly from learning_rate ...
                 learning_rate_end=1e-4,   # ... to learning_rate_end
                 ent_coef=0.03,
                 net_arch=[256, 256])      # style runs: bigger network (many styles); rest = PPO
# Checkpoint selection of style runs (and tools/tune_ppo.py MODE "style"): a check is feasible if every KPI ratio
# at theta = 0 is within kpi_tolerance of the RQ1 final models' validation ratios (D64); among feasible checks the
# one that follows theta best (val/style_follow) wins, otherwise the one with the smallest KPI excess.
RQ1_VAL_RATIOS = dict(delay=0.86, passenger=0.82, punctuality=0.76, balanced=0.69)
STYLE_SELECT = dict(kpi_tolerance=0.10)
# Simulated dispatchers (snoopy/simdispatcher.py): persons per group and observed decisions per person.
# Shared by tools/evaluate_rq2_style.py and train_ppo MODE "style_person" (same persons, same reference).
STYLE_PERSON_COUNTS = {"express_first": 30, "passenger_protector": 30, "timetable_keeper": 30,
                       "minimal_intervention": 30, "night_pragmatist": 30, "stressed": 30,
                       "night_pragmatist-flat": 30, "others-flat": 30, "random": 15, "kpi": 15, "mixed": 15}
# T2.1 vs noise (D79): extra persons with another slip probability (all archetypes in turn, stage_b), only for the
# agreement-vs-noise curve; the main population above keeps simdispatcher.SLIP (0.10)
STYLE_NOISE_COUNTS = {"slip0.00": 12, "slip0.20": 12, "slip0.30": 12}
STYLE_N_FIT = 400                  # observed decisions per person (option 2 reference theta: the same decisions)
# Pre-registered pass thresholds of RQ2 Study 2 (master Section 3, D69; tools/evaluate_rq2_style.py)
RQ2_STYLE_THRESHOLDS = dict(
    t20_follow_gain=0.15,          # Snoopy(theta) picks the style-best option >= 15 points more than Snoopy(0)
    t20_kpi_tolerance=0.10,        # KPI cost with theta = 0 within 10% of the RQ1 final models per preset
    n_ref=200,                     # T2.1 / T2.2 are judged at this number of observed decisions
    t21_over_unchanged=0.10,       # option 5 >= unchanged Snoopy + 10 points at n_ref
    t22_over_rule_preset=0.05,     # option 5 >= best rule and best preset + 5 points at n_ref; >= cloning at N = 25
    t23_detect=0.80,               # night-shift pragmatist flagged
    t24_false_alarm=0.10,          # archetypes without context change flagged at most
    t25_detect_gap=0.15,           # flat vs varying train mix: detection within 15 points
    t27_random_margin=0.03,        # random person: option 5 within 3 points of the most common action
    t28_capture=0.50)              # option 5 captures >= 50% of option 2's gain over unchanged Snoopy
# Spontaneous delays during the run (D74, T1.8 part B; snoopy/disruption.py). enabled = default of every SnoopyEnv:
# False keeps everything (training, evaluation, GUI) exactly as without disruptions; train_ppo MODE "disrupted" and
# evaluate_rq1 DISRUPTED switch them on explicitly.
DISRUPTIONS = dict(enabled=False,
                   prob=0.15,               # share of trains with one delay
                   minutes=(5, 30))         # delay length (uniform)
PAIRED_GOALS = 1                  # training: play each scenario under this many goals in a row (1 = off, D61;
                                   # off since the 20.10.2026 comparison: no benefit at 205k decisions)
REWARD_NORM = None                 # "per_goal": divide rewards by the running std of the episode return per goal
                                   # (None = off, D61); evaluation and logged episode rewards stay unscaled

# Reward scales per metric [delay, pax_delay, late_trains]: 95th percentile of |delta| per
# decision in the random-policy pilot (tools/random_pilot.py, 15.10.2026, 1000 episodes,
# 4934 decisions; report: reports/random_pilot.md). Frozen; change only with a decision-log entry.
METRIC_SCALES = (45.0, 7340.0, 1.0)

# B8: best rule per goal on 100 validation seeds (tools/validate_baselines.py, 15.10.2026,
# reports/baselines_val.md). Frozen together with the rules (D50).
# B9 tuned score (T1.10, D79; only facts in Snoopy's RQ1 input): weights per goal, tuned on the validation seeds by
# tools/tune_heuristic.py and frozen in this file (versioned with the code). Missing file = B9 not tuned yet
# (evaluations then skip B9).
TUNED_HEURISTIC_FILE = "snoopy/b9_weights.json"

BEST_RULE = {
    "delay": "B3_late_first",
    "passenger": "B3_late_first",
    "punctuality": "B7_punctuality_rule",
    "balanced": "B3_late_first",
}

# ---------------- seeds (master, Seed partitions) ----------------
SEED_SPLITS = {
    "train":    (0, 99_999),
    "val":      (100_000, 100_999),
    "test":     (200_000, 200_499),
    "simhuman": (300_000, 300_999),
    "harness":  (900_000, 900_499),
}

# ---------------- PPO (Phase 4d) ----------------
# rollout = decisions collected per update over all parallel envs (n_steps per env = rollout // n_envs),
# so changing n_envs on another machine does not change the algorithm (D55).
# Tuned: learning_rate, ent_coef, net_arch only (tools/tune_ppo.py); the rest is fixed.
PPO = dict(learning_rate=1e-3, rollout=2048, batch_size=256, n_epochs=10, gamma=0.99,       # tuned (D63)
           gae_lambda=0.95, clip_range=0.2, ent_coef=0.03, net_arch=[128, 128], n_envs=10)
TOTAL_STEPS = 1_000_000            # decisions per final training run
VAL_EVERY = 50_000                 # decisions between validation checks (best checkpoint kept)
VAL_SEEDS = 200                    # validation seeds 100000 ... (plan metrics, all four presets)
VAL_STYLE_SEEDS = 50               # style runs: seeds per extra validation theta (theta = 0 uses VAL_SEEDS)
VAL_PROBE_SEEDS = 100              # goal-switch probe set: decisions on the first N validation seeds with
                                   # oracle outcomes, built once per run (val/switch_*, val/acc_*, D62)

# ---------------- Weights & Biases (D53) ----------------
WANDB_PROJECT = "snoopy"
WANDB_ENTITY = None                # None = your default entity from `wandb login` (jamarti96-fhnw)
WANDB_MODE = "online"              # "online", "offline" (sync later: wandb sync <run>/wandb) or "disabled"

# ---------------- logging ----------------
RUNS_DIR = "runs"
LOG_DECISIONS = True               # decision JSONL lines (evaluation tools; training envs never log them)
