"""
holdout - situation types kept out of training for T1.4 (held-out combinations, H1.4).

A situation is a predicate on the DecisionContext (named facts known before the decision).
With SnoopyEnv(holdout=name), decisions in that situation are resolved by the default
solver inside the environment, so the policy never sees them during training or
checkpoint selection. At test time the environment runs without a holdout and the
held-out model is probed on exactly these decisions (tools/evaluate_rq1.py).
"""

# ---------------- toggles ----------------
TIGHT_SLACK = 5            # steps; connection slack at or below this counts as tight (incl. already missed)
# -----------------------------------------


def _tight(f) -> bool:
    return f.transfer_passengers > 0 and f.connection_slack <= TIGHT_SLACK


def both_tight_connection(ctx) -> bool:
    """Both trains carry transfer passengers and both connections are tight (~12% of decisions)."""
    return _tight(ctx.train_a) and _tight(ctx.train_b)


HOLDOUTS = {
    "both_tight_connection": both_tight_connection,
}
