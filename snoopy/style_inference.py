"""
style_inference - adapt Snoopy to a person from observed decisions (RQ2 Study 2, D69). Pure functions;
no oracle anywhere.

Option 5 (main):  theta through Snoopy's own policy. maximise sum_i log P(a_i | s_i, theta) with
                  P = (1 - SLIP) * softmax(policy logits(s_i with theta) / tau) + SLIP / n_valid,
                  over theta (bounded to +-theta_clip via tanh) and tau, a small L2 prior, RESTARTS starts.
                  Style test (D86): the same fit with theta = 0 (tau only); the style counts only if the
                  likelihood-ratio statistic 2 (nll0 - nll) exceeds the chi-square(N_TERMS) quantile at
                  STYLE_TEST_ALPHA, otherwise theta = 0 ("no detectable style"). Without it, theta is not
                  identified for near-random persons (high tau) and Snoopy would act on an invented style.
                  Snoopy then acts with that theta (deterministic policy).
References:       direct style fit (conditional logit on the style terms, no Snoopy), cloning (logistic
                  regression on the input), best rule / best preset (chosen on the observed decisions),
                  Snoopy unchanged (theta = 0), option 2 (a model trained for the person's theta).
Context (M2):     theta per time of day = a common theta + a small deviation per time of day (L2 penalty
                  DELTA_L2 on the deviations, fitted jointly); detected when it predicts left-out decisions
                  better than one theta by more than CONTEXT_MARGIN nats per decision (CONTEXT_FOLDS-fold
                  cross-validation over all of the person's decisions, D69).
"""

from typing import Dict, Optional, Sequence

import numpy as np

from snoopy import config as C
from snoopy.obs_builder import GOAL_SLICE
from snoopy.style import N_TERMS

SLIP = 0.05
RESTARTS = 2
STEPS = 200
LR = 0.05
L2 = 0.02
STYLE_TEST_ALPHA = 0.05      # style test: theta kept only if it fits significantly better than theta = 0
CONTEXT_MARGIN = 0.01        # nats per left-out decision
CONTEXT_FOLDS = 5
DELTA_L2 = 0.5               # M2: penalty on the time-of-day deviations (pulls them towards the common theta)
TODS = ("night", "offpeak", "peak")


# ---------------- Snoopy's policy ----------------

def with_theta(obs: np.ndarray, theta) -> np.ndarray:
    X = np.array(obs, dtype=np.float32, copy=True)
    clip = C.STYLE["theta_clip"]
    X[:, -N_TERMS:] = np.clip(np.asarray(theta, dtype=float), -clip, clip) / clip
    return X


def policy_logits(model, obs: np.ndarray) -> np.ndarray:
    import torch as th
    with th.no_grad():
        return model.policy.get_distribution(th.as_tensor(obs, dtype=th.float32)).distribution.logits.numpy()


def policy_actions(model, obs: np.ndarray, masks: np.ndarray, theta=None, w=None) -> np.ndarray:
    X = obs if theta is None else with_theta(obs, theta)
    if w is not None:
        X = np.array(X, copy=True)
        X[:, GOAL_SLICE] = np.asarray(w, dtype=np.float32)
    return np.where(masks, policy_logits(model, X), -np.inf).argmax(1)


def infer_theta(model, obs: np.ndarray, masks: np.ndarray, choices: np.ndarray, seed: int = 0,
                steps: int = STEPS, restarts: int = RESTARTS, test: bool = True) -> Dict:
    """Option 5: theta (and temperature) that make Snoopy's policy most likely to act like the person.
    test=True: style test against theta = 0 (D86); returns theta (0 if not detected), theta_raw, tau (of the kept
    fit), detected, lr (likelihood-ratio statistic), nll, nll0."""
    fit = _fit(model, obs, masks, choices, seed, steps, restarts, free_theta=True)
    if not test:
        return dict(fit, theta_raw=fit["theta"], detected=True, lr=float("nan"), nll0=float("nan"))
    null = _fit(model, obs, masks, choices, seed, steps, 1, free_theta=False)
    lr = 2.0 * (null["nll"] - fit["nll"])
    detected = bool(lr > style_test_threshold())
    kept = fit if detected else null
    return dict(theta=kept["theta"], tau=kept["tau"], theta_raw=fit["theta"], tau_raw=fit["tau"], detected=detected,
                lr=float(lr), nll=fit["nll"], nll0=null["nll"])


def style_test_threshold(alpha: float = STYLE_TEST_ALPHA) -> float:
    from scipy.stats import chi2
    return float(chi2.ppf(1 - alpha, N_TERMS))


def _fit(model, obs, masks, choices, seed, steps, restarts, free_theta: bool) -> Dict:
    """Maximum (penalised) likelihood of the choices under Snoopy's policy over theta and tau (free_theta)
    or over tau alone with theta = 0. nll is the plain negative log-likelihood (without the L2 term)."""
    import torch as th
    clip = C.STYLE["theta_clip"]
    X0 = th.as_tensor(np.asarray(obs, dtype=np.float32))
    M = th.as_tensor(np.asarray(masks, dtype=bool))
    nv = M.sum(1).float()
    a = th.as_tensor(np.asarray(choices, dtype=np.int64))
    best = None
    for r in range(restarts):
        g = th.Generator().manual_seed(seed * 100 + r)
        z = (th.randn(N_TERMS, generator=g) * (0.0 if r == 0 else 0.7)).requires_grad_(free_theta)
        logtau = th.zeros(1, requires_grad=True)
        opt = th.optim.Adam([z, logtau] if free_theta else [logtau], lr=LR)
        for _ in range(steps):
            theta = clip * th.tanh(z)
            X = X0.clone()
            X[:, -N_TERMS:] = theta / clip
            lg = model.policy.get_distribution(X).distribution.logits / th.exp(logtau)
            lg = lg.masked_fill(~M, -1e9)
            p = th.softmax(lg, 1)[th.arange(len(a)), a]
            nll = -th.log((1 - SLIP) * p + SLIP / nv).sum()
            loss = nll + L2 * (theta ** 2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with th.no_grad():
            theta = clip * th.tanh(z)
        if best is None or nll.item() < best["nll"]:
            best = dict(theta=theta.numpy().astype(float), tau=float(th.exp(logtau).item()), nll=float(nll.item()))
    return best


def infer_theta_m2(model, obs: np.ndarray, masks: np.ndarray, choices: np.ndarray, tods: np.ndarray, seed: int = 0,
                   steps: int = STEPS, restarts: int = RESTARTS) -> Dict:
    """M2: theta_t = clip * tanh(z + d_t) per time of day t, shared temperature; L2 on d (DELTA_L2)."""
    import torch as th
    clip = C.STYLE["theta_clip"]
    X0 = th.as_tensor(np.asarray(obs, dtype=np.float32))
    M = th.as_tensor(np.asarray(masks, dtype=bool))
    nv = M.sum(1).float()
    a = th.as_tensor(np.asarray(choices, dtype=np.int64))
    t_idx = th.as_tensor(np.array([TODS.index(t) if t in TODS else 1 for t in tods], dtype=np.int64))
    best = None
    for r in range(restarts):
        g = th.Generator().manual_seed(seed * 100 + r)
        z = (th.randn(N_TERMS, generator=g) * (0.0 if r == 0 else 0.7)).requires_grad_(True)
        d = th.zeros(len(TODS), N_TERMS, requires_grad=True)
        logtau = th.zeros(1, requires_grad=True)
        opt = th.optim.Adam([z, d, logtau], lr=LR)
        for _ in range(steps):
            thetas = clip * th.tanh(z[None, :] + d)                  # (3, terms)
            X = X0.clone()
            X[:, -N_TERMS:] = thetas[t_idx] / clip
            lg = model.policy.get_distribution(X).distribution.logits / th.exp(logtau)
            lg = lg.masked_fill(~M, -1e9)
            p = th.softmax(lg, 1)[th.arange(len(a)), a]
            nll = -th.log((1 - SLIP) * p + SLIP / nv).sum()
            loss = nll + L2 * (thetas ** 2).sum() / len(TODS) + DELTA_L2 * (d ** 2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if best is None or nll.item() < best["nll"]:
            with th.no_grad():
                thetas = (clip * th.tanh(z[None, :] + d)).numpy().astype(float)
            best = dict(theta={t: thetas[i] for i, t in enumerate(TODS)}, tau=float(th.exp(logtau).item()),
                        nll=float(nll.item()))
    return best


def policy_loglik(model, obs, masks, choices, theta, tau: float) -> float:
    """Held-out log-likelihood of the choices under Snoopy with theta and temperature tau (+ slip)."""
    L = policy_logits(model, with_theta(obs, theta)) / tau
    L = np.where(masks, L, -np.inf)
    L = L - np.logaddexp.reduce(L, axis=1, keepdims=True)
    p = np.exp(L[np.arange(len(choices)), choices])
    return float(np.log((1 - SLIP) * p + SLIP / masks.sum(1)).sum())


def context_test(model, fit: Dict, held: Dict, seed: int = 0) -> Dict:
    """M2 (theta per time of day) vs M1 (one theta), compared on the held-back decisions."""
    m1 = infer_theta(model, fit["obs"], fit["mask"], fit["choice"], seed)
    ll1 = policy_loglik(model, held["obs"], held["mask"], held["choice"], m1["theta"], m1["tau"])
    m2 = infer_theta_m2(model, fit["obs"], fit["mask"], fit["choice"], fit["tod"], seed + 7)
    ll2 = 0.0
    for t in TODS:
        h = held["tod"] == t
        if h.any():
            ll2 += policy_loglik(model, held["obs"][h], held["mask"][h], held["choice"][h], m2["theta"][t], m2["tau"])
    gain = (ll2 - ll1) / max(len(held["choice"]), 1)
    return dict(detected=bool(gain > CONTEXT_MARGIN), gain=float(gain), theta_m1=m1["theta"], theta_tod=m2["theta"])


def context_test_cv(model, data: Dict, folds: int = CONTEXT_FOLDS, seed: int = 0) -> Dict:
    """M2 vs M1 by cross-validation over all decisions (obs, mask, choice, tod): each fold is predicted by
    models fitted on the other folds; gain = (log-lik M2 - log-lik M1) per decision."""
    n = len(data["choice"])
    order = np.random.default_rng(seed).permutation(n)
    parts = np.array_split(order, folds)
    sub = lambda idx: {k: data[k][idx] for k in ("obs", "mask", "choice", "tod")}  # noqa: E731
    ll1 = ll2 = 0.0
    for f, test_idx in enumerate(parts):
        train_idx = np.concatenate([p for g, p in enumerate(parts) if g != f])
        tr, te = sub(train_idx), sub(test_idx)
        m1 = infer_theta(model, tr["obs"], tr["mask"], tr["choice"], seed + f)
        ll1 += policy_loglik(model, te["obs"], te["mask"], te["choice"], m1["theta"], m1["tau"])
        m2 = infer_theta_m2(model, tr["obs"], tr["mask"], tr["choice"], tr["tod"], seed + 31 * f + 7)
        for t in TODS:
            h = te["tod"] == t
            if h.any():
                ll2 += policy_loglik(model, te["obs"][h], te["mask"][h], te["choice"][h], m2["theta"][t], m2["tau"])
    gain = (ll2 - ll1) / max(n, 1)
    return dict(detected=bool(gain > CONTEXT_MARGIN), gain=float(gain))


# ---------------- references ----------------

def fit_direct(feat: np.ndarray, masks: np.ndarray, choices: np.ndarray, l2: float = 0.1) -> np.ndarray:
    """Direct style fit: conditional logit P(a) ~ exp(theta . style terms of a), no Snoopy."""
    from scipy.optimize import minimize
    F, M, y = np.asarray(feat, float), np.asarray(masks, bool), np.asarray(choices, int)

    def nll(th_):
        u = np.where(M, F @ th_, -np.inf)
        u = u - u.max(1, keepdims=True)
        p = np.exp(u)
        p /= p.sum(1, keepdims=True)
        ll = np.log(p[np.arange(len(y)), y] + 1e-12).sum()
        grad = -(F[np.arange(len(y)), y].sum(0) - np.einsum("na,nak->k", p, np.where(M[:, :, None], F, 0)))
        return -ll + 0.5 * l2 * th_ @ th_, grad + l2 * th_
    return minimize(nll, np.zeros(F.shape[2]), jac=True, method="L-BFGS-B").x


def direct_actions(theta, feat, masks) -> np.ndarray:
    return np.where(masks, np.asarray(feat) @ np.asarray(theta), -np.inf).argmax(1)


def clone(obs, masks, choices):
    """Behaviour cloning baseline: logistic regression on the input (theta part is zero)."""
    from sklearn.linear_model import LogisticRegression
    y = np.asarray(choices)
    if len(set(y)) < 2:
        return lambda X, Ms: np.full(len(X), y[0])
    clf = LogisticRegression(max_iter=3000).fit(np.asarray(obs), y)

    def predict(X, Ms):
        P = np.full((len(X), 4), -1.0)
        P[:, clf.classes_] = clf.predict_proba(np.asarray(X))
        return np.where(Ms, P, -2.0).argmax(1)
    return predict


def best_rule(rules: Dict[str, np.ndarray], choices) -> str:
    return max(rules, key=lambda k: float(np.mean(rules[k] == choices)))


def best_preset(model, obs, masks, choices) -> str:
    return max(C.GOAL_PRESETS, key=lambda g: float(np.mean(
        policy_actions(model, obs, masks, np.zeros(N_TERMS), C.GOAL_PRESETS[g]) == choices)))


def agreement(pred, choices) -> float:
    return float(np.mean(np.asarray(pred) == np.asarray(choices)))
