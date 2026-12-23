"""Blind-wafer audit for a fab: the three pieces of the paper as plain functions.

1. balanced_schedule  - which non-routine slot to measure in each lot (cycles over the blind slots, random order).
2. audit_estimate     - weighted estimate of the lot-averaged blind error from the audit wafers.
3. audit_rule         - sequential three-outcome rule (fail / supported / open) on paired lot differences,
                        with an empirical-Bernstein (closed form) or hedged-betting confidence sequence
                        (Waudby-Smith & Ramdas, JRSSB 2024).

Inputs are plain numbers you already have in the MES/VM database; no model internals are needed.
Example (python -I blind_audit.py) runs a small simulated fab.
"""
import numpy as np

ALPHA, DELTA, CL, CB = .05, .2, 2.0, 3.0      # level, tolerated gap (20% of the routine error), clip limits in units of the routine error


def balanced_schedule(blind_slots, n_lots, seed=0):
    """Audit slot for each of n_lots lots: every blind slot once per cycle, in a new random order each cycle."""
    rng = np.random.default_rng(seed); out = []
    while len(out) < n_lots:
        out += list(rng.permutation(blind_slots))
    return np.array(out[:n_lots])


def random_schedule(blind_slots, n_lots, seed=0):
    """Audit slot drawn at random in each lot: use this when the VM model keeps updating during the audit."""
    return np.random.default_rng(seed).choice(np.asarray(blind_slots), n_lots)


def current_scale(routine_err, window=50):
    """Current routine error for each audited lot. routine_err[k] = mean |VM - metrology| of the routine wafers of lot k in time order,
    each scored before it enters training; the first `window` lots come before the audit. Returns one value per audited lot."""
    r = np.asarray(routine_err, float)
    return np.convolve(r, np.ones(window) / window, 'valid')[:len(r) - window]


def audit_estimate(audit_err, slot_weight):
    """Lot-averaged blind error: ratio estimator. audit_err = |VM - metrology| of the audit wafer of each lot;
    slot_weight = share of the lot's blind wafers that its audit slot stands for (1 if slots are equally loaded)."""
    a, w = np.asarray(audit_err, float), np.asarray(slot_weight, float)
    return float((w * a).sum() / w.sum())


def _eb_cs(x, alpha=ALPHA):
    n = len(x); t = np.arange(1, n + 1); mu = (.5 + np.cumsum(x)) / (t + 1); s2 = (.25 + np.cumsum((x - mu) ** 2)) / (t + 1)
    mp, sp = np.r_[.5, mu[:-1]], np.r_[.25, s2[:-1]]
    lam = np.minimum(np.sqrt(2 * np.log(2 / alpha) / (sp * t * np.log(1 + t))), .5)
    psi = (-np.log(1 - lam) - lam) / 4; S = np.cumsum(lam)
    c = np.cumsum(lam * x) / S; r = (np.log(2 / alpha) + np.cumsum(4 * (x - mp) ** 2 * psi)) / S
    return c - r, c + r


_GRID = np.linspace(0, 1, 401)


def _hedged_cs(x, alpha=ALPHA, c=.5):
    n = len(x); t = np.arange(1, n + 1); mu = (.5 + np.cumsum(x)) / (t + 1); s2 = (.25 + np.cumsum((x - mu) ** 2)) / (t + 1)
    sp = np.r_[.25, s2[:-1]]; lam = np.sqrt(2 * np.log(2 / alpha) / (sp * t * np.log(1 + t)))[:, None]; m = _GRID[None, :]
    lp = np.minimum(lam, c / np.maximum(m, 1e-9)); lm = np.minimum(lam, c / np.maximum(1 - m, 1e-9)); dx = x[:, None] - m
    K = np.logaddexp(np.cumsum(np.log1p(lp * dx), 0), np.cumsum(np.log1p(-lm * dx), 0)) + np.log(.5)
    keep = np.minimum.accumulate(K < np.log(1 / alpha), 0); ok = keep.any(1)
    lo = np.where(ok, _GRID[np.argmax(keep, 1)], np.nan); hi = np.where(ok, _GRID[len(_GRID) - 1 - np.argmax(keep[:, ::-1], 1)], np.nan)
    return lo, hi


def audit_rule(d, e_rep, method='eb', kmin=5, clipmax=.02):
    """d[k] = error of the audit wafer of lot k minus the mean error of the routine wafers of lot k (time order).
    e_rep = routine error that scales d: one value per lot from current_scale (as in the paper), or a single number.
    Returns (outcome, lots used, lower, upper bound), the bounds as a share of the routine error.
    fail: gap above DELTA; supported: gap below DELTA; open: keep auditing. A returned lower bound above 0 means a gap was
    detected whose size is not yet settled. Frozen model: balanced_schedule. Model that keeps updating: random_schedule."""
    d = np.asarray(d, float) / np.asarray(e_rep, float); L, U = CL, CB
    x = (np.clip(d, -L, U) + L) / (L + U)
    lo, hi = (_hedged_cs(x) if method == 'hedged' else _eb_cs(x)); lo, hi = lo * (L + U) - L, hi * (L + U) - L
    clipped = np.cumsum(d > U) / np.arange(1, len(d) + 1); tol = 1e-9
    for k in range(kmin - 1, len(d)):
        if lo[k] > DELTA + tol: return 'fail', k + 1, lo[k], hi[k]
        if hi[k] < DELTA - tol and clipped[k] <= clipmax: return 'supported', k + 1, lo[k], hi[k]
    return 'open', len(d), lo[-1], hi[-1]


if __name__ == '__main__':
    rng = np.random.default_rng(1)
    print('audit slots, first 10 lots:', balanced_schedule([2, 3, 4, 5, 6, 7, 8, 9], 10))
    for gap in (0.0, 0.3):
        r = rng.gamma(2, .5, 650); e_cur = current_scale(r)               # 50 lots before the audit, then 600 audited lots
        d = rng.gamma(2, .5, 600) * (1 + gap) - r[50:]                    # audit error minus routine error, per lot
        for m in ('eb', 'hedged'):
            o, k, lo, hi = audit_rule(d, e_cur, m)
            print(f'true gap {gap:.0%}, {m:6s}: {o} after {k} lots (interval {lo:+.2f} to {hi:+.2f} x routine error)')
