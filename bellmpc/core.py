"""Exact rational model of Bayesian MPC for Bell-state preparation.

Inspired by the abstract of arXiv:2612.38341 (Bayesian MPC for two-qubit
Bell-state preparation under decoherence and exchange-coupling
uncertainty).  Only the abstract was read; the paper's Lindblad model,
sensitivity bounds and simulation numbers are not reproduced.  This lab
formalises the mechanisms the abstract names in exact rational
arithmetic (``Fraction``, standard library only):

* State ``s = (a, b)`` with ``a = cos(2*theta)``, ``b = sin(2*theta)``
  for ``|psi> = cos(theta)|00> + sin(theta)|11>``.  The Bell target is
  ``b = 1`` and the fidelity is ``F = (1 + b) / 2``.
* One control interval with bounded control ``u`` and exchange coupling
  ``g`` rotates ``s`` by the Cayley angle with ``tan(phi/2) = g*u*k``,
  so ``cos(phi)`` and ``sin(phi)`` are rational in ``g`` and ``u``.
  Decoherence (dephasing) then shrinks ``b`` by a factor ``d``.
* The coupling is one of finitely many hypotheses.  A probe pulse
  measured in ``n`` shots gives a binomial count whose success
  probability depends on ``g``; Bayes' rule updates the posterior
  exactly.
* Policies compared: nominal MPC (plan at the nominal coupling),
  fixed-prior ensemble (plan under the prior, never update),
  certainty-equivalent MPC (plan at the posterior mean), robust
  minimax over the hypothesis support, Bayesian MPC (plan maximising
  posterior-expected fidelity), and the known-coupling oracle.
  Expected fidelities are exact over all shot outcomes.
"""

from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import comb

F = Fraction

DEFAULT_K = F(1, 2)          # control gain: tan(phi/2) = g*u*k
DEFAULT_D = F(19, 20)        # dephasing factor per interval
DEFAULT_T = 6                # deadline, in control intervals
DEFAULT_US = (F(-1), F(-1, 2), F(0), F(1, 2), F(1))
DEFAULT_G = (F(1, 2), F(3, 4), F(1), F(5, 4), F(3, 2))
NOMINAL_G = F(1)


def step_state(state, g, u, k=DEFAULT_K, d=DEFAULT_D):
    """One interval: Cayley rotation by g*u, then dephasing of b."""
    x = g * u * k
    denom = 1 + x * x
    c = (1 - x * x) / denom
    s = 2 * x / denom
    a, b = state
    return (a * c - b * s, (a * s + b * c) * d)


def final_state(seq, g, k=DEFAULT_K, d=DEFAULT_D):
    state = (F(1), F(0))
    for u in seq:
        state = step_state(state, g, u, k, d)
    return state


def fidelity(seq, g, k=DEFAULT_K, d=DEFAULT_D):
    """Terminal Bell fidelity (1 + b_T) / 2 under coupling g."""
    return (1 + final_state(seq, g, k, d)[1]) / 2


def all_sequences(T=DEFAULT_T, us=DEFAULT_US):
    return list(product(us, repeat=T))


@lru_cache(maxsize=None)
def _table_cached(g, k, d, T, us):
    out = {}

    def rec(prefix, state):
        if len(prefix) == T:
            out[prefix] = (1 + state[1]) / 2
            return
        for u in us:
            rec(prefix + (u,), step_state(state, g, u, k, d))

    rec((), (F(1), F(0)))
    return out


def seq_table(g, k=DEFAULT_K, d=DEFAULT_D, T=DEFAULT_T, us=DEFAULT_US):
    """Fidelity of every control sequence under coupling g (cached)."""
    return _table_cached(g, k, d, T, us)


@lru_cache(maxsize=None)
def _frontier_cached(gs, k, d, T, us):
    tables = [seq_table(g, k, d, T, us) for g in gs]
    seqs = all_sequences(T, us)
    # Float dominance filter with an exact witness check for every
    # exclusion, so the returned frontier is exact.
    fvec = {q: tuple(float(t[q]) for t in tables) for q in seqs}
    scored = sorted(seqs, key=lambda q: -sum(fvec[q]))
    front = []          # list of (seq, float vec)
    witness = {}        # excluded seq -> seq claimed to dominate it
    for q in scored:
        v = fvec[q]
        dom = None
        for fq, fv in front:
            if all(fv[i] >= v[i] - 1e-12 for i in range(len(gs))):
                dom = fq
                break
        if dom is not None:
            witness[q] = dom
            continue
        kept = []
        for fq, fv in front:
            if all(v[i] >= fv[i] - 1e-12 for i in range(len(gs))):
                witness[fq] = q
            else:
                kept.append((fq, fv))
        front = kept + [(q, v)]
    front_seqs = [q for q, _ in front]
    # Exact verification; rescue any seq whose witness fails.
    def dominates(a, b):
        return all(tables[i][a] >= tables[i][b] for i in range(len(gs)))
    rescued = [q for q, w in witness.items() if not dominates(w, q)]
    for q in rescued:
        if not any(dominates(f, q) for f in front_seqs):
            front_seqs = [f for f in front_seqs if not dominates(q, f)]
            front_seqs.append(q)
    return tuple(front_seqs)


def pareto_frontier(gs=DEFAULT_G, k=DEFAULT_K, d=DEFAULT_D,
                    T=DEFAULT_T, us=DEFAULT_US):
    """Sequences not componentwise dominated over the hypotheses gs.

    Any weighted-sum optimum with nonnegative weights over gs lies on
    this frontier, so policy planning only searches it.
    """
    return list(_frontier_cached(tuple(gs), k, d, T, us))


def expected_fidelity(seq, weights, k=DEFAULT_K, d=DEFAULT_D,
                      T=DEFAULT_T, us=DEFAULT_US):
    return sum(w * seq_table(g, k, d, T, us)[seq]
               for g, w in weights.items())


@lru_cache(maxsize=None)
def _best_seq_cached(weight_items, gs, k, d, T, us):
    weights = dict(weight_items)
    front = pareto_frontier(gs, k, d, T, us)
    # Float screening (error << 1e-12 here), exact choice among
    # near-ties: posterior weights can carry huge denominators.
    fw = {g: float(w) for g, w in weights.items()}
    tables = {g: seq_table(g, k, d, T, us) for g in weights}
    scored = [(sum(fw[g] * float(tables[g][q]) for g in weights), q)
              for q in front]
    top = max(s for s, _ in scored)
    cands = [q for s, q in scored if s >= top - 1e-9]
    return max(cands,
               key=lambda q: expected_fidelity(q, weights, k, d, T, us))


def best_seq(weights, gs=None, k=DEFAULT_K, d=DEFAULT_D,
             T=DEFAULT_T, us=DEFAULT_US):
    """Sequence maximising expected fidelity under belief weights."""
    if gs is None:
        gs = tuple(weights)
    return _best_seq_cached(tuple(sorted(weights.items())), tuple(gs),
                            k, d, T, us)


def probe_p(g, kp=F(1, 2), kind="population"):
    """Success probability of one probe shot under coupling g.

    ``population``: measure |11> after a probe pulse, p = x^2/(1+x^2)
    with x = g*kp (monotone in g).  ``coherence``: measure the Bell
    projector, p = (1 + 2x/(1+x^2))/2 (non-monotone: x and 1/x alias).
    """
    x = g * kp
    if kind == "population":
        return x * x / (1 + x * x)
    if kind == "coherence":
        return (1 + 2 * x / (1 + x * x)) / 2
    raise ValueError(kind)


def posterior(prior, n, succ, kp=F(1, 2), kind="population"):
    """Exact Bayes update from succ successes in n probe shots."""
    w = {}
    for g, pw in prior.items():
        p = probe_p(g, kp, kind)
        w[g] = pw * p ** succ * (1 - p) ** (n - succ)
    z = sum(w.values())
    return {g: w[g] / z for g in prior}


def uniform_prior(gs=DEFAULT_G):
    return {g: F(1, len(gs)) for g in gs}


def policy_seq(policy, prior, n, succ, kp=F(1, 2), kind="population",
               k=DEFAULT_K, d=DEFAULT_D, T=DEFAULT_T, us=DEFAULT_US,
               nominal=NOMINAL_G, compress_m=None):
    """Sequence a policy commits to after seeing succ/n probe shots."""
    return _policy_seq_cached(policy, tuple(sorted(prior.items())), n,
                              succ, kp, kind, k, d, T, us, nominal,
                              compress_m)


@lru_cache(maxsize=None)
def _policy_seq_cached(policy, prior_items, n, succ, kp, kind, k, d, T,
                       us, nominal, compress_m):
    prior = dict(prior_items)
    gs = tuple(g for g, _ in prior_items)
    if policy == "nominal":
        return best_seq({nominal: F(1)}, gs=(nominal,), k=k, d=d, T=T, us=us)
    if policy == "ensemble":
        return best_seq(prior, gs=gs, k=k, d=d, T=T, us=us)
    if policy == "robust":
        front = pareto_frontier(gs, k, d, T, us)
        return max(front, key=lambda q: min(
            seq_table(g, k, d, T, us)[q] for g in gs))
    post = posterior(prior, n, succ, kp, kind)
    if policy == "bmpc":
        if compress_m is not None:
            top = sorted(post, key=lambda g: -post[g])[:compress_m]
            z = sum(post[g] for g in top)
            post = {g: post[g] / z for g in top}
        return best_seq(post, gs=gs, k=k, d=d, T=T, us=us)
    if policy == "ce":
        mean = sum(g * post[g] for g in gs)
        front = pareto_frontier(gs, k, d, T, us)
        fmean = float(mean)
        scored = [(float(fidelity(q, F(fmean).limit_denominator(10 ** 9),
                                   k, d)), q) for q in front]
        top = max(s for s, _ in scored)
        cands = [q for s, q in scored if s >= top - 1e-6]
        return max(cands, key=lambda q: fidelity(q, mean, k, d))
    raise ValueError(policy)


def policy_expected(true_g, n, policy, prior=None, kp=F(1, 2),
                    kind="population", k=DEFAULT_K, d=DEFAULT_D,
                    T=DEFAULT_T, us=DEFAULT_US, nominal=NOMINAL_G,
                    compress_m=None):
    """Exact expected terminal fidelity: average over shot outcomes."""
    if prior is None:
        prior = uniform_prior()
    if policy == "oracle":
        seq = best_seq({true_g: F(1)}, gs=(true_g,), k=k, d=d, T=T, us=us)
        return seq_table(true_g, k, d, T, us)[seq]
    p = probe_p(true_g, kp, kind)
    total = F(0)
    for succ in range(n + 1):
        prob = F(comb(n, succ)) * p ** succ * (1 - p) ** (n - succ)
        seq = policy_seq(policy, prior, n, succ, kp, kind, k, d, T, us,
                         nominal, compress_m)
        total += prob * fidelity(seq, true_g, k, d)
    return total


def local_search_seq(weights, start, k=DEFAULT_K, d=DEFAULT_D,
                     T=DEFAULT_T, us=DEFAULT_US):
    """Hill-climb single-coordinate changes (solver-stationarity proxy)."""
    seq = list(start)
    best = expected_fidelity(tuple(seq), weights, k, d, T, us)
    improved = True
    while improved:
        improved = False
        for i in range(T):
            for u in us:
                if u == seq[i]:
                    continue
                cand = list(seq)
                cand[i] = u
                val = expected_fidelity(tuple(cand), weights, k, d, T, us)
                if val > best:
                    seq, best, improved = cand, val, True
    return tuple(seq)


def adaptive_value(prior=None, batch=2, max_measures=2, kp=F(1, 2),
                   kind="population", k=DEFAULT_K, d=DEFAULT_D,
                   T=DEFAULT_T, us=DEFAULT_US):
    """Optimal interleaved measure/control value, ex ante under prior.

    At each interval the controller either applies a control u (the
    same u for every hypothesis; the per-hypothesis state is tracked)
    or spends the interval measuring a batch of shots on probe copies
    while the main state idles and dephases.  Exact DP over
    (t, per-hypothesis states, posterior weights, measures left).
    """
    if prior is None:
        prior = uniform_prior()
    gs = tuple(prior)
    memo = {}

    def rec(t, states, weights, measures_left):
        if t == T:
            return sum(weights[i] * (1 + states[i][1]) / 2
                       for i in range(len(gs)))
        key = (t, states, weights, measures_left)
        if key in memo:
            return memo[key]
        best = None
        for u in us:
            nxt = tuple(step_state(states[i], gs[i], u, k, d)
                        for i in range(len(gs)))
            val = rec(t + 1, nxt, weights, measures_left)
            if best is None or val > best:
                best = val
        if measures_left > 0:
            idle = tuple(step_state(states[i], gs[i], F(0), k, d)
                         for i in range(len(gs)))
            # Predictive distribution of the batch count.
            total = F(0)
            for succ in range(batch + 1):
                pw = F(0)
                unnorm = []
                for i, g in enumerate(gs):
                    p = probe_p(g, kp, kind)
                    lik = F(comb(batch, succ)) * p ** succ \
                        * (1 - p) ** (batch - succ)
                    unnorm.append(weights[i] * lik)
                    pw += weights[i] * lik
                if pw == 0:
                    continue
                post = tuple(x / pw for x in unnorm)
                total += pw * rec(t + 1, idle, post, measures_left - 1)
            if total > best:
                best = total
        memo[key] = best
        return best

    init_states = tuple((F(1), F(0)) for _ in gs)
    init_weights = tuple(prior[g] for g in gs)
    return rec(0, init_states, init_weights, max_measures)
