"""Ten exact benchmark tables for bellmpc-lab (Fraction arithmetic)."""

from fractions import Fraction as F

from bellmpc.core import (
    DEFAULT_G, adaptive_value, best_seq, expected_fidelity,
    local_search_seq, pareto_frontier, policy_expected, policy_seq,
    posterior, probe_p, seq_table, uniform_prior,
)

PRIOR = uniform_prior()
POLICIES = ["nominal", "ensemble", "robust", "ce", "bmpc", "oracle"]


def fmt(x):
    return f"{float(x):.4f}"


def mean_min(policy, n, prior=PRIOR, gs=DEFAULT_G, **kw):
    vals = [policy_expected(g, n, policy, prior, **kw) for g in gs]
    return sum(vals) / len(vals), min(vals)


def table1():
    print("== 1. Policies x probe shots (mean / min over true g) ==")
    for n in [0, 2, 4, 8, 16, 32, 64]:
        row = "  ".join(
            f"{p} {fmt(mean_min(p, n)[0])}/{fmt(mean_min(p, n)[1])}"
            for p in POLICIES)
        print(f"n={n:<3} {row}")
    print("per-g at n=16:")
    for p in POLICIES:
        vals = [policy_expected(g, 16, p, PRIOR) for g in DEFAULT_G]
        print(f"  {p:<9}", " ".join(fmt(v) for v in vals))


def table2():
    print("\n== 2. Updating vs averaging, prior shapes (n=8) ==")
    priors = {
        "uniform": PRIOR,
        "concentrated": {F(1, 2): F(1, 20), F(3, 4): F(1, 5),
                         F(1): F(1, 2), F(5, 4): F(1, 5),
                         F(3, 2): F(1, 20)},
        "bimodal": {F(1, 2): F(2, 5), F(3, 4): F(1, 10), F(1): F(0),
                    F(5, 4): F(1, 10), F(3, 2): F(2, 5)},
        "wrong-low": {F(1, 2): F(3, 5), F(3, 4): F(1, 5), F(1): F(1, 10),
                      F(5, 4): F(1, 20), F(3, 2): F(1, 20)},
    }
    for name, pr in priors.items():
        parts = []
        for p in ["ensemble", "ce", "bmpc"]:
            mean, _ = mean_min(p, 8, prior=pr)
            ex_ante = sum(pr[g] * policy_expected(g, 8, p, pr)
                          for g in DEFAULT_G)
            parts.append(f"{p} mean {fmt(mean)} ex-ante {fmt(ex_ante)}")
        print(f"{name:<13}", "  ".join(parts))


def table3():
    print("\n== 3. Probe design: strength kp and measurement kind ==")
    for kp in [F(1, 4), F(1, 3), F(1, 2), F(3, 4), F(1), F(3, 2)]:
        print(f"kp={str(kp):<4} bmpc n=8 {fmt(mean_min('bmpc', 8, kp=kp)[0])}"
              f"  n=16 {fmt(mean_min('bmpc', 16, kp=kp)[0])}"
              f"  probe p:", " ".join(fmt(probe_p(g, kp))
                                        for g in DEFAULT_G))
    for kind in ["population", "coherence"]:
        print(f"kind={kind:<11} bmpc n=8 "
              f"{fmt(mean_min('bmpc', 8, kind=kind)[0])}  n=16 "
              f"{fmt(mean_min('bmpc', 16, kind=kind)[0])}")


def table4():
    print("\n== 4. Decoherence strength d (mean fidelity) ==")
    for d in [F(1), F(19, 20), F(9, 10), F(4, 5), F(7, 10)]:
        print(f"d={str(d):<6} oracle {fmt(mean_min('oracle', 0, d=d)[0])}"
              f"  nominal {fmt(mean_min('nominal', 0, d=d)[0])}"
              f"  bmpc8 {fmt(mean_min('bmpc', 8, d=d)[0])}"
              f"  nominal min {fmt(mean_min('nominal', 0, d=d)[1])}")
    for d in [F(1), F(19, 20)]:
        tab = seq_table(F(1), d=d)
        best = max(tab.values())
        near = [q for q, v in tab.items() if v >= best - F(1, 1000)]
        from bellmpc.core import fidelity
        spread = [fidelity(q, F(1, 2), d=d) for q in near]
        print(f"d={d}: {len(near)} near-optimal nominal seqs, "
              f"F at g=1/2 ranges {fmt(min(spread))}..{fmt(max(spread))}")


def table5():
    print("\n== 5. Control gain k and control granularity ==")
    for k in [F(1, 4), F(1, 3), F(1, 2), F(3, 4), F(1)]:
        print(f"k={str(k):<4} oracle {fmt(mean_min('oracle', 0, k=k)[0])}"
              f"  nominal {fmt(mean_min('nominal', 0, k=k)[0])}"
              f"  bmpc8 {fmt(mean_min('bmpc', 8, k=k)[0])}")
    for us in [(F(-1), F(0), F(1)), (F(-1, 2), F(0), F(1, 2))]:
        print(f"us={tuple(str(u) for u in us)} "
              f"oracle {fmt(mean_min('oracle', 0, us=us)[0])}  "
              f"bmpc8 {fmt(mean_min('bmpc', 8, us=us)[0])}")


def table6():
    print("\n== 6. Prior misspecification: true g outside support (n=16) ==")
    for tg in [F(1, 4), F(1, 3), F(1, 2), F(1), F(3, 2), F(7, 4), F(2),
               F(3)]:
        row = "  ".join(
            f"{p} {fmt(policy_expected(tg, 16, p, PRIOR))}"
            for p in ["nominal", "robust", "ce", "bmpc", "oracle"])
        print(f"true g={str(tg):<4} {row}")


def table7():
    print("\n== 7. Scenario compression and solver stationarity ==")
    for m in [1, 2, 3, 4, 5]:
        mean, mn = mean_min("bmpc", 16, compress_m=m)
        print(f"top-{m} posterior: mean {fmt(mean)}  min {fmt(mn)}")
    nom = policy_seq("nominal", PRIOR, 0, 0)
    for n in [4, 16]:
        gaps = []
        for succ in range(n + 1):
            post = posterior(PRIOR, n, succ)
            gap = expected_fidelity(best_seq(post), post) - \
                expected_fidelity(local_search_seq(post, nom), post)
            gaps.append(gap)
        print(f"local search from nominal, n={n}: "
              f"{sum(1 for g in gaps if g > 0)}/{n + 1} posteriors "
              f"suboptimal, max gap {fmt(max(gaps))}")


def table8():
    print("\n== 8. Sensitivity bound and probe aliasing ==")
    front = pareto_frontier()
    print(f"Pareto frontier size: {len(front)} of {5 ** 6} sequences")
    worst = F(0)
    for g1 in DEFAULT_G:
        for g2 in DEFAULT_G:
            if g2 > g1:
                mx = max(abs(seq_table(g1)[q] - seq_table(g2)[q])
                         for q in front)
                worst = max(worst, mx / (g2 - g1))
                print(f"g {g1} vs {g2}: max |dF| {fmt(mx)}  "
                      f"ratio {fmt(mx / (g2 - g1))}")
    print(f"worst Lipschitz ratio over frontier: {fmt(worst)}")
    g2 = (F(1, 2), F(1), F(2), F(4))
    pr2 = uniform_prior(g2)
    for kind in ["population", "coherence"]:
        vals = [policy_expected(g, 16, "bmpc", pr2, kind=kind)
                for g in g2]
        print(f"extended support, {kind} probe, bmpc n=16:",
              " ".join(fmt(v) for v in vals),
              " probe p:", " ".join(fmt(probe_p(g, kind=kind))
                                     for g in g2))


def table9():
    print("\n== 9. Adaptive interleaving vs measure-first open loop ==")
    for T in [3, 4, 6]:
        ens = sum(PRIOR[g] * policy_expected(g, 0, "ensemble", PRIOR, T=T)
                  for g in DEFAULT_G)
        print(f"T={T} ensemble ex-ante {fmt(ens)}")
        for batch, mm in [(2, 1), (4, 1), (2, 2)]:
            if T == 6 and (batch, mm) != (2, 2):
                continue
            val = adaptive_value(PRIOR, batch=batch, max_measures=mm, T=T)
            print(f"  adaptive batch={batch} max_measures={mm}: {fmt(val)}")
        for n in [4, 8]:
            vals = [policy_expected(g, n, "bmpc", PRIOR, T=T - 1)
                    for g in DEFAULT_G]
            print(f"  open-loop 1 interval n={n} then plan T-1: "
                  f"{fmt(sum(vals) / len(vals))}")


def table10():
    print("\n== 10. Value of shots: marginal gain and shot cost ==")
    means = {n: mean_min("bmpc", n)[0] for n in range(65)}
    inc = [means[n] - means[n - 1] for n in range(1, 65)]
    print("marginal gain per shot: "
          f"max {float(max(inc)):.6f} at n={inc.index(max(inc)) + 1}, "
          f"min {float(min(inc)):.6f}, "
          f"increases {sum(1 for i in range(1, len(inc)) if inc[i] > inc[i - 1])}"
          f"/{len(inc) - 1} steps (non-monotone)")
    for c in [F(1, 1000), F(1, 2000), F(1, 5000), F(1, 10000)]:
        best = max(means, key=lambda n: means[n] - c * n)
        print(f"shot cost {float(c):.4f}: optimal n={best}  "
              f"net {fmt(means[best] - c * best)}")


if __name__ == "__main__":
    table1()
    table2()
    table3()
    table4()
    table5()
    table6()
    table7()
    table8()
    table9()
    table10()
