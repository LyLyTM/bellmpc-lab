import unittest
from fractions import Fraction as F

from bellmpc.core import (
    DEFAULT_G, adaptive_value, best_seq, expected_fidelity, fidelity,
    final_state, local_search_seq, pareto_frontier, policy_expected,
    policy_seq, posterior, probe_p, seq_table, step_state, uniform_prior,
)

PRIOR = uniform_prior()


def mean_over_g(policy, n, prior=PRIOR, **kw):
    return sum(policy_expected(g, n, policy, prior, **kw)
               for g in DEFAULT_G) / len(DEFAULT_G)


class TestDynamics(unittest.TestCase):
    def test_rotation_preserves_norm_without_dephasing(self):
        s = (F(1), F(0))
        for u in [F(1), F(1, 2), F(-1), F(1)]:
            s = step_state(s, F(3, 2), u, d=F(1))
        self.assertEqual(s[0] ** 2 + s[1] ** 2, 1)

    def test_idle_only_dephases(self):
        a, b = step_state((F(3, 5), F(4, 5)), F(2), F(0), d=F(9, 10))
        self.assertEqual((a, b), (F(3, 5), F(18, 25)))

    def test_fidelity_bounds(self):
        for g in DEFAULT_G:
            for v in seq_table(g).values():
                self.assertTrue(0 <= v <= 1)

    def test_oracle_pulses_late(self):
        # Dephasing makes idle-before-coherence free: oracle waits.
        seq = best_seq({F(1): F(1)}, gs=(F(1),))
        self.assertEqual(seq[:4], (F(0),) * 4)

    def test_no_decoherence_nominal_is_fragile(self):
        seq = policy_seq("nominal", PRIOR, 0, 0, d=F(1))
        self.assertLess(fidelity(seq, F(1, 2), d=F(1)), F(1, 5))
        tab = seq_table(F(1), d=F(1))
        best = max(tab.values())
        near = [q for q, v in tab.items() if v >= best - F(1, 1000)]
        self.assertGreater(len(near), 10)


class TestProbeAndPosterior(unittest.TestCase):
    def test_population_probe_monotone(self):
        ps = [probe_p(g) for g in DEFAULT_G]
        self.assertEqual(ps, sorted(ps))

    def test_coherence_probe_aliases_exactly(self):
        self.assertEqual(probe_p(F(1), kind="coherence"), F(9, 10))
        self.assertEqual(probe_p(F(4), kind="coherence"), F(9, 10))

    def test_posterior_sums_to_one_and_concentrates(self):
        post = posterior(PRIOR, 128, 46)  # near g=3/2 rate 0.36
        self.assertEqual(sum(post.values()), 1)
        self.assertEqual(max(post, key=post.get), F(3, 2))
        self.assertGreater(post[F(3, 2)], F(4, 5))

    def test_zero_shots_posterior_is_prior(self):
        self.assertEqual(posterior(PRIOR, 0, 0), PRIOR)


class TestPolicies(unittest.TestCase):
    def test_ensemble_seq_equals_nominal_seq_uniform_prior(self):
        self.assertEqual(policy_seq("ensemble", PRIOR, 0, 0),
                         policy_seq("nominal", PRIOR, 0, 0))

    def test_bmpc_dominates_ex_ante(self):
        # Tower property: exact posterior planning beats every policy
        # that uses the same or less information, ex ante.
        bmpc = mean_over_g("bmpc", 8)
        for pol in ["nominal", "ensemble", "robust", "ce"]:
            self.assertGreaterEqual(bmpc, mean_over_g(pol, 8))

    def test_ce_hurts_with_few_shots(self):
        self.assertLess(mean_over_g("ce", 2), mean_over_g("nominal", 2))
        self.assertGreater(mean_over_g("bmpc", 2),
                           mean_over_g("nominal", 2))

    def test_robust_trades_mean_for_min(self):
        nom = [policy_expected(g, 0, "nominal", PRIOR) for g in DEFAULT_G]
        rob = [policy_expected(g, 0, "robust", PRIOR) for g in DEFAULT_G]
        self.assertGreater(min(rob), min(nom))
        self.assertLess(sum(rob), sum(nom))

    def test_oracle_bounds_all(self):
        oracle = mean_over_g("oracle", 0)
        for pol in ["nominal", "ce", "bmpc"]:
            self.assertGreaterEqual(oracle, mean_over_g(pol, 32))

    def test_more_shots_help_bmpc_on_average(self):
        vals = [mean_over_g("bmpc", n) for n in [0, 4, 16, 64]]
        self.assertEqual(vals, sorted(vals))

    def test_marginal_shot_value_not_monotone(self):
        means = [mean_over_g("bmpc", n) for n in range(13)]
        inc = [means[i] - means[i - 1] for i in range(1, 13)]
        self.assertTrue(any(inc[i] > inc[i - 1]
                            for i in range(1, len(inc))))

    def test_ce_beats_bmpc_outside_support_low_side(self):
        self.assertGreater(policy_expected(F(1, 4), 16, "ce", PRIOR),
                           policy_expected(F(1, 4), 16, "bmpc", PRIOR))

    def test_stronger_probe_helps(self):
        weak = mean_over_g("bmpc", 8, kp=F(1, 4))
        strong = mean_over_g("bmpc", 8, kp=F(1))
        self.assertGreater(strong, weak)

    def test_coherence_alias_costs_at_large_g(self):
        g2 = (F(1, 2), F(1), F(2), F(4))
        pr2 = uniform_prior(g2)
        pop = policy_expected(F(4), 16, "bmpc", pr2, kind="population")
        coh = policy_expected(F(4), 16, "bmpc", pr2, kind="coherence")
        self.assertGreater(pop - coh, F(1, 20))


class TestPlanningApproximations(unittest.TestCase):
    def test_frontier_contains_oracle_seqs(self):
        front = pareto_frontier()
        for g in DEFAULT_G:
            self.assertIn(best_seq({g: F(1)}, gs=(g,)), front)

    def test_compression_full_equals_bmpc(self):
        full = mean_over_g("bmpc", 16)
        comp5 = mean_over_g("bmpc", 16, compress_m=5)
        self.assertEqual(full, comp5)
        comp1 = mean_over_g("bmpc", 16, compress_m=1)
        self.assertLess(comp1, full)

    def test_local_search_gap_exists(self):
        nom = policy_seq("nominal", PRIOR, 0, 0)
        post = posterior(PRIOR, 16, 16)
        glob = expected_fidelity(best_seq(post), post)
        loc = expected_fidelity(local_search_seq(post, nom), post)
        self.assertGreater(glob - loc, F(1, 50))

    def test_sensitivity_ratio_bounded(self):
        front = pareto_frontier()
        for g1 in DEFAULT_G:
            for g2 in DEFAULT_G:
                if g2 > g1:
                    mx = max(abs(seq_table(g1)[q] - seq_table(g2)[q])
                             for q in front)
                    self.assertLessEqual(mx, F(11, 10) * (g2 - g1))


class TestAdaptive(unittest.TestCase):
    def test_adaptive_beats_no_measure_tight_deadline(self):
        ens = sum(PRIOR[g] * policy_expected(g, 0, "ensemble", PRIOR, T=3)
                  for g in DEFAULT_G)
        val = adaptive_value(PRIOR, batch=4, max_measures=1, T=3)
        self.assertGreater(val, ens)

    def test_adaptive_equals_measure_first_open_loop(self):
        # Probe information is state-independent and measuring does not
        # disturb the state, so interleaving cannot beat measuring in
        # the first interval and then planning open-loop.
        val = adaptive_value(PRIOR, batch=4, max_measures=1, T=4)
        open_loop = sum(policy_expected(g, 4, "bmpc", PRIOR, T=3)
                        for g in DEFAULT_G) / len(DEFAULT_G)
        self.assertEqual(val, open_loop)

    def test_splitting_batches_costs_an_interval(self):
        one = adaptive_value(PRIOR, batch=4, max_measures=1, T=4)
        split = adaptive_value(PRIOR, batch=2, max_measures=2, T=4)
        self.assertGreater(one, split)


if __name__ == "__main__":
    unittest.main()
