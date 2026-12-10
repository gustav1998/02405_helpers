"""Checks against enumerated outcomes and analytic results, not notebook inputs."""

import itertools
import math
import unittest

import probability_calculators as pc


class CalculatorChecks(unittest.TestCase):
    def assertClose(self, actual, expected):
        self.assertTrue(math.isclose(actual, expected, rel_tol=1e-11, abs_tol=1e-12),
                        (actual, expected))

    def test_existing_binomial_events_against_enumeration(self):
        outcomes = list(itertools.product((0, 1), repeat=5))
        checks = {"exactly": lambda x: x == 2, "at_most": lambda x: x <= 2,
                  "less_than": lambda x: x < 2, "at_least": lambda x: x >= 2,
                  "greater_than": lambda x: x > 2, "between": lambda x: 2 <= x <= 4}
        for event, predicate in checks.items():
            expected = sum(predicate(sum(x)) for x in outcomes) / len(outcomes)
            self.assertClose(pc.binomial_probability(5, 0.5, event, 2,
                                                    4 if event == "between" else None), expected)

    def test_hypergeometric_against_all_samples(self):
        draws = list(itertools.combinations(range(7), 3))
        expected = sum(sum(x < 3 for x in draw) >= 2 for draw in draws) / len(draws)
        self.assertClose(pc.hypergeometric_probability(7, 3, 3, "at_least", 2), expected)

    def test_negative_binomial_final_trial_is_success(self):
        for r in (1, 2, 3):
            for t in range(r, 8):
                p = 0.4
                expected = 0.0
                for sequence in itertools.product((0, 1), repeat=t):
                    if sequence[-1] == 1 and sum(sequence) == r:
                        expected += math.prod(p if success else 1-p for success in sequence)
                self.assertClose(pc.negative_binomial_probability(r, p, "exactly", t,
                                                                  count="trials"), expected)
                self.assertClose(pc.negative_binomial_probability(r, p, "exactly", t-r,
                                                                  count="failures"), expected)

    def test_waiting_conventions_and_all_event_names(self):
        for event in ("exactly", "at_most", "less_than", "at_least", "greater_than", "between"):
            self.assertClose(pc.geometric_probability(0.25, event, 5, 8 if event == "between" else None),
                             pc.geometric_probability(0.25, event, 4, 7 if event == "between" else None,
                                                       count="failures"))
        self.assertClose(pc.geometric_probability(0.25, "greater_than", 5), 0.75**5)
        self.assertEqual(pc.geometric_probability(1, "exactly", 1), 1)
        self.assertEqual(pc.negative_binomial_probability(3, 1, "exactly", 0), 1)
        self.assertEqual(pc.geometric_probability(0.5, "between", -10, -1), 0)

    def test_small_tail_does_not_round_to_zero(self):
        self.assertClose(pc.poisson_probability(2, "at_least", 20),
                         sum(math.exp(-2) * 2**k / math.factorial(k) for k in range(20, 80)))
        self.assertGreater(pc.geometric_probability(0.5, "greater_than", 100), 0)
        self.assertEqual(pc.poisson_probability(0, "exactly", 0), 1)

    def test_waiting_moments(self):
        result = pc.waiting_time_moments(0.5, r=2)
        self.assertEqual(result["mean"], 4)
        self.assertEqual(result["variance"], 4)
        self.assertEqual(result["second_moment"], 20)
        self.assertEqual(pc.waiting_time_moments(0.5, r=2, count="failures")["mean"], 2)

    def test_multinomial_against_ordered_sequences(self):
        counts = (2, 1, 1)
        expected = sum(tuple(sequence.count(k) for k in range(3)) == counts
                       for sequence in itertools.product(range(3), repeat=4)) / 3**4
        self.assertClose(pc.multinomial_probability(counts, [1/3]*3), expected)

    def test_product_and_order_statistic_distribution(self):
        die = {x: 1/6 for x in range(1, 7)}
        joint = pc.independent_joint(die, die)
        products = pc.transform_distribution(joint, lambda pair: pair[0]*pair[1])
        self.assertClose(products[6], 4/36)
        extrema = pc.transform_distribution(joint, lambda pair: (max(pair), min(pair)))
        self.assertClose(extrema[(5, 2)], 2/36)
        self.assertClose(extrema[(3, 3)], 1/36)
        self.assertClose(sum(products.values()), 1)

    def test_dependent_joint_probabilities_not_factored(self):
        joint = {(0, 0): 0.5, (1, 1): 0.5}
        self.assertEqual(pc.discrete_probability(joint, lambda pair: pair[0] == pair[1]), 1)
        self.assertEqual(pc.discrete_probability(joint, lambda pair: pair[1] == 1,
                                                lambda pair: pair[0] == 1), 1)

    def test_discrete_transformed_moments_and_net_gain(self):
        pmf = {-1: 0.5, 3: 0.5}
        result = pc.discrete_moments(pmf)
        self.assertEqual(result["mean"], 1)
        self.assertEqual(result["second_moment"], 5)
        self.assertEqual(result["variance"], 4)
        self.assertEqual(pc.discrete_moments(pmf, lambda x: x**2)["mean"], 5)

    def test_matching_blocks_against_coin_sequences(self):
        joint = pc.independent_joint(pc.binomial_distribution(3, 0.5), pc.binomial_distribution(2, 0.5))
        expected = sum(sum(sequence[:3]) == sum(sequence[3:])
                       for sequence in itertools.product((0, 1), repeat=5)) / 2**5
        self.assertClose(pc.discrete_probability(joint, lambda pair: pair[0] == pair[1]), expected)

    def test_sample_size_search_handles_parity(self):
        # For p=3/4 the strict-majority probabilities for n=1,2,3 are
        # 3/4, 9/16, 27/32: checking only an assumed monotone curve is wrong.
        result = pc.binomial_sample_size(0.75, 0.8, lambda n: ("at_least", n//2 + 1, None), max_n=10)
        self.assertEqual(result["n"], 3)
        self.assertClose(result["probability"], 27/32)
        with self.assertRaises(ValueError):
            pc.binomial_sample_size(0, 0.5, lambda n: ("at_least", 1, None), max_n=10)

    def test_grouped_arrivals_against_enumeration(self):
        sequences = list(itertools.product((0, 1), repeat=4))
        for event, a, b, predicate in [
            ("greater_than", 6, None, lambda x: x > 6),
            ("exactly", 4, None, lambda x: x == 4),
            ("between", 4, 9, lambda x: 4 <= x <= 9),
            ("at_most", -1, None, lambda x: x <= -1),
        ]:
            result = pc.grouped_binomial_probability(4, 0.5, 3, event, a, b)
            expected = sum(predicate(3 * sum(s)) for s in sequences) / len(sequences)
            self.assertClose(result["exact_probability"], expected)
        result = pc.grouped_binomial_probability(162, 0.9, 2, "greater_than", 300)
        self.assertClose(result["normal_approximation"], pc.normal_approximation(162, .9, "at_least", 151)["approximation"])
        self.assertClose(result["sd"]**2, 4 * 162 * .9 * .1)
        self.assertIsNone(pc.grouped_binomial_probability(3, 1, 2, "exactly", 6)["normal_approximation"])

    def test_mixed_second_moments_with_dependent_variables(self):
        # X takes +/-1 equally, Y=2X: E[(X-Y)^2]=1.
        matrix = [[1, 2], [2, 4]]
        self.assertClose(pc.second_moment_linear_combination([1, -1], matrix), 1)
        self.assertClose(pc.second_moment_linear_combination([1, 1], [[3, 2], [2, 4]]), 11)
        for invalid in ([[1, 3], [3, 1]], [[1, 2], [0, 4]], [[1]]):
            with self.assertRaises(ValueError):
                pc.second_moment_linear_combination([1, 1], invalid)

    def test_conditional_success_positions(self):
        positions = list(itertools.combinations(range(8), 3))
        expected = sum(sum(i < 5 for i in subset) == 2 for subset in positions) / len(positions)
        self.assertClose(pc.hypergeometric_probability(8, 3, 5, "exactly", 2), expected)

    def test_normal_sample_search_labels_approximation(self):
        result = pc.binomial_sample_size(.55, .99, lambda n: ("at_least", n//2+1, None),
                                        max_n=600, method="normal")
        self.assertEqual(result["method"], "normal")
        self.assertEqual(result["n"], 537)
        self.assertLess(pc.binomial_probability(result["n"], .55, "at_least", result["n"]//2+1), .99)

    def test_bayes(self):
        result = pc.bayes_update({"GG": 1/3, "SS": 1/3, "GS": 1/3},
                                 {"GG": 1, "SS": 0, "GS": 0.5})
        self.assertClose(result["evidence_probability"], 0.5)
        self.assertClose(result["posterior"]["GG"], 2/3)

    def test_sum_scaling_and_average(self):
        result = pc.sum_moments([2, 4], [1, 3], [2, -1], constant=5)
        self.assertEqual(result["mean"], 5)
        self.assertEqual(result["variance"], 7)
        total = pc.normal_sum_approximation(100, 2, 3, 230, math.inf)
        average = pc.normal_sum_approximation(100, 2, 3, 2.3, math.inf, average=True)
        self.assertClose(total["z_lower"], 1)
        self.assertClose(total["approximation"], average["approximation"])
        corrected = pc.normal_sum_approximation(10, 2, 3, 20, 20, lattice_step=1)
        self.assertEqual(corrected["corrected_lower"], 19.5)
        self.assertEqual(corrected["corrected_upper"], 20.5)

    def test_finite_population_variance(self):
        result = pc.hypergeometric_approximation(20, 10, 10, "at_least", 5)
        self.assertClose(result["sd"]**2, 10 * 0.5 * 0.5 * 10/19)
        self.assertClose(result["exact_hypergeometric"], pc.hypergeometric_probability(20, 10, 10, "at_least", 5))

    def test_bounds_are_not_normal_estimates(self):
        result = pc.probability_bounds(10, 50, sd=8, nonnegative=True)
        self.assertEqual(result["markov_upper_bound"], 0.2)
        self.assertClose(result["chebyshev_upper_bound"], 0.04)

    def test_polynomial_density_analytic_moments(self):
        shape = lambda x: x*(1-x)
        c = pc.density_constant(shape, 0, 1)
        self.assertClose(c, 6)
        f = lambda x: c*shape(x)
        self.assertClose(pc.density_probability(f, 0, 1, -1, 0.5), 0.5)
        self.assertEqual(pc.density_probability(f, 0, 1, 0.5, 0.5), 0)
        self.assertClose(pc.density_expectation(f, 0, 1), 0.5)
        self.assertClose(pc.density_expectation(f, 0, 1, lambda x: x**2), 0.3)

    def test_infinite_support_and_divergent_second_moment(self):
        c = pc.density_constant(lambda x: x**-3, 1, math.inf)
        self.assertClose(c, 2)
        f = lambda x: c*x**-3
        self.assertClose(pc.density_expectation(f, 1, math.inf), 2)
        with self.assertRaises(ValueError):
            pc.density_expectation(f, 1, math.inf, lambda x: x**2)
        with self.assertRaises(ValueError):
            pc.density_expectation(lambda x: 1/(math.pi*(1+x*x)), -math.inf, math.inf)

    def test_invalid_models_and_undefined_conditioning(self):
        calls = [lambda: pc.poisson_probability(-1, "exactly", 0),
                 lambda: pc.geometric_probability(0, "exactly", 1),
                 lambda: pc.negative_binomial_probability(0, 0.5, "exactly", 1),
                 lambda: pc.geometric_probability(0.5, "exactly", 1, count="heads"),
                 lambda: pc.poisson_probability(1, "exactly", 0.5),
                 lambda: pc.multinomial_probability([1, 2], [0.2, 0.3]),
                 lambda: pc.discrete_moments({1: 0.4}),
                 lambda: pc.discrete_probability({0: 1}, lambda x: True, lambda x: x > 0),
                 lambda: pc.bayes_update({"A": 1}, {"A": 0}),
                 lambda: pc.sum_moments([1], [-1]),
                 lambda: pc.normal_sum_approximation(0, 1, 1),
                 lambda: pc.density_constant(lambda x: -1, 0, 1)]
        for call in calls:
            with self.assertRaises(ValueError):
                call()


if __name__ == "__main__":
    unittest.main()
