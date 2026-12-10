"""Adjustable study calculators: Pitman Appendix 1 and reading through §4.1.

These compute a chosen model; they do not decide whether it fits a problem.
Discrete interval bounds are inclusive. Normal scale means standard deviation.
"""

from math import ceil, comb as choose, factorial, floor, fsum, inf, isclose, isfinite, perm as arrangements, sqrt
from numbers import Integral, Real
from collections.abc import Mapping
import warnings

from scipy.integrate import IntegrationWarning, quad
from scipy.stats import binom, hypergeom, multinomial, nbinom, norm, poisson
from scipy.stats import beta as beta_model, chi2, expon, gamma as gamma_model, uniform
from scipy.stats import betabinom
from math import exp
import numpy as np


def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer, not {value!r}.")


def _binomial_inputs(n, p):
    _integer(n, "n")
    if n < 0:
        raise ValueError("n must be nonnegative.")
    if not isinstance(p, Real) or not isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p must be between 0 and 1.")


def _bounds(event, a, b):
    """Convert the requested integer event to inclusive bounds."""
    _integer(a, "a")
    if event == "between":
        _integer(b, "b")
        if b < a:
            raise ValueError("For 'between', b must be at least a.")
        return a, b
    if b is not None:
        raise ValueError("Use b only for event='between'.")
    choices = {
        "exactly": (a, a),
        "at_most": (-inf, a),
        "less_than": (-inf, a - 1),
        "at_least": (a, inf),
        "greater_than": (a + 1, inf),
    }
    if event not in choices:
        raise ValueError("event must be exactly, at_most, less_than, at_least, greater_than or between.")
    return choices[event]


def Phi(z):
    """Standard normal CDF: P(Z <= z), not the density phi(z)."""
    return float(norm.cdf(z))


def phi(z):
    """Standard normal density at z. This is NOT P(Z = z)."""
    return float(norm.pdf(z))


def normal_quantile(probability):
    """Return z such that Phi(z) = probability; endpoints give infinities."""
    if not isinstance(probability, Real) or not 0 <= probability <= 1:
        raise ValueError("probability must be between 0 and 1.")
    return float(norm.ppf(probability))


def normal_probability(lower=-inf, upper=inf, *, mean=0, sd=1):
    """P(lower <= Y <= upper) for a normal variable; infinite tails allowed."""
    if not isfinite(mean) or not isfinite(sd) or sd <= 0:
        raise ValueError("mean must be finite and sd must be finite and positive.")
    if lower != lower or upper != upper or lower > upper:
        raise ValueError("Bounds must be ordered and not NaN.")
    if lower == upper:
        return 0.0
    lo, hi = (lower - mean) / sd, (upper - mean) / sd
    # In the upper tail, subtract survival functions to avoid 1 - nearly 1.
    result = norm.sf(lo) - norm.sf(hi) if lo >= 0 else norm.cdf(hi) - norm.cdf(lo)
    return float(result)


def binomial_probability(n, p, event, a, b=None):
    """Exact binomial model probability (computed numerically by SciPy).

    Example: binomial_probability(7, 1/6, 'exactly', 4).
    'between', a, b includes BOTH a and b. Integer thresholds are required.
    """
    _binomial_inputs(n, p)
    lo, hi = _bounds(event, a, b)
    lo, hi = max(0, lo), min(n, hi)
    if lo > hi:
        return 0.0
    if lo == 0 and hi == n:
        return 1.0
    if lo == hi:
        return float(binom.pmf(lo, n, p))
    if lo > n * p:
        return float(binom.sf(lo - 1, n, p) - binom.sf(hi, n, p))
    return float(binom.cdf(hi, n, p) - binom.cdf(lo - 1, n, p))


def hypergeometric_probability(N, G, n, event, a, b=None):
    """Probability of successes in n draws without replacement.

    N is population size; G is the number of successes in the population.
    Example: hypergeometric_probability(50, 20, 10, 'exactly', 4).
    Event names and inclusive 'between' bounds match binomial_probability.
    """
    for name, value in (("N", N), ("G", G), ("n", n)):
        _integer(value, name)
    if N < 0 or not 0 <= G <= N or not 0 <= n <= N:
        raise ValueError("Require N >= 0, 0 <= G <= N, and 0 <= n <= N.")
    lo, hi = _bounds(event, a, b)
    support_lo, support_hi = max(0, n - (N - G)), min(n, G)
    lo, hi = max(support_lo, lo), min(support_hi, hi)
    if lo > hi:
        return 0.0
    if lo == support_lo and hi == support_hi:
        return 1.0
    if lo == hi:
        return float(hypergeom.pmf(lo, N, G, n))
    if lo * N > n * G:
        return float(hypergeom.sf(lo - 1, N, G, n) - hypergeom.sf(hi, N, G, n))
    return float(hypergeom.cdf(hi, N, G, n) - hypergeom.cdf(lo - 1, N, G, n))


def normal_approximation(n, p, event, a, b=None):
    """Continuity-corrected binomial approximation with inspectable steps.

    Returns mean, sd, corrected boundaries, z scores, approximation and
    exact binomial comparison. The small-count flag is a heuristic, not
    an accuracy guarantee. Degenerate models have no normal approximation.
    """
    _binomial_inputs(n, p)
    if n == 0 or p in (0, 1):
        raise ValueError("Zero variance: use binomial_probability for n=0 or p=0/1.")
    lo, hi = _bounds(event, a, b)
    mean, sd = n * p, sqrt(n * p * (1 - p))
    lo, hi = max(0, lo), min(n, hi)
    if lo > hi:
        raise ValueError("Event is outside 0..n; its exact probability is 0.")
    lower = -inf if lo == 0 else lo - 0.5
    upper = inf if hi == n else hi + 0.5
    approx = normal_probability(lower, upper, mean=mean, sd=sd)
    exact = binomial_probability(n, p, event, a, b)
    return {
        "mean": mean,
        "sd": sd,
        "corrected_lower": lower,
        "corrected_upper": upper,
        "z_lower": (lower - mean) / sd,
        "z_upper": (upper - mean) / sd,
        "approximation": approx,
        "exact_binomial": exact,
        "absolute_error": abs(approx - exact),
        "small_expected_count": min(n * p, n * (1 - p)) < 10,
    }


def show_probability(value):
    print(f"Probability = {value:.10g}  ({100 * value:.6g}%)")


def show_approximation(result):
    for key in ("mean", "sd", "corrected_lower", "corrected_upper", "z_lower", "z_upper"):
        print(f"{key}: {result[key]:.8g}")
    print(f"Normal approximation: {result['approximation']:.10g}")
    print(f"Exact binomial check: {result['exact_binomial']:.10g}")
    print(f"Absolute error: {result['absolute_error']:.4g}")
    if result["small_expected_count"]:
        print("Small expected success/failure count: approximation may be poor; inspect the exact check.")


def _probability(value, name="probability", *, positive=False):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not isfinite(value) or not 0 <= value <= 1
            or (positive and value == 0)):
        interval = "(0, 1]" if positive else "[0, 1]"
        raise ValueError(f"{name} must be in {interval}.")


def _discrete_model_probability(model, event, a, b=None):
    """Evaluate integer events using PMF/CDF/SF without truncating a tail."""
    lo, hi = _bounds(event, a, b)
    support_lo, support_hi = model.support()
    lo, hi = max(lo, support_lo), min(hi, support_hi)
    if lo > hi:
        return 0.0
    if lo == hi:
        return float(model.pmf(lo))
    if lo > model.mean():
        result = model.sf(lo - 1) - model.sf(hi)
    else:
        result = model.cdf(hi) - model.cdf(lo - 1)
    return float(result)


def poisson_probability(rate, event, a, b=None):
    """Poisson count; rate is the expected count in the observed interval/area.

    Multiply a per-unit rate by exposure before calling. Supports rate=0.
    Integer event names and inclusive intervals match the binomial calculator.
    """
    if isinstance(rate, bool) or not isinstance(rate, Real) or not isfinite(rate) or rate < 0:
        raise ValueError("rate must be finite and nonnegative.")
    return _discrete_model_probability(poisson(rate), event, a, b)


def negative_binomial_probability(r, p, event, a, b=None, *, count="failures"):
    """Independent Bernoulli trials until the rth success, for 0 < p <= 1.

    count='failures' matches Pitman: F >= 0, P(F=f)=C(f+r-1,r-1)p^r(1-p)^f.
    count='trials' counts T=F+r, INCLUDING the final successful trial.
    """
    _integer(r, "r")
    if r < 1:
        raise ValueError("r must be positive.")
    _probability(p, "p", positive=True)
    if count not in ("failures", "trials"):
        raise ValueError("count must be 'failures' or 'trials'.")
    return _discrete_model_probability(nbinom(r, p, loc=r if count == "trials" else 0), event, a, b)


def geometric_probability(p, event, a, b=None, *, count="trials"):
    """First-success waiting time. Default counts trials, including success.

    count='failures' starts at zero. Requires independent constant-p trials;
    it is not a model for ordinary card draws without replacement.
    """
    return negative_binomial_probability(1, p, event, a, b, count=count)


def waiting_time_moments(p, r=1, *, count="trials"):
    """Mean, variance, SD and second moment of a first/rth-success wait."""
    negative_binomial_probability(r, p, "at_least", 0, count=count)
    mean = r / p if count == "trials" else r * (1 - p) / p
    variance = r * (1 - p) / p**2
    return {"mean": mean, "variance": variance, "sd": sqrt(variance),
            "second_moment": variance + mean**2}


def multinomial_probability(counts, probabilities):
    """Exact category counts in independent trials; counts must sum to n.

    Enter all categories (including any 'other' category); probabilities sum to 1.
    """
    counts, probabilities = list(counts), list(probabilities)
    if not counts or len(counts) != len(probabilities):
        raise ValueError("Use equally sized, nonempty counts and probabilities.")
    for k in counts:
        _integer(k, "count")
        if k < 0:
            raise ValueError("Counts must be nonnegative.")
    for p in probabilities:
        _probability(p)
    if not isclose(fsum(probabilities), 1, rel_tol=0, abs_tol=1e-10):
        raise ValueError("Category probabilities must sum to 1.")
    return float(multinomial.pmf(counts, sum(counts), probabilities))


def _distribution(distribution):
    if not isinstance(distribution, Mapping) or not distribution:
        raise ValueError("Use a nonempty dictionary {outcome: probability}.")
    for p in distribution.values():
        _probability(p)
    if not isclose(fsum(distribution.values()), 1, rel_tol=0, abs_tol=1e-10):
        raise ValueError("Probabilities must sum to 1; include the complete distribution.")
    return distribution


def discrete_probability(distribution, event, condition=None):
    """P(event) or P(event | condition) for a COMPLETE finite distribution.

    event and condition are functions of the outcome, e.g. lambda x: x >= 2.
    Joint outcomes can be tuples, e.g. lambda pair: pair[0] == pair[1].
    Zero-probability conditioning events are rejected.
    """
    distribution = _distribution(distribution)
    selected = [(x, p) for x, p in distribution.items()
                if condition is None or condition(x)]
    denominator = fsum(p for _, p in selected)
    if denominator == 0:
        raise ValueError("The conditioning event has probability zero.")
    return fsum(p for x, p in selected if event(x)) / denominator


def transform_distribution(distribution, function):
    """Collect probabilities for Y=g(X), or a function of a joint tuple.

    Equal transformed values are merged; the output remains a full PMF.
    """
    distribution = _distribution(distribution)
    groups = {}
    for x, p in distribution.items():
        if p == 0:
            continue
        y = function(x)
        groups.setdefault(y, []).append(p)
    return {y: fsum(probabilities) for y, probabilities in groups.items()}


def discrete_moments(distribution, function=lambda x: x):
    """Mean, second moment, variance and SD of g(X) from a finite PMF.

    For joint data use e.g. function=lambda pair: pair[0] * pair[1].
    """
    transformed = transform_distribution(distribution, function)
    for y in transformed:
        if isinstance(y, bool) or not isinstance(y, Real) or not isfinite(y):
            raise ValueError("The values whose moments are calculated must be finite numbers.")
    mean = fsum(y * p for y, p in transformed.items())
    second = fsum(y**2 * p for y, p in transformed.items())
    variance = fsum((y - mean)**2 * p for y, p in transformed.items())
    return {"mean": mean, "second_moment": second, "variance": variance, "sd": sqrt(variance)}


def independent_joint(distribution_x, distribution_y):
    """Build {(x,y): P(X=x)P(Y=y)} ONLY when independence is justified.

    For dependent variables, enter their actual joint probabilities instead.
    """
    _distribution(distribution_x)
    _distribution(distribution_y)
    return {(x, y): px * py for x, px in distribution_x.items()
            for y, py in distribution_y.items()}


def binomial_distribution(n, p):
    """Complete finite PMF for tabulation, transformations and joint events."""
    _binomial_inputs(n, p)
    return {k: float(binom.pmf(k, n, p)) for k in range(n + 1)}


def binomial_sample_size(p, target_probability, event_for_n, *, min_n=1, max_n=10000,
                         method="exact"):
    """First n in a bounded search meeting a binomial probability target.

    event_for_n(n) returns (event, a, b), using the usual integer event names.
    For a strict majority: lambda n: ('at_least', n//2 + 1, None).
    method='exact' (default) or 'normal' (continuity corrected). Checks EVERY n:
    integer thresholds can make
    the probability nonmonotone. A normal result is an approximation, not an
    exact guarantee; verify the chosen n with binomial_probability.
    """
    _binomial_inputs(min_n, p)
    _integer(max_n, "max_n")
    _probability(target_probability, "target_probability", positive=True)
    if min_n < 1 or max_n < min_n:
        raise ValueError("Require 1 <= min_n <= max_n.")
    if method not in ("exact", "normal"):
        raise ValueError("method must be 'exact' or 'normal'.")
    if method == "normal" and p in (0, 1):
        raise ValueError("Zero variance: use method='exact'.")
    for n in range(min_n, max_n + 1):
        event, a, b = event_for_n(n)
        if method == "exact":
            probability = binomial_probability(n, p, event, a, b)
        else:
            lo, hi = _bounds(event, a, b)
            probability = (0.0 if max(0, lo) > min(n, hi) else
                           normal_approximation(n, p, event, a, b)["approximation"])
        if probability >= target_probability:
            return {"n": n, "probability": probability, "method": method}
    raise ValueError(f"No qualifying size found in {min_n}..{max_n}; increase max_n or check the target/model.")


def grouped_binomial_probability(n_groups, p, group_size, event, a, b=None):
    """People/items arriving in independent equal-sized all-or-none groups.

    If Y~Bin(n_groups,p), total X=group_size*Y. Thresholds describe X.
    Correct the integer bounds for Y, rather than applying a width-one
    continuity correction to X. Returns exact and normal results.
    """
    _binomial_inputs(n_groups, p)
    _integer(group_size, "group_size")
    if group_size < 1:
        raise ValueError("group_size must be positive.")
    lo, hi = _bounds(event, a, b)
    lo, hi = max(0, lo), min(n_groups * group_size, hi)
    group_lo, group_hi = ceil(lo / group_size), floor(hi / group_size)
    result = {"mean": group_size * n_groups * p,
              "sd": group_size * sqrt(n_groups * p * (1-p)),
              "groups_lower": group_lo, "groups_upper": group_hi,
              "exact_probability": 0.0, "normal_approximation": None}
    if group_lo > group_hi:
        result["normal_approximation"] = 0.0
        return result
    result["exact_probability"] = binomial_probability(n_groups, p, "between", group_lo, group_hi)
    if n_groups > 0 and p not in (0, 1):
        result["normal_approximation"] = normal_approximation(n_groups, p, "between", group_lo, group_hi)["approximation"]
    return result


def second_moment_linear_combination(coefficients, moment_matrix):
    """E[(sum a_i X_i)^2] from M[i][j]=E(X_i X_j), no independence required.

    Diagonal entries are E(X_i^2), NOT variances. A moment matrix must be
    symmetric and positive semidefinite. This also checks supplied mixed moments.
    """
    a = np.asarray(coefficients, dtype=float)
    matrix = np.asarray(moment_matrix, dtype=float)
    if a.ndim != 1 or a.size == 0 or matrix.shape != (a.size, a.size):
        raise ValueError("Use a nonempty coefficient vector and matching square moment matrix.")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(matrix)):
        raise ValueError("All coefficients and moments must be finite.")
    tolerance = 1e-10 * max(1.0, float(np.max(np.abs(matrix))))
    if not np.allclose(matrix, matrix.T, rtol=0, atol=tolerance):
        raise ValueError("The moment matrix must be symmetric.")
    if np.min(np.linalg.eigvalsh(matrix)) < -tolerance:
        raise ValueError("Supplied second/mixed moments are inconsistent (matrix is not positive semidefinite).")
    return max(0.0, float(a @ matrix @ a))


def show_joint_distribution(distribution, *, x_label="X", y_label="Y"):
    """Display a complete finite joint PMF as rows Y, columns X, including zeros."""
    _distribution(distribution)
    if any(not isinstance(pair, tuple) or len(pair) != 2 for pair in distribution):
        raise ValueError("Joint outcomes must be tuples (x,y).")
    xs = sorted({pair[0] for pair in distribution})
    ys = sorted({pair[1] for pair in distribution})
    width = max(12, max(len(str(value)) + 2 for value in xs + ys))
    print(f"Rows: {y_label}; columns: {x_label}")
    print("".ljust(width) + "".join(str(x).rjust(width) for x in xs))
    for y in ys:
        print(str(y).ljust(width) + "".join(f"{distribution.get((x,y), 0):.6g}".rjust(width) for x in xs))
    print(f"Total probability: {fsum(distribution.values()):.10g}")


def bayes_update(priors, likelihoods):
    """Bayes over mutually exclusive, exhaustive cases.

    Dictionaries use identical case labels. likelihoods[label]=P(evidence|case).
    Returns the evidence probability and a dictionary of posterior probabilities.
    """
    _distribution(priors)
    if not isinstance(likelihoods, Mapping) or set(priors) != set(likelihoods):
        raise ValueError("Priors and likelihoods must have the same case labels.")
    for p in likelihoods.values():
        _probability(p, "likelihood")
    weighted = {case: p * likelihoods[case] for case, p in priors.items()}
    evidence = fsum(weighted.values())
    if evidence == 0:
        raise ValueError("The evidence has probability zero under these cases.")
    return {"evidence_probability": evidence,
            "posterior": {case: weight / evidence for case, weight in weighted.items()}}


def sum_moments(means, variances, coefficients=None, *, constant=0):
    """Moments of constant + sum(a_i X_i), ASSUMING independent X_i.

    Repeating the same random variable does not create independent copies.
    For dependent variables, covariance terms must be supplied separately.
    """
    means, variances = list(means), list(variances)
    coefficients = [1] * len(means) if coefficients is None else list(coefficients)
    if not means or not len(means) == len(variances) == len(coefficients):
        raise ValueError("Use equally sized, nonempty means, variances and coefficients.")
    for value in [*means, *variances, *coefficients, constant]:
        if not isinstance(value, Real) or not isfinite(value):
            raise ValueError("All inputs must be finite numbers.")
    if any(v < 0 for v in variances):
        raise ValueError("Variances must be nonnegative.")
    mean = constant + fsum(a * m for a, m in zip(coefficients, means))
    variance = fsum(a**2 * v for a, v in zip(coefficients, variances))
    return {"mean": mean, "variance": variance, "sd": sqrt(variance),
            "second_moment": variance + mean**2}


def normal_sum_approximation(n, mean, sd, lower=-inf, upper=inf, *,
                             average=False, lattice_step=None):
    """Normal approximation for a sum or average of n iid observations.

    Bounds are INCLUSIVE. mean/sd describe ONE observation.
    For continuous data leave lattice_step=None (no continuity correction).
    For a lattice-valued sum, supply its spacing (usually 1) and align bounds
    to that lattice. For an average of integer observations use spacing 1/n.
    The helper does not assess whether the CLT is accurate for your model.
    """
    _integer(n, "n")
    if n < 1 or not isfinite(mean) or not isfinite(sd) or sd <= 0:
        raise ValueError("Require n >= 1, a finite mean and a positive finite sd.")
    if lower != lower or upper != upper or lower > upper:
        raise ValueError("Bounds must be ordered and not NaN.")
    if lattice_step is not None and (not isfinite(lattice_step) or lattice_step <= 0):
        raise ValueError("lattice_step must be positive and finite.")
    target_mean = mean if average else n * mean
    target_sd = sd / sqrt(n) if average else sd * sqrt(n)
    correction = 0 if lattice_step is None else lattice_step / 2
    lo, hi = lower - correction, upper + correction
    return {"mean": target_mean, "sd": target_sd,
            "corrected_lower": lo, "corrected_upper": hi,
            "z_lower": (lo - target_mean) / target_sd,
            "z_upper": (hi - target_mean) / target_sd,
            "approximation": normal_probability(lo, hi, mean=target_mean, sd=target_sd)}


def hypergeometric_approximation(N, G, n, event, a, b=None):
    """Normal approximation with finite population correction and exact check."""
    exact = hypergeometric_probability(N, G, n, event, a, b)
    if N <= 1:
        raise ValueError("No positive-variance approximation for N <= 1.")
    p = G / N
    mean = n * p
    variance = n * p * (1 - p) * (N - n) / (N - 1)
    if variance == 0:
        raise ValueError("Zero variance: use hypergeometric_probability.")
    lo, hi = _bounds(event, a, b)
    support_lo, support_hi = max(0, n - (N - G)), min(n, G)
    lo, hi = max(lo, support_lo), min(hi, support_hi)
    if lo > hi:
        raise ValueError("Event is outside the support; its exact probability is 0.")
    lower = -inf if lo == support_lo else lo - 0.5
    upper = inf if hi == support_hi else hi + 0.5
    sd = sqrt(variance)
    approx = normal_probability(lower, upper, mean=mean, sd=sd)
    return {"mean": mean, "sd": sd, "corrected_lower": lower, "corrected_upper": upper,
            "z_lower": (lower - mean) / sd, "z_upper": (upper - mean) / sd,
            "approximation": approx, "exact_hypergeometric": exact,
            "absolute_error": abs(approx - exact)}


def probability_bounds(mean, threshold, *, sd=None, nonnegative=False):
    """Bounds on an upper tail, not estimates of the actual probability.

    Markov for nonnegative X; Chebyshev via {|X-mean| >= threshold-mean}.
    The Chebyshev entry is the two-sided bound used for a one-sided event.
    """
    if not isfinite(mean) or not isfinite(threshold) or threshold <= mean:
        raise ValueError("threshold must be finite and greater than the finite mean.")
    result = {}
    if nonnegative:
        if mean < 0 or threshold <= 0:
            raise ValueError("A nonnegative variable requires mean >= 0 and threshold > 0.")
        result["markov_upper_bound"] = min(1.0, mean / threshold)
    if sd is not None:
        if not isfinite(sd) or sd < 0:
            raise ValueError("sd must be finite and nonnegative.")
        result["chebyshev_upper_bound"] = min(1.0, (sd / (threshold - mean))**2)
    if not result:
        raise ValueError("Supply sd or justify nonnegative=True to calculate a bound.")
    return result


def _integral(function, lower, upper):
    """Reject integration warnings rather than reporting a divergent moment."""
    if lower != lower or upper != upper or lower >= upper:
        raise ValueError("Integration bounds must be ordered and not NaN.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", IntegrationWarning)
            result, error = quad(function, lower, upper, epsabs=1e-10, epsrel=1e-10, limit=200)
    except IntegrationWarning as exc:
        raise ValueError("Integral did not converge reliably; check support, singularities and moment existence.") from exc
    if not isfinite(result) or not isfinite(error):
        raise ValueError("Integral is not finite.")
    return result


def density_constant(shape, support_lower, support_upper):
    """Find c for f(x)=c*shape(x) on the supplied support, by quadrature.

    The shape must be nonnegative throughout the support; this is a model
    assumption the numerical integration cannot prove for an arbitrary function.
    """
    def checked(x):
        value = shape(x)
        if not isfinite(value) or value < 0:
            raise ValueError("Density shape must be finite and nonnegative at integration points.")
        return value
    area = _integral(checked, support_lower, support_upper)
    if area <= 0:
        raise ValueError("Density shape must have a positive, finite integral.")
    return 1 / area


def density_probability(density, support_lower, support_upper, lower=-inf, upper=inf):
    """Numerically integrate a normalized density over an interval.

    Bounds are clipped to the support. Verify normalization first with
    density_constant; point events have zero probability.
    """
    if support_lower >= support_upper or lower != lower or upper != upper or lower > upper:
        raise ValueError("Support and probability bounds must be ordered and not NaN.")
    lo, hi = max(support_lower, lower), min(support_upper, upper)
    if lo >= hi:
        return 0.0
    def checked(x):
        value = density(x)
        if not isfinite(value) or value < 0:
            raise ValueError("Density must be finite and nonnegative at integration points.")
        return value
    probability = _integral(checked, lo, hi)
    if not -1e-10 <= probability <= 1 + 1e-10:
        raise ValueError("Integrated probability is outside [0,1]; check normalization.")
    return min(1.0, max(0.0, probability))


def density_expectation(density, support_lower, support_upper, function=lambda x: x):
    """E[g(X)] by quadrature; raises if absolute integrability cannot be verified.

    For heavy tails, calculate first and second moments separately: a finite
    mean need not imply a finite variance. Analytic convergence checks remain
    necessary; numerical quadrature cannot prove existence for every function.
    """
    def integrand(x):
        value = density(x)
        if not isfinite(value) or value < 0:
            raise ValueError("Density must be finite and nonnegative at integration points.")
        return function(x) * value
    _integral(lambda x: abs(integrand(x)), support_lower, support_upper)
    return _integral(integrand, support_lower, support_upper)


def show_moments(result):
    for key in ("mean", "second_moment", "variance", "sd"):
        if key in result:
            print(f"{key}: {result[key]:.10g}")


def show_distribution(distribution):
    _distribution(distribution)
    print("Value                 Probability")
    for x, p in sorted(distribution.items(), key=lambda item: item[0]):
        print(f"{str(x):<21} {p:.10g}")
    print(f"Total                 {fsum(distribution.values()):.10g}")


def show_normal_result(result):
    """Print a general normal approximation, with an exact check if supplied."""
    for key in ("mean", "sd", "corrected_lower", "corrected_upper", "z_lower", "z_upper"):
        print(f"{key}: {result[key]:.8g}")
    print(f"Normal approximation: {result['approximation']:.10g}")
    for key in ("exact_hypergeometric", "absolute_error"):
        if key in result:
            print(f"{key}: {result[key]:.10g}")


def continuous_model(name, **parameters):
    """Frozen continuous model with explicit course-facing parameter names.

    normal(mean,sd), uniform(lower,upper), exponential(rate), gamma(shape,rate),
    beta(alpha,beta), chi_square(df). Gamma/exponential use RATE, never scale.
    The returned model supplies pdf/cdf/sf/ppf/mean/var/std. All parameters
    must be supplied; unknown names are rejected rather than silently ignored.
    """
    fields = {"normal": {"mean", "sd"}, "uniform": {"lower", "upper"},
              "exponential": {"rate"}, "gamma": {"shape", "rate"},
              "beta": {"alpha", "beta"}, "chi_square": {"df"}}
    if name not in fields or set(parameters) != fields[name]:
        raise ValueError(f"Use one of these models with exactly its named inputs: {fields}")
    if any(not isinstance(v, Real) or not isfinite(v) for v in parameters.values()):
        raise ValueError("Model parameters must be finite real numbers.")
    p = parameters
    if name == "normal":
        if p["sd"] <= 0:
            raise ValueError("sd must be positive.")
        return norm(loc=p["mean"], scale=p["sd"])
    if name == "uniform":
        if p["upper"] <= p["lower"]:
            raise ValueError("Require lower < upper.")
        return uniform(loc=p["lower"], scale=p["upper"]-p["lower"])
    if any(v <= 0 for v in p.values()):
        raise ValueError("Shape, rate and degrees-of-freedom parameters must be positive.")
    if name == "exponential":
        return expon(scale=1/p["rate"])
    if name == "gamma":
        return gamma_model(a=p["shape"], scale=1/p["rate"])
    if name == "beta":
        return beta_model(a=p["alpha"], b=p["beta"])
    return chi2(df=p["df"])


def continuous_interval(model, lower=-inf, upper=inf):
    """Interval probability for a continuous model; use SF in the upper tail."""
    if lower != lower or upper != upper or lower > upper:
        raise ValueError("Require ordered bounds, neither NaN.")
    if lower == upper:
        return 0.0
    if model.cdf(lower) > 0.5:
        return float(model.sf(lower)-model.sf(upper))
    return float(model.cdf(upper)-model.cdf(lower))


def transformed_cdf(model, value, inverse, *, increasing=True):
    """CDF of a strictly monotone transformation on the input support.

    inverse(value) must exist on this output value. Handle values outside the
    transformed support explicitly. For nonmonotone maps (e.g. squaring across
    zero), split into branches instead: P(X^2<=z)=P(-sqrt(z)<=X<=sqrt(z)).
    """
    cutoff = inverse(value)
    return float(model.cdf(cutoff) if increasing else model.sf(cutoff))


def independent_sum_probability(model_x, model_y, lower=-inf, upper=inf):
    """P(lower<=X+Y<=upper) by integrating f_X(x)*P(lower-x<=Y<=upper-x).

    X,Y must be independent continuous variables. Models need pdf/support/cdf/sf.
    Numerical integration is a check, not a derivation of the convolution.
    """
    if lower != lower or upper != upper or lower > upper:
        raise ValueError("Require ordered bounds, neither NaN.")
    lo, hi = model_x.support()
    # Split at shifted support boundaries to avoid integrating across kinks.
    ylo, yhi = model_y.support()
    points = sorted({lo, hi} | {bound-edge for bound in (lower, upper)
                              for edge in (ylo, yhi) if isfinite(bound) and isfinite(edge)
                              and lo < bound-edge < hi})
    return float(fsum(_integral(lambda x: model_x.pdf(x)*continuous_interval(
        model_y, lower-x, upper-x), a, b) for a, b in zip(points, points[1:])))


def joint_density_integral(density, x_lower, x_upper, y_lower, y_upper,
                           function=lambda x, y: 1.0):
    """Integrate g(x,y)f(x,y) over a region; inner bounds may depend on x.

    Bounds y_lower/y_upper are numbers or callbacks of x. Use g=1 for a
    probability or normalization check, g=x*y for a mixed moment. Supply the
    actual support in the limits. A full-support integral must equal 1 before
    interpreting subregion integrals as probabilities. Smooth, integrable
    functions are expected; quadrature cannot prove global integrability.
    """
    def inner(x):
        lo = y_lower(x) if callable(y_lower) else y_lower
        hi = y_upper(x) if callable(y_upper) else y_upper
        if lo != lo or hi != hi:
            raise ValueError("Inner bounds cannot be NaN.")
        if lo >= hi:
            return 0.0
        def weighted(y):
            f = density(x, y)
            if not isfinite(f) or f < 0:
                raise ValueError("Density must be finite and nonnegative at integration points.")
            return function(x, y)*f
        return _integral(weighted, lo, hi)
    return _integral(inner, x_lower, x_upper)


def conditional_y_summary(density, x, y_lower, y_upper, lower=-inf, upper=inf):
    """Conditional mean/variance and interval probability of Y given X=x.

    Supply a normalized joint density and Y's support at this particular x.
    Conditions through f_X(x), not P(X=x), which is zero for a continuous X.
    """
    if not isfinite(x):
        raise ValueError("Conditioning value x must be finite.")
    marginal = _integral(lambda y: density(x, y), y_lower, y_upper)
    if marginal <= 0:
        raise ValueError("Conditional density requires a positive marginal density.")
    conditional = lambda y: density(x, y)/marginal
    mean = density_expectation(conditional, y_lower, y_upper)
    variance = density_expectation(conditional, y_lower, y_upper, lambda y: (y-mean)**2)
    return {"marginal_density_x": marginal, "mean": mean, "variance": variance,
            "sd": sqrt(variance), "probability": density_probability(
                conditional, y_lower, y_upper, lower, upper)}


def normal_linear_combination(means, covariance, coefficients, *, constant=0,
                              lower=-inf, upper=inf):
    """Exact normal result ONLY for jointly normal inputs; covariance includes dependence.

    The covariance diagonal holds variances. Without joint normality, mean and
    variance remain valid but normal tail probabilities need other justification.
    """
    m, c, a = np.asarray(means, float), np.asarray(covariance, float), np.asarray(coefficients, float)
    if m.ndim != 1 or a.shape != m.shape or not m.size or c.shape != (m.size, m.size):
        raise ValueError("Supply matching mean/coefficient vectors and a square covariance matrix.")
    if not np.all(np.isfinite(m)) or not np.all(np.isfinite(a)) or not isfinite(constant):
        raise ValueError("Means, coefficients and constant must be finite.")
    variance = second_moment_linear_combination(a, c)
    mean = float(constant + a @ m)
    if lower != lower or upper != upper or lower > upper:
        raise ValueError("Require ordered probability bounds.")
    probability = (float(lower <= mean <= upper) if variance == 0 else
                   continuous_interval(norm(loc=mean, scale=sqrt(variance)), lower, upper))
    return {"mean": mean, "variance": variance, "sd": sqrt(variance), "probability": probability}


def conditional_normal(mean_x, mean_y, sd_x, sd_y, rho, x, *, lower=-inf, upper=inf):
    """Y|X=x for a nonsingular BIVARIATE normal pair, with explicit SD inputs."""
    if any(not isfinite(v) for v in (mean_x, mean_y, sd_x, sd_y, rho, x)):
        raise ValueError("All parameters must be finite.")
    if sd_x <= 0 or sd_y <= 0 or abs(rho) >= 1:
        raise ValueError("Require positive SDs and -1 < rho < 1 (nonsingular model).")
    mean = mean_y + rho * sd_y/sd_x * (x-mean_x)
    variance = sd_y**2*(1-rho**2)
    return {"mean": mean, "variance": variance, "sd": sqrt(variance),
            "probability": continuous_interval(norm(loc=mean, scale=sqrt(variance)), lower, upper)}


def bivariate_normal_probability(mean_x, mean_y, sd_x, sd_y, rho, *,
                                  lower_x=-inf, upper_x=inf,
                                  lower_y=-inf, upper_y=inf):
    """Bivariate normal region probability, including sloping Y bounds.

    Y bounds may be numbers or functions of x, e.g. lower_y=lambda x: x/2.
    Uses one-dimensional integration of f_X(x)*P(Y in bounds|X=x).
    Joint normality and -1<rho<1 are required. For piecewise boundaries split
    the x integral at breakpoints. The independent-normal angle method can
    give an analytic answer; this is a numerical check of the stated region.
    """
    conditional_normal(mean_x, mean_y, sd_x, sd_y, rho, mean_x)
    def integrand(x):
        lo = lower_y(x) if callable(lower_y) else lower_y
        hi = upper_y(x) if callable(upper_y) else upper_y
        if lo != lo or hi != hi:
            raise ValueError("Y bounds cannot be NaN.")
        if lo >= hi:
            return 0.0
        probability = conditional_normal(mean_x, mean_y, sd_x, sd_y, rho,
                                          x, lower=lo, upper=hi)["probability"]
        return norm.pdf(x, loc=mean_x, scale=sd_x)*probability
    if lower_x == upper_x:
        return 0.0
    return _integral(integrand, lower_x, upper_x)


def score_exam(answers, answer_key, *, correct_points=5, wrong_points=-1):
    """Score AFTER a mock; dictionaries map question IDs to options 1..5.

    None, 6 or absent answer means unanswered. Enter a checked official key;
    no exam solutions are bundled. These default points match 2024/25, not
    a verified 2026 rule. This function does not infer a grade/pass threshold.
    """
    if not answer_key or set(answers)-set(answer_key):
        raise ValueError("Supply a nonempty key containing all answered question IDs.")
    valid = lambda v: isinstance(v, Integral) and not isinstance(v, bool) and 1 <= v <= 5
    if any(not valid(v) for v in answer_key.values()):
        raise ValueError("Key entries must be option numbers 1..5.")
    correct, wrong, blank = [], [], []
    for question, key in answer_key.items():
        answer = answers.get(question)
        if answer is None or answer == 6:
            blank.append(question)
        elif not valid(answer):
            raise ValueError("Answers must be options 1..5, 6 or None.")
        elif answer == key:
            correct.append(question)
        else:
            wrong.append(question)
    return {"score": len(correct)*correct_points + len(wrong)*wrong_points,
            "correct": len(correct), "wrong": len(wrong), "unanswered": len(blank),
            "review_questions": wrong+blank}


def hazard_lifetime(hazard, t, *, survived_to=0):
    """Survival, density and conditional survival from a nonnegative hazard.

    Assumes a continuous nonnegative lifetime and no initial atom. For a proper
    finite lifetime the cumulative hazard must diverge as t tends to infinity;
    finite numerical integration cannot establish that global condition.
    """
    if not isfinite(t) or not isfinite(survived_to) or not 0 <= survived_to <= t:
        raise ValueError("Require finite 0 <= survived_to <= t.")
    def checked(u):
        value = hazard(u)
        if not isfinite(value) or value < 0:
            raise ValueError("Hazard must be finite and nonnegative at evaluation points.")
        return value
    cumulative = _integral(checked, 0, t) if t > 0 else 0.0
    remaining = _integral(checked, survived_to, t) if survived_to < t else 0.0
    survival = exp(-cumulative)
    return {"cumulative_hazard": cumulative, "hazard": checked(t),
            "survival": survival, "density": checked(t)*survival,
            "conditional_survival": exp(-remaining)}


def order_statistic_probability(model, n, k, lower=-inf, upper=inf):
    """Interval probability of kth SMALLEST among n iid continuous observations.

    F(X_(k)) is beta(k,n+1-k); model is a frozen continuous model with cdf.
    k=1 is the minimum and k=n the maximum. Independence and identical input
    distributions are required. No lattice/continuity correction is used.
    """
    _integer(n, "n")
    _integer(k, "k")
    if not 1 <= k <= n:
        raise ValueError("Require integers 1 <= k <= n.")
    if lower != lower or upper != upper or lower > upper:
        raise ValueError("Require ordered probability bounds, neither NaN.")
    return continuous_interval(beta_model(k, n+1-k), float(model.cdf(lower)), float(model.cdf(upper)))


def order_statistic_density(model, n, k, x):
    """Density of kth smallest iid continuous observation, NOT a point probability."""
    _integer(n, "n")
    _integer(k, "k")
    if not 1 <= k <= n or not isfinite(x):
        raise ValueError("Require 1 <= k <= n and finite x.")
    return float(beta_model.pdf(model.cdf(x), k, n+1-k)*model.pdf(x))


def independent_function_density(model_x, model_y, z, *, operation="product"):
    """Numerical density of XY or X/Y for independent continuous inputs.

    Product: integral fX(x)fY(z/x)/|x| dx. Ratio X/Y: integral
    |y|fX(zy)fY(y)dy. Supports come from the supplied frozen models. Splits
    at zero and finite support boundaries; quadrature may reject singular or
    divergent densities. For a product at z=0 take an analytic limit instead.
    This evaluates a density, NOT P(Z=z) or an interval probability.
    """
    if operation not in ("product", "ratio") or not isfinite(z):
        raise ValueError("Use operation='product' or 'ratio', and finite z.")
    if operation == "product" and z == 0:
        raise ValueError("For a product density at zero, derive the limit analytically.")
    if operation == "product":
        lo, hi = model_x.support()
        bounds = [z/v for v in model_y.support() if isfinite(v) and v != 0]
        integrand = lambda x: float(model_x.pdf(x)*model_y.pdf(z/x)/abs(x)) if x else 0.0
    else:
        lo, hi = model_y.support()
        bounds = [v/z for v in model_x.support() if isfinite(v)] if z else []
        integrand = lambda y: float(abs(y)*model_x.pdf(z*y)*model_y.pdf(y))
    points = sorted({lo, hi} | {v for v in [0]+bounds if lo < v < hi})
    return float(fsum(_integral(integrand, a, b) for a,b in zip(points, points[1:])))


def mixture_moments(weights, means, variances):
    """Mixture mean/variance via total expectation and total variance.

    Supply conditional means and variances, not an average of parameters.
    Returns within- and between-component contributions explicitly.
    """
    weights, means, variances = list(weights), list(means), list(variances)
    if not len(weights) == len(means) == len(variances) or not weights:
        raise ValueError("Use equally sized nonempty sequences.")
    _distribution(dict(enumerate(weights)))
    if any(not isfinite(v) for v in means+variances) or any(v < 0 for v in variances):
        raise ValueError("Means and variances must be finite; variances nonnegative.")
    mean = fsum(w*m for w,m in zip(weights,means))
    within = fsum(w*v for w,v in zip(weights,variances))
    between = fsum(w*(m-mean)**2 for w,m in zip(weights,means))
    variance = within+between
    return {"mean": mean, "variance": variance, "sd": sqrt(variance),
            "within_variance": within, "between_variance": between}


def random_sum_moments(count_mean, count_variance, item_mean, item_variance):
    """Moments of sum_{i=1}^N Xi; N independent of iid summands, finite moments.

    N must be a nonnegative integer count; inputs are its moments, not a
    proof that such a count model exists. Empty sum at N=0 is zero.
    """
    values = (count_mean, count_variance, item_mean, item_variance)
    if any(not isfinite(v) for v in values) or min(count_mean,count_variance,item_variance) < 0:
        raise ValueError("Use finite moments; count mean and variances must be nonnegative.")
    if count_mean == 0 and count_variance != 0:
        raise ValueError("A nonnegative count with zero mean must have zero variance.")
    mean = count_mean*item_mean
    variance = count_mean*item_variance+count_variance*item_mean**2
    return {"mean": mean, "variance": variance, "sd": sqrt(variance)}


def beta_binomial_update(alpha, beta, n, successes):
    """Beta prior + n conditionally iid Bernoulli observations, k successes.

    evidence is the prior-predictive probability of this COUNT, including the
    binomial coefficient. The posterior mean is next-trial success probability.
    """
    continuous_model("beta", alpha=alpha, beta=beta)
    _binomial_inputs(n, .5)
    _integer(successes, "successes")
    if not 0 <= successes <= n:
        raise ValueError("Require 0 <= successes <= n.")
    a,b = alpha+successes, beta+n-successes
    posterior = beta_model(a,b)
    return {"posterior_alpha": a, "posterior_beta": b,
            "mean": float(posterior.mean()), "variance": float(posterior.var()),
            "sd": float(posterior.std()), "predictive_success": float(posterior.mean()),
            "evidence": float(betabinom.pmf(successes,n,alpha,beta))}


def beta_binomial_probability(n, alpha, beta, event, a, b=None):
    """Prior-predictive count probability under a beta-mixed binomial model."""
    _binomial_inputs(n,.5)
    continuous_model("beta", alpha=alpha, beta=beta)
    return _discrete_model_probability(betabinom(n,alpha,beta),event,a,b)


def joint_pmf_summary(distribution):
    """Moments, covariance and correlation from an actual finite joint PMF.

    No independence is assumed. Correlation is None if either SD is zero.
    """
    _distribution(distribution)
    if any(not isinstance(pair,tuple) or len(pair)!=2 for pair in distribution):
        raise ValueError("Joint outcomes must be (x,y) tuples.")
    mx = discrete_moments(distribution,lambda pair:pair[0])
    my = discrete_moments(distribution,lambda pair:pair[1])
    exy = discrete_moments(distribution,lambda pair:pair[0]*pair[1])["mean"]
    covariance = exy-mx["mean"]*my["mean"]
    correlation = covariance/(mx["sd"]*my["sd"]) if mx["sd"] and my["sd"] else None
    return {"mean_x":mx["mean"], "mean_y":my["mean"],
            "variance_x":mx["variance"], "variance_y":my["variance"],
            "covariance":covariance, "correlation":correlation}


def dependent_sum_moments(means, covariance, coefficients, *, constant=0):
    """Mean/variance of a linear combination, without a normality assumption.

    Matrix diagonal contains variances; other entries contain covariances.
    No tail probability is inferred from moments alone.
    """
    m,a,c=np.asarray(means,float),np.asarray(coefficients,float),np.asarray(covariance,float)
    if m.ndim!=1 or a.shape!=m.shape or not m.size or c.shape!=(m.size,m.size):
        raise ValueError("Use matching vectors and a square covariance matrix.")
    if not np.all(np.isfinite(m)) or not np.all(np.isfinite(a)) or not isfinite(constant):
        raise ValueError("Means, coefficients and constant must be finite.")
    variance=second_moment_linear_combination(a,c)
    return {"mean":float(a@m+constant), "variance":variance, "sd":sqrt(variance)}


def occupancy_moments(n, probabilities):
    """Occupied categories after n independent equal-model categorical trials.

    Examples: elevator stops, distinct faces/colours seen. Category probabilities
    sum to 1. Indicators of occupation are dependent; covariance is included.
    Requires independent choices with fixed probabilities, not sampling without
    replacement. Empty categories = number of categories minus occupied.
    """
    _integer(n,"n")
    if n<0:
        raise ValueError("n must be nonnegative.")
    p=list(probabilities)
    _distribution(dict(enumerate(p)))
    empty=[(1-v)**n for v in p]
    mean=fsum(1-v for v in empty)
    variance=fsum(v*(1-v) for v in empty)+2*fsum(
        max(0,1-p[i]-p[j])**n-empty[i]*empty[j]
        for i in range(len(p)) for j in range(i+1,len(p)))
    return {"mean":mean, "variance":max(0.0,variance), "sd":sqrt(max(0.0,variance)),
            "expected_empty":len(p)-mean}
