import math
import unittest
from scipy.integrate import quad
from scipy.stats import binom
import probability_calculators as p


class CourseCalculatorChecks(unittest.TestCase):
    def test_hazard_and_conditional_survival(self):
        r=p.hazard_lifetime(lambda t:1+t,2,survived_to=1)
        self.assertAlmostEqual(r['survival'],math.exp(-4))
        self.assertAlmostEqual(r['conditional_survival'],math.exp(-2.5))
        self.assertAlmostEqual(r['density'],3*math.exp(-4))
        self.assertEqual(p.hazard_lifetime(lambda t:2,0)['survival'],1)
        with self.assertRaises(ValueError):p.hazard_lifetime(lambda t:-1,1)

    def test_order_statistics(self):
        u=p.continuous_model('uniform',lower=0,upper=1)
        self.assertAlmostEqual(p.order_statistic_probability(u,3,2,lower=.25),27/32)
        for n,k in [(1,1),(4,1),(4,2),(4,4)]:
            self.assertAlmostEqual(p.order_statistic_probability(u,n,k,upper=.3),binom.sf(k-1,n,.3))
            self.assertAlmostEqual(quad(lambda x:p.order_statistic_density(u,n,k,x),0,1)[0],1)
        with self.assertRaises(ValueError):p.order_statistic_probability(u,3,4)

    def test_products_and_ratios(self):
        u=p.continuous_model('uniform',lower=0,upper=1)
        self.assertAlmostEqual(p.independent_function_density(u,u,.2),-math.log(.2))
        self.assertAlmostEqual(p.independent_function_density(u,u,.4,operation='ratio'),.5)
        self.assertAlmostEqual(p.independent_function_density(u,u,2,operation='ratio'),1/8)
        e1=p.continuous_model('exponential',rate=2)
        e2=p.continuous_model('exponential',rate=3)
        self.assertAlmostEqual(p.independent_function_density(e1,e2,.5,operation='ratio'),6/(3+2*.5)**2)
        n=p.continuous_model('normal',mean=0,sd=1)
        self.assertAlmostEqual(p.independent_function_density(n,n,1,operation='ratio'),1/(2*math.pi))
        with self.assertRaises(ValueError):p.independent_function_density(u,u,0)

    def test_mixture_and_random_sum(self):
        r=p.mixture_moments([.25,.75],[0,2],[0,0])
        self.assertAlmostEqual(r['mean'],1.5)
        self.assertAlmostEqual(r['variance'],.75)
        self.assertEqual(r['within_variance'],0)
        # Compound Bernoulli count with deterministic item size: S=3N.
        r=p.random_sum_moments(.4,.4*.6,3,0)
        self.assertAlmostEqual(r['mean'],1.2)
        self.assertAlmostEqual(r['variance'],2.16)
        with self.assertRaises(ValueError):p.mixture_moments([.4,.4],[1,2],[0,0])
        with self.assertRaises(ValueError):p.random_sum_moments(0,1,2,3)

    def test_beta_update_against_integrated_prior(self):
        r=p.beta_binomial_update(1,1,5,2)
        self.assertEqual((r['posterior_alpha'],r['posterior_beta']),(3,4))
        self.assertAlmostEqual(r['mean'],3/7)
        self.assertAlmostEqual(r['evidence'],1/6)
        self.assertAlmostEqual(p.beta_binomial_probability(5,1,1,'at_least',3),.5)
        for k in range(6):
            integrated=quad(lambda x:math.comb(5,k)*x**k*(1-x)**(5-k),0,1)[0]
            self.assertAlmostEqual(p.beta_binomial_probability(5,1,1,'exactly',k),integrated)
        with self.assertRaises(ValueError):p.beta_binomial_update(1,1,3,4)

    def test_dependent_joint_moments(self):
        r=p.joint_pmf_summary({(-1,1):1/3,(0,0):1/3,(1,1):1/3})
        self.assertAlmostEqual(r['covariance'],0)
        self.assertAlmostEqual(r['correlation'],0)
        self.assertIsNone(p.joint_pmf_summary({(0,1):.5,(0,2):.5})['correlation'])

    def test_covariance_and_occupancy_by_enumeration(self):
        import itertools
        r=p.dependent_sum_moments([0,0],[[1,2],[2,4]],[2,-1])
        self.assertAlmostEqual(r['variance'],0)
        # Two choices among three equal categories: directly enumerate outcomes.
        counts=[len(set(t)) for t in itertools.product(range(3),repeat=2)]
        mean=sum(counts)/len(counts)
        variance=sum((v-mean)**2 for v in counts)/len(counts)
        r=p.occupancy_moments(2,[1/3]*3)
        self.assertAlmostEqual(r['mean'],mean)
        self.assertAlmostEqual(r['variance'],variance)
        self.assertEqual(p.occupancy_moments(0,[.4,.6])['mean'],0)
        self.assertEqual(p.occupancy_moments(5,[1])['variance'],0)
