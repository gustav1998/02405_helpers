import math
import unittest
import probability_calculators as p


class ExamHelperChecks(unittest.TestCase):
    def test_exp_gamma_rate_and_quantile(self):
        exp = p.continuous_model('exponential', rate=2)
        gamma = p.continuous_model('gamma', shape=2, rate=2)
        self.assertAlmostEqual(exp.mean(), 0.5)
        self.assertAlmostEqual(gamma.var(), 0.5)
        self.assertAlmostEqual(p.continuous_interval(exp, 1, math.inf), math.exp(-2))
        self.assertAlmostEqual(exp.cdf(exp.ppf(.8)), .8)
        with self.assertRaises(ValueError):
            p.continuous_model('gamma', shape=2, scale=2)
        for name, params in [('beta', {'alpha':2,'beta':3}), ('chi_square', {'df':4}),
                             ('uniform', {'lower':0,'upper':1}), ('normal', {'mean':0,'sd':1})]:
            self.assertAlmostEqual(p.continuous_interval(p.continuous_model(name, **params)), 1)

    def test_monotone_transforms(self):
        uniform = p.continuous_model('uniform', lower=0, upper=1)
        self.assertAlmostEqual(p.transformed_cdf(uniform, .25, math.sqrt), .5)
        self.assertAlmostEqual(p.transformed_cdf(uniform, .25, lambda z: 1-z,
                                                increasing=False), .25)

    def test_sum_uniform_triangle_and_normal(self):
        u = p.continuous_model('uniform', lower=0, upper=1)
        self.assertAlmostEqual(p.independent_sum_probability(u,u,upper=1), .5)
        self.assertAlmostEqual(p.independent_sum_probability(u,u,upper=1.5), .875)
        n = p.continuous_model('normal', mean=0, sd=1)
        self.assertAlmostEqual(p.independent_sum_probability(n,n,upper=0), .5)

    def test_triangle_joint_and_conditional(self):
        f = lambda x,y: 2
        self.assertAlmostEqual(p.joint_density_integral(f,0,1,0,lambda x:x), 1)
        self.assertAlmostEqual(p.joint_density_integral(f,0,1,0,lambda x:x,
                                                       lambda x,y:x*y), .25)
        result = p.conditional_y_summary(f,.6,0,.6,upper=.3)
        self.assertAlmostEqual(result['mean'], .3)
        self.assertAlmostEqual(result['variance'], .03)
        self.assertAlmostEqual(result['probability'], .5)
        with self.assertRaises(ValueError):
            p.conditional_y_summary(lambda x,y:0,.5,0,1)

    def test_correlated_normal(self):
        r = p.normal_linear_combination([2,3],[[4,1],[1,9]],[1,-1],upper=-1)
        self.assertAlmostEqual(r['variance'], 11)
        self.assertAlmostEqual(r['probability'], .5)
        r = p.conditional_normal(0,0,1,2,.5,1)
        self.assertAlmostEqual(r['mean'], 1)
        self.assertAlmostEqual(r['variance'], 3)
        with self.assertRaises(ValueError):
            p.normal_linear_combination([0,0],[[1,2],[2,1]],[1,1])
        with self.assertRaises(ValueError):
            p.conditional_normal(0,0,1,1,1,0)
        self.assertAlmostEqual(p.bivariate_normal_probability(0,0,1,1,.5,
                                                              lower_x=0,lower_y=0),1/3)
        self.assertAlmostEqual(p.bivariate_normal_probability(0,0,1,1,0,
                              lower_x=0,lower_y=0,upper_y=lambda x:x),1/8)

    def test_exam_scoring(self):
        r = p.score_exam({1:2,2:4,3:6},{1:2,2:3,3:1,4:5})
        self.assertEqual(r,{'score':4,'correct':1,'wrong':1,'unanswered':2,
                            'review_questions':[2,3,4]})
        with self.assertRaises(ValueError):
            p.score_exam({1:7},{1:2})
