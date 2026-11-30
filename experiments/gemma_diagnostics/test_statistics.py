"""Analytic checks of the estimators, requiring only NumPy (no model or GPU)."""

import math
import unittest

from .statistics import summarize


class EstimatorTests(unittest.TestCase):
    def test_acceptance_removes_information_and_changes_one_shot_prior(self):
        # P0=(.4,.4,.2), P1=(.1,.1,.8), marginal=(.25,.25,.5).
        # Accept first two outcomes: normalized rows both (.5,.5).
        rows = []
        for token, p0, p1, count, accepted in [(0, .4, .1, 25, True),
                                                (1, .4, .1, 25, True),
                                                (2, .2, .8, 50, False)]:
            for _ in range(count):
                rows.append({'tokens': [token], 'source': len(rows) % 2,
                             'accepted': accepted,
                             'token_log_likelihood': [[math.log(p0)], [math.log(p1)]]})
        result = summarize(rows, bootstrap=100, seed=1)
        self.assertAlmostEqual(result['raw_prefix_curve'][-1]['v_post'], .8)
        self.assertAlmostEqual(result['acceptance']['probabilities_rao_blackwell'][0], .8)
        self.assertAlmostEqual(result['acceptance']['probabilities_rao_blackwell'][1], .2)
        self.assertAlmostEqual(result['accepted_channel_uniform_prior']['estimate']['v_post'], .5)
        one_shot = result['one_shot_conditioned_on_acceptance']
        self.assertAlmostEqual(one_shot['prior_given_acceptance'][0], .8)
        self.assertAlmostEqual(one_shot['estimate']['v_post'], .8)
        self.assertAlmostEqual(one_shot['estimate']['multiplicative_leakage'], 1.)

    def test_prefixes_do_not_use_future_tokens(self):
        rows = []
        for index in range(100):
            p0, p1 = (.8, .2) if index < 50 else (.2, .8)
            rows.append({'tokens': [7, index // 50], 'source': index % 2, 'accepted': True,
                         'token_log_likelihood': [[0., math.log(p0)], [0., math.log(p1)]]})
        result = summarize(rows, bootstrap=100, seed=1)
        self.assertAlmostEqual(result['raw_prefix_curve'][0]['v_post'], .5)
        for point in result['raw_prefix_curve'][1:]:
            self.assertAlmostEqual(point['v_post'], .8)

    def test_identical_teachers(self):
        rows = [{'tokens': [0], 'source': i % 2, 'accepted': i % 3 == 0,
                 'token_log_likelihood': [[-1.], [-1.]]} for i in range(100)]
        result = summarize(rows, bootstrap=100, seed=1)
        for point in result['raw_prefix_curve']:
            self.assertAlmostEqual(point['v_post'], .5)
        self.assertAlmostEqual(result['accepted_channel_uniform_prior']['estimate']['v_post'], .5)

    def test_no_accepted_samples_keeps_raw_results(self):
        rows = [{'tokens': [0], 'source': i % 2, 'accepted': False,
                 'token_log_likelihood': [[-1.], [-1.]]} for i in range(20)]
        result = summarize(rows, bootstrap=100)
        self.assertIsNone(result['accepted_channel_uniform_prior']['estimate'])
        self.assertIsNotNone(result['warning'])


if __name__ == '__main__':
    unittest.main()
