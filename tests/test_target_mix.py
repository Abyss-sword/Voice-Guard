import copy
import unittest

import numpy as np

from tools.summarize_target_mix import audit
from vguard.target_mix import choose_target


class TargetMixTests(unittest.TestCase):
    def test_stable_across_enrollment_order_and_ties(self):
        names = np.array(['self', 'near', 'd', 'b', 'c', 'a'])
        bank = np.array([0, .1, 3, 5, 3, 4], np.float32)[:, None, None]
        for order in (np.arange(6), np.arange(5, -1, -1)):
            data, selected = choose_target(names[order], bank[order], 'self', 'near')
            self.assertEqual(selected, ['b', 'a', 'c'])
            self.assertAlmostEqual(data.mean(), 4.)

    def test_opposing_directions_can_cancel(self):
        bank = np.array([0., 1., 4., -4.])[:, None, None]
        data, selected = choose_target(['a', 'b', 'c', 'd'], bank, 'a', 'b')
        self.assertEqual(selected, ['b'])
        np.testing.assert_array_equal(data, bank[1])

    def test_paired_evidence_only(self):
        plan = dict(refs=['p001_099'], contents=['a', 'b'])
        score = dict(sha256='original', asv_ge2e='p001', mos_original=4., wer_small_en=0.,
                     cer_small_en=0., wer_english_small_en=0.)
        rows = []
        for c in plan['contents']:
            for method in ('baseline', 'mix'):
                win = method == 'mix' and c == 'b'
                gates = dict(clean_identity_ok=True, clean_full_quality_ok=True, protected_quality_ok=True,
                             strict_joint=win, paper_identity_screen=win, paper_full_screen=win)
                rows.append(dict(utterance=plan['refs'][0], content=c, profile=method, original=score,
                                 clean_vc=dict(score), defended=dict(score, sha256=method), gates=gates,
                                 protected_vc=dict(score, asv_ge2e='p002' if win else 'p001')))
        result = audit(plan, rows)
        self.assertEqual(result['paired']['gain'], [['p001_099', 'b']])
        self.assertEqual(result['summary']['mix']['quality'], 1)
        altered = copy.deepcopy(rows)
        altered[0]['clean_vc']['sha256'] = 'another control'
        for invalid in (rows[:-1], rows + rows[:1], altered):
            with self.assertRaises(ValueError):
                audit(plan, invalid)
