"""以实际输入和可手算的小例验证项目口径与关联函数。"""
import unittest

import numpy as np

from src.evaluate import correlations, indicator_scores, summarize
from src.fuzzy import membership
from src.io_utils import GRADES, YEARS, load_data


class SmokeTest(unittest.TestCase):
    def test_weights(self):
        """确认 27 项、剔除规则及有效权重。"""
        data, weights, _ = load_data()
        self.assertEqual(len(data), 27)
        self.assertEqual(set(weights.index[weights.exclude]), {'X16', 'X23'})
        self.assertEqual(weights.loc[weights.exclude, '归一化权重'].sum(), 0)
        self.assertAlmostEqual(weights['归一化权重'].sum(), 1)
        self.assertTrue((data.loc[['X3', 'X13', 'X25'], '方向'] == '负').all())

    def test_direction_and_boundaries(self):
        """检验式(5)、负向顺序、端点、越界和模糊对照。"""
        bounds = np.column_stack((np.arange(5), np.arange(1, 6)))
        positive, _ = correlations(0.5, bounds, '正')
        negative, _ = correlations(0.5, bounds, '负')
        np.testing.assert_allclose(positive[:2], [0.5, -0.5])
        np.testing.assert_allclose(negative, positive[::-1])
        boundary, _ = correlations(1, bounds, '正')
        self.assertEqual(boundary.argmax(), 0)
        edge, clipped = correlations(8, bounds, '正')
        self.assertTrue(clipped)
        self.assertEqual(edge.argmax(), 4)
        self.assertAlmostEqual(membership(1.2, bounds).sum(), 1)

    def test_confirmed_observations(self):
        data, _, _ = load_data()
        self.assertTrue(data.loc[['X7', 'X21', 'X25'], '状态'].eq('已确认').all())
        np.testing.assert_array_equal(data.loc['X25', YEARS].astype(float), [1.94, 1.80, 1.66, 1.35, 1.30])

    def test_measured_summary(self):
        """两种阈值口径逐年独立复算，每年都纳入实测 X25。"""
        scores = indicator_scores(*load_data())
        self.assertEqual(len(scores), 125)
        self.assertFalse(scores.duplicated(['编号', '年份']).any())
        self.assertFalse(scores.is_assumed.any())
        self.assertTrue(np.isfinite(scores[GRADES]).all().all())
        self.assertTrue(((scores[GRADES] >= -1) & (scores[GRADES] <= 0.500000000001)).all().all())
        annual = summarize(scores)
        expected_keys = {(year, policy) for year in YEARS for policy in ('25项探索', '仅原经典域')}
        self.assertEqual(set(zip(annual['年份'], annual['阈值口径'])), expected_keys)
        self.assertEqual(len(annual), len(expected_keys))
        self.assertTrue(annual['情景'].eq('实测').all())
        self.assertTrue(annual['假设值项数'].eq(0).all())
        for _, result in annual.iterrows():
            rows = scores[scores['年份'] == result['年份']]
            if result['阈值口径'] == '仅原经典域':
                rows = rows[~rows['编号'].isin(['X3', 'X13'])]
            self.assertIn('X25', set(rows['编号']))
            self.assertEqual(result['参与项数'], len(rows))
            self.assertAlmostEqual(result['原权重合计'], 0.8923 if result['阈值口径'] == '25项探索' else 0.7847)
            expected = rows[GRADES].mul(rows['原权重'], axis=0).sum() / rows['原权重'].sum()
            np.testing.assert_allclose(result[GRADES].astype(float), expected)
            self.assertEqual(result['判定等级'], expected.idxmax())

    def test_rejects_assumed_observation(self):
        scores = indicator_scores(*load_data())
        scores.loc[scores.index[0], 'is_assumed'] = True
        with self.assertRaisesRegex(ValueError, '实测情景'):
            summarize(scores)
