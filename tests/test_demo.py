import unittest
import numpy as np
from demo import iou, render, candidates, feature
class DemoTests(unittest.TestCase):
    def test_iou(self):
        self.assertEqual(iou((0,0,10,10),(0,0,10,10)),1)
        self.assertEqual(iou((0,0,10,10),(10,10,20,20)),0)
        self.assertAlmostEqual(iou((0,0,10,10),(5,0,15,10)),1/3)
    def test_clean_candidates(self):
        rng=np.random.default_rng(12)
        for k in range(3):
            img,gt=render(rng,k)
            self.assertGreater(max(iou(b,gt) for b in candidates(img)),.5)
            self.assertGreater(feature(img,gt).size,0)
if __name__=='__main__': unittest.main()
