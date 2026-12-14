import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from fine_tune import decide_promotion, NAMES
import unittest

def score(mean, wardrobe=None):
    return {"mAP50_95":mean,"per_class":{n:{"mAP50_95":wardrobe if n=="wardrobe" and wardrobe is not None else mean} for n in NAMES}}

class PromotionTests(unittest.TestCase):
    def test_improvement_accepted(self):
        self.assertTrue(decide_promotion(score(.5),score(.55))["promote"])
    def test_worse_model_rejected(self):
        self.assertFalse(decide_promotion(score(.5),score(.49))["promote"])
    def test_trivial_gain_rejected(self):
        self.assertFalse(decide_promotion(score(.5),score(.501))["promote"])
    def test_mean_gain_with_class_regression_rejected(self):
        self.assertFalse(decide_promotion(score(.5),score(.55,wardrobe=.45))["promote"])

if __name__=="__main__":
    unittest.main()
