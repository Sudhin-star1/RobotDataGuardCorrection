"""Synthetic unit checks only; no model fitting or experiment execution."""
import unittest
import numpy as np
from experiment import shifted,split
from correction import repair, central, nested_corruptions, REPAIR_MARGIN

class CorrectionTests(unittest.TestCase):
    def setUp(self):
        self.s=np.random.default_rng(8).normal(size=(200,6)).cumsum(axis=0)
    def test_signed_shift(self):
        for delta in [-12,-8,-4,4,8,12]:
            fixed,lag,estimated,applied,flag,status=repair(shifted((self.s,self.s),delta),0,3)
            self.assertEqual(estimated,delta);self.assertEqual(applied,-delta)
            self.assertEqual(status,"corrected");self.assertTrue(flag)
            nominal=central(shifted((self.s,self.s),0))
            np.testing.assert_array_equal(fixed[0],nominal[0])
            np.testing.assert_array_equal(fixed[1],nominal[1])
    def test_nominal_unchanged(self):
        ep=shifted((self.s,self.s),0)
        fixed,lag,estimated,applied,flag,status=repair(ep,0,3)
        self.assertFalse(flag);self.assertEqual(applied,0)
        np.testing.assert_array_equal(fixed[1],central(ep)[1])
    def test_crop_no_wrap(self):
        ep=(self.s,self.s.copy())
        for d in [-REPAIR_MARGIN,0,REPAIR_MARGIN]:
            x,y=central(ep,d)
            self.assertEqual(len(x),len(self.s)-2*REPAIR_MARGIN)
            np.testing.assert_array_equal(y,self.s[REPAIR_MARGIN+d:len(self.s)-REPAIR_MARGIN+d])
    def test_nested_balanced(self):
        _,train,_=split(range(50),202601)
        signs=nested_corruptions(train,202601)
        for n in [8,32]:
            offsets=[signs[i] for i in train[:n] if i in signs]
            self.assertEqual(len(offsets),n//2);self.assertEqual(sum(offsets),0)
if __name__=="__main__":unittest.main()
