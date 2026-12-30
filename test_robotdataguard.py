import unittest
import numpy as np
from experiment import load_episodes, split, shifted, alignment_lag, examples, MARGIN

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.data,cls.names=load_episodes()
    def test_dataset(self):
        self.assertEqual(len(self.data),50)
        self.assertEqual(sum(len(s) for s,_ in self.data.values()),11939)
        self.assertEqual(len(self.names),6)
    def test_episode_split(self):
        c,r,t=map(set,split(self.data,202601))
        self.assertEqual((len(c),len(r),len(t)),(8,32,10))
        self.assertFalse(c&r or c&t or r&t)
        self.assertEqual(c|r|t,set(range(50)))
    def test_shift_no_wrap(self):
        s,a=self.data[0]
        for d in [-12,-8,-4,0,4,8,12]:
            ss,aa=shifted((s,a),d)
            np.testing.assert_array_equal(ss,s[MARGIN:-MARGIN])
            np.testing.assert_array_equal(aa,a[MARGIN+d:len(a)-MARGIN+d])
            self.assertEqual(len(ss),len(aa))
    def test_lag_known_signal(self):
        r=np.random.default_rng(3)
        sig=r.normal(size=(200,6)).cumsum(axis=0)
        ep=(sig,sig.copy())
        self.assertEqual(alignment_lag(shifted(ep,0)),0)
        self.assertEqual(alignment_lag(shifted(ep,8)),-8)
        self.assertEqual(alignment_lag(shifted(ep,-8)),8)
    def test_history_causal(self):
        s,a=shifted(self.data[0]);x,y,base=examples((s,a))
        np.testing.assert_array_equal(x[0],np.concatenate([s[4],s[2],s[0]]))
        np.testing.assert_array_equal(y[0],a[4])
        np.testing.assert_array_equal(base[0],s[4])
if __name__=="__main__":unittest.main()
