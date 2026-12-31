"""Integration checks for the local, reduced input tree. No subject data are written to the console."""
from pathlib import Path
import re, sys, tempfile, unittest, importlib.util, json, hashlib
import numpy as np
V=Path(sys.argv.pop(1)).resolve()
HERE=Path(__file__).resolve().parent
class Bundle(unittest.TestCase):
    def test_reduced_inputs(self):
        self.assertIsNotNone(importlib.util.find_spec('make_inputs'), 'missing processed-input builder')
        import make_inputs as mi
        import analysis as a
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/'reduced'; mi.build(V,dest)
            orig=a.load(V); new=a.load(dest)
            self.assertEqual(set(new.people),{f'P{i:03}' for i in range(1,18)})
            for field in ('x','main','run','vif','out','ans','rt','labels','fail','good','task'):
                np.testing.assert_array_equal(getattr(orig,field),getattr(new,field))
            for mask in orig.masks: np.testing.assert_array_equal(orig.masks[mask],new.masks[mask])
            self.assertEqual(new.m.stim_file.tolist(),orig.m.stim_file.tolist())
            for p in dest.rglob('*'):
                if not p.is_file():continue
                self.assertIn(p.suffix,('.npy','.npz','.csv','.json'))
                if p.suffix in ('.csv','.json'):
                    self.assertFalse(re.search(r'(?i)sub-[a-z0-9]+|/Users/|/home/|[a-z]:[\\/]|beta_file|confounds_file|bold_file|mask_file|events_source',p.read_text()))
            with np.load(dest/'regions.npz',allow_pickle=False) as f:
                for r in (6,8,10):
                    self.assertEqual(f[f'means{r}'].shape,(1206,3))
                    self.assertEqual(f[f'coverage{r}'].shape,(67,3))
                self.assertLess(f['errors'].max(),1e-6)
            with self.assertRaises(FileExistsError):mi.build(V,dest)
if __name__=='__main__':unittest.main(verbosity=2)
