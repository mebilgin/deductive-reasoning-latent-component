import unittest, sys
from pathlib import Path
import numpy as np, json
import followup as f, netcheck as nc, analysis as a
v=Path(sys.argv.pop(1)); d=f.locked(v)
class NetTests(unittest.TestCase):
    def test_comparison(self):
        self.assertTrue(hasattr(nc,'panel'),'Need capacity-matched and shuffled network models')
        bank=nc.shuffle_bank(d,5)
        for (o,h),mat in zip(a.split50(),bank):
            self.assertEqual(mat.shape[1],50);self.assertEqual(mat.shape[0],6)
            np.testing.assert_allclose(mat.sum(1),1.)
            for side in np.unique(d.hemi):
                sizes=(mat[:,d.hemi[o]==side,:]>0).sum(1);self.assertTrue(np.all(sizes==sizes[0]))
        o,h=a.split50()[0]; use=d.masks['design'];tr=use&(d.task==a.T);te=use&(d.task==a.S);x=d.x[te][:7].copy()
        fit=a.fit(d.x[tr],3);z=nc.net_and_more(fit,x,o,h,bank[0][0]); x[:,h]=np.nan
        np.testing.assert_allclose(z,nc.net_and_more(fit,x,o,h,bank[0][0]))
        np.testing.assert_allclose(z[0],f.network_prediction(fit,x,o,h,d.net),atol=1e-9)
        preds=nc.perm_predictions(fit,x,o,h,bank[0]);np.testing.assert_allclose(preds[0],z[0],atol=1e-9)
        first=f.rank_panel(d,use);point=nc.panel(d,use,bank)
        for key in first:
            self.assertAlmostEqual(first[key]['network'],point[key]['network'],places=10)
            self.assertAlmostEqual(first[key]['FA3'],point[key]['FA3'],places=10)
            self.assertAlmostEqual(point[key]['network']-point[key]['matched_FA'],point[key]['net_minus_matched'],places=10)
    def test_release(self):
        self.assertTrue(hasattr(nc,'study'),'Need matched refits')
        z=nc.study(v);self.assertEqual(z['design']['n_tests'],4);self.assertEqual(z['design']['n_deletions'],17)
        for k in ['S_T','T_S']:
            self.assertEqual(z['design']['point'][k]['shuffle_n'],100)
            self.assertEqual(z['main'][k]['shuffle_n'],100)
        p=Path(__file__).parent/'network.json'
        if p.exists():
            old=json.loads(p.read_text());new=json.loads(a.dumps(z))
            def num(x):
                if isinstance(x,dict):return [i for k in sorted(x) for i in num(x[k])]
                if isinstance(x,list):return [i for t in x for i in num(t)]
                return [float(x)]
            np.testing.assert_allclose(num(new),num(old),rtol=1e-7,atol=1e-9)
if __name__=='__main__':unittest.main(verbosity=2)
