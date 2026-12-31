import sys, unittest, importlib.util, json
from pathlib import Path
import numpy as np
root=Path(sys.argv.pop(1)).resolve()
if importlib.util.find_spec('analysis') is not None: import analysis as a
class Release(unittest.TestCase):
 def test_A_keys(self):
    self.assertIn('a',globals(), 'missing analysis module')
    d=a.load(root); self.assertEqual(d.x.shape,(1206,100)); self.assertEqual(int(d.main.sum()),1149)
    self.assertEqual(d.masks['paired'].sum(),1115); self.assertEqual(d.masks['old70'].sum(),1102)
    self.assertTrue(np.all(d.vif[d.main]<=50));self.assertEqual(np.unique(d.people[d.main]).size,17)
    self.assertEqual(np.isfinite(d.rt[d.main]).sum(),1072)
 def test_B_transfer(self):
    self.assertTrue(hasattr(a,'panel'), 'no matched transfer calculation')
    d=a.load(root);z=a.panel(d,d.main,rich=True)
    for key,n,ref,h in [('S_T',16,.42127372,.08565116),('T_S',17,.38780193,.07831475)]:
        self.assertEqual(len(z[key]),n);self.assertAlmostEqual(z[key].fa3.mean(),ref,places=7);self.assertAlmostEqual(z[key].gain.mean(),h,places=7)
        self.assertTrue((z[key].gain>0).all());self.assertTrue(np.isfinite(z[key].values).all())
 def test_C_isolation(self):
    self.assertTrue(hasattr(a,'predict_hidden'))
    d=a.load(root);ob,hi=a.split50()[0];f=a.fit(d.x[d.main & (d.task==a.S)],3);x=d.x[d.main & (d.task==a.T)].copy();p=a.predict_hidden(f,x,ob,hi); x[:,hi]+=1e5
    np.testing.assert_array_equal(p,a.predict_hidden(f,x,ob,hi))
 def test_D_masks_and_reference(self):
    self.assertTrue(hasattr(a,'transfer'), 'missing export of matched controls')
    d=a.load(root);assert (d.masks['design'] == ((~d.fail)&(d.vif<=50))).all()
    r=a.transfer(d,small=True);self.assertEqual(set(r['samples']),set(d.masks))
    self.assertAlmostEqual(r['samples']['paired']['T_S']['gain'],.07668398,7)
    self.assertAlmostEqual(r['samples']['old70']['T_S']['pooled_accplus'],0.12109194640332706,6)
    self.assertAlmostEqual(r['samples']['old70']['T_S']['accplus'],.120632824,6)
    self.assertAlmostEqual(r['samples']['main']['S_T']['logr2_plus'],-1.68923087,6)
    self.assertNotIn('accplus',r['samples']['correct']['T_S'])
    self.assertEqual(r['samples']['main']['S_T']['load_n'],16)
    self.assertTrue(r['agreement']<1e-9)
 def test_E_secondary(self):
    d=a.load(root);s=a.secondary(d)
    self.assertEqual(len(s['conditions']),12);self.assertTrue(min(x['holm12'] for x in s['conditions'].values())>.05)
    self.assertAlmostEqual(s['conditions']['task_F3']['paired_p'],.078430176,7)
    self.assertLess(s['max_score_error'],1e-5);self.assertEqual(s['rt']['n'],1072)
    self.assertAlmostEqual(s['rt']['clustered']['combined']['joint_all_factors_p'],.28390686,6)
    self.assertEqual(s['task_n']['Transitive']['missing'],68)
    for k,v in zip(('load','validity','polarity'),(.710401,.705786,.695522)):
        self.assertAlmostEqual(s['tucker'][k],v,5)
    self.assertEqual(s['split']['n'],200)
    self.assertEqual(s['critical']['72']['all']['n'],16)
    self.assertGreater(s['critical']['72']['all']['T'],s['critical']['70']['all']['T'])
 def test_F_images_and_alternatives(self):
    d=a.load(root); r=a.additional(d)
    self.assertEqual((r['n_files'],r['cells']),(67,120600));self.assertLess(r['maximum_error'],1e-6)
    self.assertEqual(r['sphere']['8']['70']['n'],16);self.assertEqual(r['sphere']['8']['70']['rows'],528)
    for k in ['S_T','T_S']:
        self.assertAlmostEqual(r['alternative'][k]['gain'],[.08565116,.07831475][int(k=='T_S')],7)
        self.assertTrue(np.isfinite(r['alternative'][k]['gain4']))
    self.assertAlmostEqual(r['bridge']['S_T']['standardized_source'],.56963,5)
 def test_G_dimensions(self):
    d=a.load(root);s=a.secondary(d);p=s['split']['byrank']
    self.assertAlmostEqual(p['3']['cross'],.61927584,6)
    self.assertEqual(set(p),{'1','3','4'})
    self.assertTrue(0.0<=s['task_axis']['profile_p']<=1.)
    self.assertTrue(0.0<=s['rt']['clustered']['combined']['all_interactions_p']<=1.)
    self.assertTrue(s['same_positions']);self.assertEqual(s['n_controls'],0)
 def test_H_render(self):
    import subprocess
    wd=Path(__file__).resolve().parent;gen=wd/'generated'
    self.assertTrue((wd/'render.py').is_file())
    subprocess.run([sys.executable,'-B','render.py'],cwd=wd,check=True)
    for name in ('main_results','readouts','sensitivity','scores','regional','associations','scalars','decomposition'):
        txt=(gen/(name+'.tex')).read_text();self.assertNotIn('nan',txt.lower());self.assertIn('0.421',txt) if name=='main_results' else None
    for name in ('gains','profiles','conditions'):
        self.assertEqual((gen/(name+'.pdf')).read_bytes()[:4],b'%PDF')
    for k in ('S_T','T_S'):
        res=json.loads((gen/'transfer.json').read_text());s=res['samples']['main'][k];vals=res['limits']['main'][k]
        self.assertTrue(vals['gain'][0]>0);self.assertTrue(vals['net_gain'][0]<0);self.assertTrue(s['logr2_plus']<0)
        self.assertAlmostEqual(s['gain'],s['hidden']-s['baseline'],12)
        for col in ('load','valid','neg'):
            self.assertEqual(s[col+'_min_strata'],4);self.assertTrue(vals[col][0]<.5<vals[col][1])
 def test_I_secondary_controls(self):
    import sensitivity as s
    r=s.calculate(a.load(root))
    self.assertEqual(r['crossed']['72']['n'],1072)
    self.assertEqual(r['diagnostics']['S_T']['single_class'],1)
    self.assertEqual(r['diagnostics']['T_S']['omission_people'],1)
    for name,j in [('S_T',16),('T_S',17)]:
        x=r['diagnostics'][name];self.assertEqual(x['n'],j)
        self.assertAlmostEqual(x['main_r2'],[.42127372,.38780193][int(j==17)],6)
        self.assertTrue(np.isfinite(x['response_brier_plus']))
        self.assertTrue(x['train_qc_delete']>0 and x['train_qc_delete']<50)
if __name__=='__main__': unittest.main(verbosity=2)
