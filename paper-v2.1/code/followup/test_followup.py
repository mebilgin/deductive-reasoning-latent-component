"""Run: python -B test_followup.py /absolute/path/to/v2 ."""
from pathlib import Path
import numpy as np, unittest as ut, sys, json
import analysis as a, followup as f
v=Path(sys.argv.pop(1)); data=a.load(v)
class Check(ut.TestCase):
    def test_inputs_and_items(self):
        self.assertTrue(hasattr(f,'items'), 'Missing V2 recomputation and exhaustive item check')
        d=f.locked(v); z=f.items(d)
        self.assertEqual([d.main.sum(),d.masks['design'].sum(),d.masks['paired'].sum()],[1149,1166,1115])
        self.assertEqual((z['pairs'],z['same_run_pairs']),(36,6))
        self.assertEqual(z['cell_count'],9)
        prior=a.critical(d)
        for name,subset in [('all','72'),('remove_two','70')]:
            for tag in ('all','answered','RT'):
                for key in ('T','S','interaction'):
                    self.assertAlmostEqual(z[name][tag][key],prior[subset][tag][key],places=10)
        self.assertEqual(z['support']['eight']['cells'],16*2*8)
        self.assertEqual(z['support']['binary']['cells'],16*2*3*2)
    def test_quality_rank(self):
        self.assertTrue(hasattr(f,'rank_panel'), 'Missing rank and network-mean comparison')
        d=f.locked(v); use=d.masks['design'];r=f.rank_panel(d,use)
        for key,src,tgt in f.DIRECTIONS:
            m=a.summary(a.panel(d,use,quick=True)[key]);g=r[key]
            for target,stored in [('FA3','hidden'),('FA1','hidden1'),('mean','baseline'),('FA3_minus_mean','gain')]:
                self.assertAlmostEqual(g[target],m[stored],places=10)
            self.assertAlmostEqual(g['FA3_minus_network'],g['FA3']-g['network'],places=10)
        fit=a.fit(d.x[use&(d.task==a.T)],3);x=d.x[use&(d.task==a.S)][:4].copy();o,h=a.split50()[0]
        pred=f.network_prediction(fit,x,o,h,d.net);x[:,h]=np.nan
        np.testing.assert_allclose(pred,f.network_prediction(fit,x,o,h,d.net)); self.assertTrue(np.isfinite(pred).all())
        score=f.stability(d,3);self.assertEqual(set(score),{'1','3','4'})
        self.assertTrue(all(0<row['mean']<=1 for row in score.values()))
        res=f.jack(d,use,f.rank_panel,lambda key: key.startswith('FA') and 'minus' in key,only_first=True)
        self.assertEqual(len(res['reduced']),1)
    def test_decoder(self):
        self.assertTrue(hasattr(f,'decode'), 'Missing matched cross-run decoders')
        d=f.locked(v);m=d.main
        folds=list(f.dec_splits(d,m));self.assertEqual(len(folds),65)
        hits=np.zeros(len(m),int)
        for tgt,same,cross,test in folds:
            self.assertEqual(set(d.people[same]),set(d.people[cross]));hits[test]+=1
            self.assertFalse(set(d.people[same|cross])&set(d.people[test]))
            self.assertFalse(set(d.run[same|cross])&set(d.run[test]))
            self.assertFalse(set(d.item[same|cross])&set(d.item[test]))
            self.assertEqual(set(d.task[same]),{tgt});self.assertNotIn(tgt,d.task[cross])
        np.testing.assert_array_equal(hits,m.astype(int))
        target,same,cross,test=folds[0]
        ref=a.readout(d,a.fit(d.x[same],3),same,test)
        dec=f.one_read(d,same,test)
        for i,name in enumerate(['load','valid','neg']):self.assertAlmostEqual(dec[0,i],ref[name])
        stat=f.decode(d,m);self.assertEqual(len(stat),12)
        for k,row in stat.items():
            self.assertAlmostEqual(row['within_auc']-row['cross_auc'],row['difference'])
            self.assertGreaterEqual(row['min_strata'],1);self.assertLessEqual(row['max_strata'],4)
            self.assertEqual(row['n'],16 if k.startswith('T_') else 17)
    def test_calibration(self):
        self.assertTrue(hasattr(f,'rt_panel'), 'Missing disjoint-run calibration')
        d=f.locked(v);r=f.rt_panel(d,d.main)
        for key,src,tgt in f.DIRECTIONS:
            agg=a.summary(a.panel(d,d.main,quick=True)[key]);cur=r[key]
            for m1,m2 in [('uncalibrated','logr2_plus'),('design','logr2_base'),('n','nrt')]:self.assertAlmostEqual(cur[m1],agg[m2],places=9)
            self.assertAlmostEqual(cur['calibrated']-cur['design_calibrated'],cur['vs_design'])
            self.assertAlmostEqual(1-(1-cur['uncalibrated'])*(1-cur['bias_fraction']),cur['oracle_centered'])
        ok=d.main&np.isfinite(d.rt);p=d.people[ok&(d.task==a.T)][0];fold=next(f.rt_folds(d,d.main,a.S,a.T,p));tr,cal,te=fold
        self.assertFalse(set(d.people[tr|cal])&set(d.people[te]));self.assertFalse(set(d.item[tr|cal])&set(d.item[te]))
        orig=f.rt_predictions(d,tr,cal,te);before=d.rt;d.rt=d.rt.copy();d.rt[d.people==p]=77.
        np.testing.assert_array_equal(orig,f.rt_predictions(d,tr,cal,te));d.rt=before
    def test_behavior(self):
        self.assertTrue(hasattr(f,'associations'), 'Missing adjusted joint score tests')
        d=f.locked(v);z=f.associations(d,False); prior=a.item_slopes(d,a.keyed((s:=a.csv(d.dd/'latent_models_float32/factor_scores_main_exclude_roi_outliers.csv'))[(s.n_factors==3)&(s.model_type=='factor_analysis')]))['72']
        self.assertEqual(len(z),6)
        for task in [a.S,a.T]:
            for tag in ['rt','acc','acc_response']:
                row=z[task[0]+'_'+tag]
                for k in ['b','se']:np.testing.assert_allclose(row[k],prior[task][tag][k],atol=1e-10,rtol=1e-10)
                for p,q in [('p','holm'),('flip','flip_holm')]:self.assertTrue(0<=row[p]<=row[q]<=1)
    def test_report(self):
        self.assertTrue(hasattr(f,'study'), 'Missing end-to-end study outputs')
        result=f.study(v); self.assertEqual(result['n_trials'],1149)
        fields={'rank':8,'AUC':36,'RT':4}
        for key,num in fields.items():
            c=result[key];self.assertEqual(c['n_tests'],num);self.assertEqual(c['n_deletions'],17)
            for group,stats in c['intervals'].items():
                for name,info in stats.items():
                    self.assertTrue(info['lo']<=info['estimate']<=info['hi']);self.assertTrue(0<=info['p_approx']<=info['holm']<=1)
                    self.assertEqual(info['against'],.5 if name.endswith('_auc') else 0.)
        aggregate=a.dumps(result); self.assertFalse(any(who in aggregate for who in np.unique(data.people)))
        self.assertNotIn(str(v.resolve()),aggregate)
        if (Path(__file__).parent/'results.json').exists():
            old=json.loads((Path(__file__).parent/'results.json').read_text())
            def compare(x,y):
                if isinstance(x,dict):
                    self.assertEqual(set(x),set(y))
                    for key in x:compare(x[key],y[key])
                elif isinstance(x,str): self.assertEqual(x,y)
                else:np.testing.assert_allclose(x,y,rtol=1e-7,atol=1e-9)
            compare(old,json.loads(aggregate))

if __name__=='__main__': ut.main(verbosity=2)
