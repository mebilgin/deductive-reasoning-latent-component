"""Additional post-hoc controls on processed V2. No raw data exported."""
from pathlib import Path
import json, itertools, sys, warnings
import numpy as np, pandas as pd
from scipy.stats import t
import analysis as a
from analysis import S,T
HERE=Path(__file__).resolve().parent
DIRECTIONS=(('S_T',S,T),('T_S',T,S))

def locked(v):
    v=Path(v)
    for key,sha in json.loads((HERE/'inputs.json').read_text()).items():
        if a.sha(v/key)!=sha: raise ValueError('V2 input mismatch: '+key)
    d=a.load(v)
    assert np.array_equal(np.unique(d.run),[1,2])
    text=['text_key'] if d.reduced else ['premise1','premise2','premise3','conclusion']
    assert not d.e[d.main].drop_duplicates(['task','stim_file']).duplicated(text).any()
    assert (d.e.groupby(['task','stim_file'])[text].nunique()==1).all().all()
    d.item=d.m.stim_file.to_numpy()
    return d

def items(d):
    paired=d.masks['paired']; people=np.unique(d.people[paired]);crit=paired & d.labels[:,1] & ~d.labels[:,2]
    two=crit & (d.task==T) & ~d.labels[:,0]
    I=sorted(set(d.item[two])); targeted=tuple(sorted(set(d.item[two & ~d.good])))
    assert len(targeted)==2 and len(people)==16
    run={s:int(d.run[np.flatnonzero(two & (d.item==s))[0]]) for s in I}
    assert all(len(np.unique(d.run[two & (d.item==s)]))==1 for s in I)
    def calc(indices):
        z={};m=crit & ~np.isin(d.item,list(indices));
        for tag,vals,available in [('all',d.ans,m),('answered',d.ans,m&np.isfinite(d.rt)),('RT',d.rt,m&np.isfinite(d.rt))]:
            result={}
            for name,task in [('S',S),('T',T)]:
                subset=available & (d.task==task)
                tab=pd.DataFrame({'p':d.people[subset],'l':d.labels[subset,0].astype(int),'v':vals[subset]}).groupby(['p','l']).v.mean().unstack()
                assert len(tab)==len(people) and not tab.isna().any().any()
                result[name]=float((tab[1]-tab[0]).mean())
            result['interaction']=result['T']-result['S'];z[tag]=result
        return z
    full=calc(()); ex=calc(targeted)
    pairs={ij:calc(ij)['all']['T'] for ij in itertools.combinations(I,2)}
    same={ij:v for ij,v in pairs.items() if sorted(run[s] for s in ij)==sorted(run[s] for s in targeted)}
    def rank(results):
        other=[v for k,v in results.items() if k!=targeted]
        return {'n_at_or_below':int(sum(v<=results[targeted]+1e-12 for v in results.values())), 'other_T_range':[min(other),max(other)],'other_T_median':np.median(other)}
    binary=[];eight=[]; labels=d.labels.astype(int)@[4,2,1]
    for p in people:
        for task in [S,T]:
            use=paired&(d.people==p)&(d.task==task); eight.extend(np.bincount(labels[use],minlength=8))
            for j in range(3):binary.extend(np.bincount(d.labels[use,j].astype(int),minlength=2))
    def support(counts):
        return dict(cells=len(counts),minimum=min(counts),maximum=max(counts),n_zero=counts.count(0),n_less_than_two=sum(v<2 for v in counts),n_less_than_three=sum(v<3 for v in counts))
    def summary(g):return dict(n=int(g.sum()),n_correct=d.ans[g].sum(),n_answered=np.isfinite(d.rt[g]).sum(),accuracy=d.ans[g].mean())
    return dict(cell_count=len(I),pairs=len(pairs),same_run_pairs=len(same),all=full,remove_two=ex,rank=rank(pairs),rank_in_run=rank(same),
                excluded=summary(two&~d.good),others=summary(two&d.good),other_same_run=summary(two&d.good&(d.run==run[targeted[0]])),
                single_T_deletion_range=[min(tmp:=[calc([s])['all']['T'] for s in I]),max(tmp)],
                support={'eight':support(eight),'binary':support(binary)})

def jack(d,mask,fn,keys,only_first=False):
    """Jackknife all participants (including training-only ones); pointwise intervals."""
    point=fn(d,mask); ids=np.unique(d.people[mask]);n=len(ids)
    removed=[fn(d,mask & (d.people!=person)) for person in (ids[:1] if only_first else ids)]
    if only_first:return {'point':point,'reduced':removed}
    tests=[];intervals={}
    for family,vals in point.items():
        intervals[family]={}
        for key,est in vals.items():
            if not keys(key): continue
            vals_del=np.array([d0[family][key] for d0 in removed]);assert np.isfinite(vals_del).all()
            se=np.sqrt((n-1)/n*a.ss(vals_del-vals_del.mean()));h=se*t.ppf(.975,n-1)
            ref=.5 if key.endswith('_auc') else 0.
            p=float(2*t.sf(abs(est-ref)/se,n-1)) if se>0 else float(est==ref)
            cell=dict(estimate=est,against=ref,se=se,lo=est-h,hi=est+h,p_approx=p,range_of_deletions=[vals_del.min(),vals_del.max()]);intervals[family][key]=cell;tests.append(cell)
    for meta,adj in zip(tests,a.holm(np.array([c['p_approx'] for c in tests]))):meta['holm']=adj
    return dict(point=point,intervals=intervals,n_deletions=n,n_tests=len(tests))

def stability(d,n=100):
    use=d.masks['paired']; ids=np.unique(d.people[use]);assert len(ids)==16
    rng=np.random.default_rng(1113); vals={str(k):[] for k in (1,3,4)}
    for _ in range(n):
        first=np.isin(d.people,rng.permutation(ids)[:8]);
        for key in vals:
            k=int(key)
            u,v=[np.linalg.qr(a.fit(d.x[use&part],k).fa.components_.T)[0] for part in (first,~first)]
            vals[key].append(a.ss(u.T@v)/k)
    return {k:dict(mean=np.mean(x),p10=np.quantile(x,.10),p90=np.quantile(x,.90),splits=n) for k,x in vals.items()}

def network_prediction(f,x,o,h,network):
    # Means of visible source-standardized parcels by available Schaefer network.
    mat=(network[o,None]==np.unique(network[o])[None,:]).astype(float);mat/=mat.sum(axis=0)
    z=(x[:,o]-f.sc.mean_[o])/f.sc.scale_[o]
    coef=np.linalg.lstsq(f.z[:,o]@mat,f.z[:,h],rcond=None)[0]
    return (z@mat@coef)*f.sc.scale_[h]+f.sc.mean_[h]

def rank_panel(d,mask):
    result={};splits=a.split50()
    for name,src,tgt in DIRECTIONS:
        rows=[]
        for person in np.unique(d.people[mask & (d.task==tgt)]):
            tr=mask & (d.task==src) & (d.people!=person); te=mask & (d.task==tgt) & (d.people==person)
            assert not set(d.item[tr])&set(d.item[te]);x=d.x[te]; fits={k:a.fit(d.x[tr],k) for k in (1,3,4)}
            errors=np.zeros(5);total=0.
            for o,h in splits:
                y=x[:,h];total+=a.denominator(y)
                pred3,base=a.predict_hidden(fits[3],x,o,h)
                preds=[pred3,base,a.predict_hidden(fits[1],x,o,h)[0],a.predict_hidden(fits[4],x,o,h)[0],network_prediction(fits[3],x,o,h,d.net)]
                errors+=np.array([a.ss(u-y) for u in preds])
            rows.append(1-errors/total)
        m=np.array(rows);three,mean,one,four,network=m.mean(0)
        result[name]=dict(n=len(m),trials=int((mask&(d.task==tgt)).sum()),FA3=three,mean=mean,FA1=one,FA4=four,network=network,
            FA3_minus_mean=three-mean,FA3_minus_FA1=three-one,FA4_minus_FA3=four-three,FA3_minus_network=three-network,
            positive_mean=int(sum(m[:,0]>m[:,1])),positive_FA1=int(sum(m[:,0]>m[:,2])),positive_network=int(sum(m[:,0]>m[:,4])))
    return result

def dec_splits(d,mask):
    for _,src,tgt in DIRECTIONS:
        for person in np.unique(d.people[mask&(d.task==tgt)]):
            group=mask&(d.task==tgt)&(d.people==person)
            for r in np.unique(d.run[group]):
                te=group&(d.run==r);other=mask&(d.people!=person)&(d.run!=r)
                ids=np.intersect1d(d.people[other&(d.task==src)],d.people[other&(d.task==tgt)])
                tr=other&np.isin(d.people,ids);wi=tr&(d.task==tgt);cr=tr&(d.task==src)
                assert not set(d.item[tr])&set(d.item[te]) and not set(d.people[tr])&set(d.people[te])
                assert set(d.people[wi])==set(d.people[cr]) and len(ids)>1
                yield tgt,wi,cr,te

def one_read(d,tr,te):
    f=a.fit(d.x[tr],3); z=f.z; x=f.sc.transform(d.x[te]); L=d.labels[tr];Y=d.labels[te]
    ftr=f.fa.transform(z);fte=f.fa.transform(x)
    both=np.c_[(ftr-ftr.mean(0))/ftr.std(0),z]
    new=np.c_[(fte-ftr.mean(0))/ftr.std(0),x];result=[]
    for j in range(3):
        subsets=list(a.strata(L,j));assert len(subsets)==4
        direction=np.mean([both[pos].mean(0)-both[neg].mean(0) for pos,neg in subsets],0)
        result.append([a.aucstrat(new[:,sl]@direction[sl],Y,j) for sl in (slice(3),slice(3,None))])
    return np.array(result).T

def decode(d,mask):
    rows=[]
    for task,wi,cr,te in dec_splits(d,mask):
        w=one_read(d,wi,te);c=one_read(d,cr,te);person=d.people[te][0]
        for j,label in enumerate(('load','valid','neg')):
            nstrata=len(list(a.strata(d.labels[te],j)))
            assert np.isfinite(w[:,j]).all()==np.isfinite(c[:,j]).all()==bool(nstrata)
            for i,reprname in enumerate(('FA3','ROI100')):
                rows.append(dict(key=task[0]+'_'+reprname+'_'+label,subject=person,nstrata=nstrata,within=w[i,j],cross=c[i,j],ntr=np.unique(d.people[wi]).size))
    out={}
    for name,table in pd.DataFrame(rows).groupby('key'):
        val=table[table.nstrata>0];tab=val.groupby('subject')[['within','cross']].mean()
        out[name]=dict(n=len(tab),n_runs=len(val),omitted_runs=len(table)-len(val),min_strata=val.nstrata.min(),max_strata=val.nstrata.max(),
           min_train=val.ntr.min(),max_train=val.ntr.max(),within_auc=tab.within.mean(),cross_auc=tab.cross.mean(),difference=(tab.within-tab.cross).mean())
    return out

def rt_folds(d,mask,src,tgt,p):
    tr=mask&(d.task==src)&(d.people!=p)
    target=mask&(d.task==tgt)&np.isfinite(d.rt)
    for run in np.unique(d.run[target&(d.people==p)]):
        te=target&(d.people==p)&(d.run==run);cal=target&(d.people!=p)&(d.run!=run)
        assert cal.any() and te.any() and not set(d.people[tr|cal])&set(d.people[te])
        assert not set(d.item[tr|cal])&set(d.item[te]) and not set(d.run[cal])&set(d.run[te])
        yield tr,cal,te

def rt_predictions(d,tr,cal,te,fit=None):
    if fit is None:fit=a.fit(d.x[tr],3)
    scores=fit.fa.transform(fit.z);mu=scores.mean(0);sd=scores.std(0)
    def block(rows):
        Z=(fit.fa.transform(fit.sc.transform(d.x[rows]))-mu)/sd
        return np.c_[np.ones(rows.sum()),d.labels[rows],Z]
    answered=tr&np.isfinite(d.rt);A=block(answered);B=block(cal);C=block(te)
    y=np.log(d.rt[answered]);yc=np.log(d.rt[cal]);pred=[]
    for width in (4,7):
        b=np.linalg.lstsq(A[:,:width],y,rcond=None)[0]
        delta=(yc-B[:,:width]@b).mean();raw=C[:,:width]@b
        pred.extend((raw,raw+delta))
    return np.column_stack(pred+[np.full(te.sum(),yc.mean())])

def rt_panel(d,mask):
    result={}
    for key,src,tgt in DIRECTIONS:
        wanted=mask&(d.task==tgt)&np.isfinite(d.rt);people=np.unique(d.people[wanted]);out=np.full((len(d.x),5),np.nan);counts=[]
        for p in people:
            fit=a.fit(d.x[mask&(d.task==src)&(d.people!=p)],3)
            for tr,cal,te in rt_folds(d,mask,src,tgt,p):
                assert np.isnan(out[te]).all();out[te]=rt_predictions(d,tr,cal,te,fit);counts.append(cal.sum())
        assert np.array_equal(wanted,np.isfinite(out).all(axis=1))
        y=np.log(d.rt[wanted]);err=out[wanted]-y[:,None];den=a.denominator(y)
        base,bc,aug,ac,avg=1-(err**2).sum(0)/den
        residual=err[:,2]
        result[key]=dict(n=len(y),people=len(people),cal_min=min(counts),cal_max=max(counts),design=base,design_calibrated=bc,uncalibrated=aug,calibrated=ac,mean_only=avg,
            mean_bias=residual.mean(),bias_fraction=residual.mean()**2/np.mean(residual**2),oracle_centered=1-a.denominator(residual)/den,
            vs_design=ac-bc,vs_mean=ac-avg)
    return result

def associations(d,drop):
    import statsmodels.api as sm
    s=a.csv(d.dd/'latent_models_float32/factor_scores_main_exclude_roi_outliers.csv')
    scores=a.keyed(s[(s.n_factors==3)&(s.model_type=='factor_analysis')])
    assert scores[a.K].equals(d.m.loc[d.main,a.K].reset_index(drop=True));f=scores[a.FC].to_numpy();f=(f-f.mean(0))/f.std(0)
    out={};keep=d.main&d.good if drop else d.main
    for task in (S,T):
        for tag in ['rt','acc','acc_response']:
            subset=keep&(d.task==task)
            if tag!='acc':subset=subset&np.isfinite(d.rt)
            who=d.people[subset];X=f[subset[d.main]]
            y=np.log(d.rt[subset]) if tag=='rt' else d.ans[subset]
            Z=np.c_[np.ones(len(y)),pd.get_dummies(who,drop_first=True,dtype=float).to_numpy(),pd.get_dummies(d.item[subset],drop_first=True,dtype=float).to_numpy()]
            A=np.c_[Z,X];assert np.linalg.matrix_rank(A)==A.shape[1]
            fit=sm.OLS(y,A).fit().get_robustcov_results(cov_type='cluster',groups=who,use_correction=True,use_t=True)
            test=fit.f_test(np.eye(A.shape[1])[-3:]);ids=np.unique(who)
            assert int(test.df_denom)==len(ids)-1
            # Reference check: sign-flip of restricted-model participant scores. Approximate:
            # shared fitted nuisance coefficients and fixed factor basis are held constant.
            Q=np.linalg.qr(Z)[0];W=X-Q@(Q.T@X);e=y-Q@(Q.T@y)
            U=np.array([W[who==p].T@e[who==p] for p in ids]);B=np.linalg.inv(U.T@U)
            bits=1.-2.*((np.arange(2**len(ids))[:,None]>>np.arange(len(ids)))&1);V=bits@U
            stat=np.einsum('ij,ij->i',V@B,V);pf=float((stat>=stat[0]-1e-10).mean())
            out[task[0]+'_'+tag]=dict(n=len(y),n_subjects=len(ids),n_items=len(np.unique(d.item[subset])),b=fit.params[-3:].tolist(),se=fit.bse[-3:].tolist(),
                F=float(test.fvalue),df_den=int(test.df_denom),p=float(test.pvalue),flip=pf)
    for field,name in [('p','holm'),('flip','flip_holm')]:
        for row,adj in zip(out.values(),a.holm(np.array([z[field] for z in out.values()]))):row[name]=adj
    return out

def study(v):
    d=locked(v);design=d.masks['design']
    result=dict(n_trials=int(d.main.sum()),n_design=int(design.sum()),n_participants=len(np.unique(d.people[d.main])),n_paired=len(np.unique(d.people[d.masks['paired']])),
                items=items(d),fixed_effects=associations(d,False),fixed_effects_70=associations(d,True),stability=stability(d))
    result['rank']=jack(d,design,rank_panel,lambda key:'_minus_' in key)
    result['AUC']=jack(d,d.main,decode,lambda key:key.endswith('_auc') or key=='difference')
    result['AUC_design']=decode(d,design)
    result['RT']=jack(d,d.main,rt_panel,lambda key:key.startswith('vs_'))
    result['RT_design']=rt_panel(d,design);result['RT_70']=rt_panel(d,d.masks['items70'])
    return result

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('v2',type=Path);parser.add_argument('output',type=Path)
    cfg=parser.parse_args();report=study(cfg.v2)
    with cfg.output.open('x',encoding='utf-8') as stream:stream.write(a.dumps(report)+'\n')
    print('Wrote aggregate results:',report['n_trials'],'main trials,',report['n_design'],'design-eligible trials.')
