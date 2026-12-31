"""Analysis of processed trials only. Run via run.py. No unpickling or network access."""
from pathlib import Path
from types import SimpleNamespace
import hashlib, json, warnings
import numpy as np, pandas as pd, scipy, sklearn, nibabel as nib
from nibabel.processing import resample_from_to
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import FactorAnalysis
from sklearn.exceptions import ConvergenceWarning
from scipy.stats import t
warnings.filterwarnings('error',category=ConvergenceWarning)
A=['subject','task','run']; K=A+['beta_volume_index']; S,T='Syllogisms','Transitive'; raw='trialwise_roi_betas_schaefer100_raw.csv'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def csv(p):return pd.read_csv(p,float_precision='round_trip')
def keyed(x,key=K):
    assert not x.duplicated(key).any()
    return x.sort_values(key).reset_index(drop=True)
def zqc(x,groups):
    z=np.empty_like(x)
    for ii in groups:
        u=x[ii];z[ii]=(u-u.mean(0))/np.where(u.std(0)>0,u.std(0),1.)
    return z


def load(v):
    v=Path(v); dd=v/'data/derivatives'; r=v/'results'; p=dd/'roi_matrices_float32'
    m=keyed(csv(p/'metadata_schaefer100_qc.csv')); w=keyed(csv(p/raw)); names=csv(p/'roi_labels_schaefer100.csv')
    diag=keyed(csv(r/'qc_lss_float32/lss_design_diagnostics.csv'));fd=keyed(csv(r/'tables/fmriprep_qc_summary.csv'),A)
    digest=sha(p/raw); reduced=digest=="99dfde513d0d68404187ba78ce389dcbbd7610723b1482a3c0ad2faa64b36e05"
    assert reduced or digest=="45746761ee6b36ed538454a9454597a8fe6af691b151e80b04af32260f24e04c"
    assert digest==json.loads((p/raw).with_suffix('.provenance.json').read_text())['raw_csv_sha256']
    assert w[K].equals(m[K]) and diag[K].equals(m[K]) and w.trial_index.equals(m.trial_index)
    e=csv(dd/'events_clean/all_events_clean.csv'); e=m[A+['trial_index']].merge(e[e.is_reasoning],on=A+['trial_index'],how='left',validate='1:1')
    np.testing.assert_allclose(e.onset_original+6,m.onset_conclusion,atol=1e-7,rtol=0)
    for k in ('accuracy','response_time','load'):np.testing.assert_allclose(e[k],m[k],equal_nan=True)
    for k in ('validity','polarity','stim_file','trial_type_corrected'): assert e[k].notna().all() and np.array_equal(e[k].to_numpy(),m[k].to_numpy())
    cols=list(names.column); assert cols==[f'roi_{i:03d}' for i in range(1,101)]
    x=w[cols].to_numpy(dtype=float); assert np.isfinite(x).all() and x.shape==(1206,100)
    people=m.subject.to_numpy(); task=m.task.to_numpy(); rt=m.response_time.to_numpy(); ans=m.accuracy.to_numpy()
    assert (rt[np.isfinite(rt)]>0).all() and (ans[~np.isfinite(rt)]==0).all()
    z=zqc(x,m.groupby(['subject','run']).groups.values());norm=np.linalg.norm(z,axis=1);out=norm>norm.mean()+3*norm.std()
    f=m[A].merge(fd,on=A,how='left',validate='m:1');assert f.qc_status.equals(m.motion_qc_status)
    fail=((f.mean_fd>=.30)|(f.prop_fd_gt_05>=.15)).to_numpy(); assert np.array_equal(fail,m.motion_fail_run)
    main=~(fail|out);assert np.array_equal(main,m.usable_main) and np.array_equal(out,m.roi_outlier)
    vif=diag.target_vif.to_numpy(); assert np.isfinite(vif).all(); both=np.isin(people,np.intersect1d(people[main&(task==S)],people[main&(task==T)]))
    ii=m.stim_file.str.lower();good=~ii.isin(['ebb_2_true_affirm.wav','wes_2_true_affirm.wav']).to_numpy(); clean=good&~ii.eq('drup_3_true_negate.wav').to_numpy()
    nofail=~np.isin(people,people[fail]);labels=np.column_stack([m.load==3,m.validity,m.polarity=='negate']).astype(bool)
    masks=dict(main=main,paired=main&both,items70=main&good,items69=main&clean,design=~fail&(vif<=50),old70=nofail&good,passonly=main&(m.motion_qc_status.to_numpy()=='PASS'),correct=main&(ans==1))
    net=names.roi_label.str.split('_').str[2].to_numpy();hemi=names.roi_label.str.split('_').str[1].to_numpy();assert len(np.unique(net))==7
    run=m.run.to_numpy();use=main;subj=people
    return SimpleNamespace(**locals())

def fit(train,k):
    sc=StandardScaler().fit(train); z=sc.transform(train)
    fa=FactorAnalysis(n_components=k,tol=.01,svd_method='randomized',random_state=42,max_iter=1000).fit(z)
    return SimpleNamespace(sc=sc,z=z,fa=fa,cov=fa.get_covariance())

def split50():
    rng=np.random.default_rng(38292);pairs=[]
    for _ in range(10):
        a,b=np.split(rng.permutation(100),2);pairs.extend([(a,b),(b,a)])
    return pairs

def predict_hidden(f,x,ob,hi):
    # Only the observed test columns are read. Compare against a train-calibrated regional slope.
    zz=(x[:,ob]-f.sc.mean_[ob])/f.sc.scale_[ob]
    beta=np.linalg.solve(f.cov[np.ix_(ob,ob)],f.cov[np.ix_(ob,hi)])
    pred=(zz-f.fa.mean_[ob])@beta+f.fa.mean_[hi]
    base=zz.mean(1,keepdims=True)@np.linalg.lstsq(f.z[:,ob].mean(1,keepdims=True),f.z[:,hi],rcond=None)[0]
    return tuple(y*f.sc.scale_[hi]+f.sc.mean_[hi] for y in (pred,base))

def ss(x):return float(np.square(x).sum())
def denominator(x):return ss(x-x.mean(0))
def score(f,x):
    z=f.sc.transform(x); pred=f.sc.inverse_transform(f.fa.transform(z)@f.fa.components_+f.fa.mean_)
    return 1-ss(x-pred)/denominator(x)

from sklearn.linear_model import LogisticRegression
from scipy.linalg import subspace_angles

def blocks(labels):
    return [(np.flatnonzero(labels!=g),np.flatnonzero(labels==g)) for g in np.unique(labels)]

def rscore(x,y):
    assert denominator(x)>0
    return 1-ss(x-y)/denominator(x)

def cond_mask(f,x,sets,runs=None,fac1=None,partial=None):
    # Evaluate only hidden features. Diagnostic error contrasts are computed AFTER prediction.
    se=np.zeros(3); st=0.;swr=np.zeros(3); spar=np.zeros(3)
    for ob,hi in sets:
        assert len(set(ob)&set(hi))==0
        real=x[:,hi]; yh,base=predict_hidden(f,x,ob,hi); st+=denominator(real)
        se[:2]+=ss(real-yh),ss(real-base)
        if fac1 is not None:se[2]+=ss(real-predict_hidden(fac1,x,ob,hi)[0])
        if runs is not None:
            for r in np.unique(runs):
                ind=runs==r;swr+=denominator(real[ind]),denominator((real-base)[ind]),denominator((real-yh)[ind])
        if partial is not None:
            ind,Q=partial
            def perr(v):
                z=v[ind];return ss(z-Q@(Q.T@z))
            spar+=perr(real),perr(real-base),perr(real-yh)
    out=dict(hidden=1-se[0]/st,baseline=1-se[1]/st,gain=(se[1]-se[0])/st)
    if fac1 is not None:out.update(hidden1=1-se[2]/st,over1=(se[2]-se[0])/st)
    if runs is not None:out['within_run_gain']=(swr[1]-swr[2])/swr[0]
    if partial is not None:out['partial_gain']=(spar[1]-spar[2])/spar[0]
    return out

def readout(d,f,tr,te):
    # Training and target conditions are known experimental variables for behavior only.
    z=f.fa.transform(f.z);y=f.fa.transform(f.sc.transform(d.x[te]));lab=d.labels[tr];tar=d.labels[te]
    ava=np.isfinite(d.rt[tr]);avb=np.isfinite(d.rt[te]);out={}
    mu,sd=z.mean(0),z.std(0);z=(z-mu)/sd;y=(y-mu)/sd
    for j,k in enumerate(['load','valid','neg']):
        # Conditional AUC. Equal weights for the four strata.
        pairs=list(strata(lab,j));assert len(pairs)==4
        direction=np.mean([z[p].mean(0)-z[n].mean(0) for p,n in pairs],0)
        scores=y@direction;out[k]=aucstrat(scores,tar,j);out[k+'_strata']=len(list(strata(tar,j)))
    for tag,L,R in [('base',lab,tar),('plus',np.c_[lab,z],np.c_[tar,y])]:
        for key,ia,ib in [('acc',np.ones(len(L),bool),np.ones(len(R),bool)),('resp',ava,avb)]:
            if np.all(d.ans[tr]==1) and np.all(d.ans[te]==1):continue  # correct-only: no accuracy endpoint
            model=LogisticRegression(C=1.,solver='lbfgs',tol=1e-8,max_iter=1000).fit(L[ia],d.ans[tr][ia]);yp=model.predict_proba(R[ib])[:,1]
            out[key+tag]=np.mean((yp-d.ans[te][ib])**2)
        X=np.c_[np.ones(len(L)),L];Y=np.c_[np.ones(len(R)),R]
        pred=Y[avb]@np.linalg.lstsq(X[ava],np.log(d.rt[tr][ava]),rcond=None)[0]; yy=np.log(d.rt[te][avb])
        out['sse'+tag]=ss(yy-pred);out['mse'+tag]=np.mean((yy-pred)**2)
    out.update(logsum=yy.sum(),logsq=ss(yy),rt_n=len(yy),rt_delta=out['msebase']-out['mseplus'])
    if 'accbase' in out:out.update(acc_delta=out['accbase']-out['accplus'],resp_delta=out['respbase']-out['respplus'])
    return out

def strata(L,j):
    k,h=[i for i in range(3) if i!=j]
    for u in range(4):
        s=(L[:,k]==bool(u//2))&(L[:,h]==bool(u%2));p=s&L[:,j];n=s&~L[:,j]
        if p.any() and n.any():yield p,n

def aucstrat(y,L,j):
    vals=[]
    for p,n in strata(L,j):
        delta=y[p,None]-y[None,n];vals.append((delta>0).mean()+.5*(delta==0).mean())
    return float(np.mean(vals)) if vals else np.nan  # no eligible stratum, counted below

def random_score(z,f,x):
    # One bank of random orthogonal projections, not a task-specificity null.
    rng=np.random.default_rng(744);u=np.linalg.qr(rng.standard_normal((250,100,3)),mode='reduced')[0]
    zhat=(z@u)@np.swapaxes(u,-1,-2);return 1-np.mean(np.sum(((z-zhat)*f.sc.scale_)**2,axis=(1,2)))/denominator(x)

def panel(d,mask,rich=False,quick=False):
    raw=d.x;cent=raw-raw.mean(1,keepdims=True);res={}
    for tag,src,tgt in [('S_T',S,T),('T_S',T,S)]:
        folds=[]
        for who in np.unique(d.people[mask&(d.task==tgt)]):
            te=mask&(d.task==tgt)&(d.people==who); tr=mask&(d.task==src)&(d.people!=who); wi=mask&(d.task==tgt)&(d.people!=who)
            assert not set(d.people[te])&set(d.people[tr|wi]) and not set(d.m.stim_file[tr])&set(d.m.stim_file[te])
            x=raw[te];f=fit(raw[tr],3);one=fit(raw[tr],1);z=f.sc.transform(x)
            out=dict(ntrain=tr.sum(),ntest=te.sum(),fa3=score(f,x),fa1=score(one,x),within=score(fit(raw[wi],3),x))
            out['within_minus_cross']=out['within']-out['fa3'];out['diff1']=out['fa3']-out['fa1']
            partial=None
            if rich:
                idx=np.isfinite(d.rt[te]);w=d.m.loc[te].copy();w=w.iloc[np.flatnonzero(idx)];ev=d.e[te].iloc[np.flatnonzero(idx)]
                nchars=ev['text_length'].to_numpy() if d.reduced else sum(ev[k].str.len().to_numpy() for k in ('premise1','premise2','premise3','conclusion'))
                # Test-side diagnostic projection: not an input to any model.
                reg=np.c_[np.ones(len(w)),w.run,w.beta_volume_index,np.log(w.response_time),w.accuracy,nchars,ev.duration_original,d.labels[te][idx],np.log(d.vif[te][idx])].astype(float)
                U,sv,_=np.linalg.svd(reg,full_matrices=False);Q=U[:,sv>sv[0]*1e-11];assert Q.shape[1]<len(w)-1;partial=idx,Q
            out.update(cond_mask(f,x,split50(),d.run[te],one,partial))
            if rich or quick:
                for group,label in [(d.net,'net'),(d.hemi,'hemi')]:
                    held=cond_mask(f,x,blocks(group),fac1=one)
                    out.update({label+'_'+k:v for k,v in held.items()})
            out.update(readout(d,f,tr,te))
            if not quick:
                out['fa4']=score(fit(raw[tr],4),x);out['row_centered']=score(fit(cent[tr],3),cent[te])
                L=np.linalg.eigh(f.z.T@f.z)[1][:,-3:];out['pca3']=rscore(x,f.sc.inverse_transform((z@L)@L.T))
                out['uniform']=rscore(x,f.sc.inverse_transform(np.broadcast_to(z.mean(1,keepdims=True),z.shape)))
                if rich:out['random']=random_score(z,f,x)
            folds.append(out)
        res[tag]=pd.DataFrame(folds)
    return res

def summary(g):
    out=g.mean().to_dict();out['n']=len(g);out['ntrials']=g.ntest.sum();out['nrt']=g.rt_n.sum()
    for col in ['gain','over1','within_run_gain','partial_gain','net_gain','hemi_gain','rt_delta','acc_delta','resp_delta']:
        if col in g:out[col+'_positive']=(g[col]>0).sum()
    for nm in ['base','plus']:out['logr2_'+nm]=1-g['sse'+nm].sum()/(g.logsq.sum()-g.logsum.sum()**2/g.rt_n.sum())
    for key in ('load','valid','neg'):
        out[key+'_n']=int(g[key].notna().sum());out[key+'_min_strata']=int(g[key+'_strata'].min())
    if 'accplus' in g:
        for k in ('accbase','accplus','respbase','respplus'):
            out['pooled_'+k]=np.average(g[k],weights=g.ntest if k.startswith('acc') else g.rt_n)
    out['logdiff']=out['logr2_plus']-out['logr2_base'];return out

def jk(d,mask,point):
    ids=np.unique(d.people[mask]);n=len(ids);res={}
    reps=[{k:summary(tb) for k,tb in panel(d,mask&(d.people!=j),quick=True).items()} for j in ids]
    for key in point:
        res[key]={}
        for met in ['fa3','diff1','within_minus_cross','gain','over1','net_gain','hemi_gain','within_run_gain','logdiff','acc_delta','resp_delta','load','valid','neg']:
            v=np.array([r[key][met] for r in reps]);h=t.ppf(.975,n-1)*np.sqrt((n-1)/n*ss(v-v.mean()));est=point[key][met];res[key][met]=[est-h,est+h]
    return res

def dumps(result):
    return json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False,default=lambda v:v.item())


def transfer(d,small=False):
    samples={}; checks=[];points={};intervals={}
    saved=csv(d.r/'validation_loso_float32/loso_fold_results.csv')
    for maskname,mask in d.masks.items():
        z=panel(d,mask,rich=maskname in ['main','paired','design','old70']);samples[maskname]={k:summary(v) for k,v in z.items()}
        if maskname=='paired':
            points={key:g[['gain','over1','net_gain','hemi_gain']].round(9).to_dict(orient='list') for key,g in z.items()}
        if maskname=='main':
            for key,target in [('S_T',T),('T_S',S)]:
                for metric,method,rank,ref in [('fa3','FA',3,'cross_task'),('within','FA',3,'within_task'),('fa1','FA',1,'cross_task'),('pca3','PCA',3,'cross_task'),('row_centered','FA',3,'cross_task')]:
                    cond='global_amplitude_removed' if metric=='row_centered' else 'original'
                    rows=saved[(saved.condition==cond)&(saved.target_task==target)&(saved.reference==ref)&(saved.family==method)&(saved.k==rank)].sort_values('heldout_subject')
                    assert np.array_equal(rows.heldout_subject.to_numpy(),np.unique(d.people[mask&(d.task==target)]))
                    checks.extend(abs(rows.r2.to_numpy()-z[key][metric].to_numpy()))
        if not small and maskname in ['paired','main']:
            intervals[maskname]=jk(d,mask,samples[maskname])
    assert len(checks)==165 and max(checks)<1e-9
    return dict(samples=samples,points=points,limits=intervals,agreement=max(checks),checked=len(checks))


def signs(x):
    """Exact two-sided sign-flip on participant differences, assuming sign symmetry."""
    n=len(x);assert 1<n<=18 and np.isfinite(x).all()
    bits=(np.arange(1<<n)[:,None]>>np.arange(n))&1
    null=(bits*2.-1.)@x
    return np.mean(abs(null)>=abs(x.sum(0))-1e-11,axis=0)

def holm(p):
    order=np.argsort(p);mult=np.arange(len(p),0,-1)
    return np.minimum(1,np.maximum.accumulate(p[order]*mult))[np.argsort(order)]

def conditions(d,include):
    # Fixed 3-factor scores, not a refit. Task contrasts use paired subject means;
    # other contrasts compare within tasks first and give each task weight 1/2.
    f=csv(d.dd/'latent_models_float32/factor_scores_main_exclude_roi_outliers.csv');scores=keyed(f[(f.n_factors==3)&(f.model_type=='factor_analysis')]);fc=['factor_01','factor_02','factor_03']
    assert scores[K].equals(d.m.loc[d.use,K].reset_index(drop=True)) and not (include&~d.use).any()
    z=scores.loc[include[d.use]].copy(); names=sorted(z.subject.unique()); assert len(names)==16
    rows=[]; tags=[]
    for ef,lab in [('task',S),('load',3),('validity',True),('polarity','negate')]:
        group=['subject'] if ef=='task' else ['subject','task'];u=z[ef].eq(lab)
        delta=z[u].groupby(group)[fc].mean()-z[~u].groupby(group)[fc].mean()
        assert not delta.isna().any().any() and len(delta)==len(names)*len(group)
        rows.append(delta.groupby(level=0).mean().loc[names].to_numpy());tags.extend([ef+'_F'+str(i) for i in (1,2,3)])
    y=np.column_stack(rows);pv=signs(y);ph=holm(pv)
    return {name:dict(mean=y[:,j].mean(),paired_p=pv[j],holm12=ph[j]) for j,name in enumerate(tags)}


def rt_sensitivity(d):
    import statsmodels.formula.api as smf, statsmodels, statsmodels.api as sm
    f=csv(d.dd/'latent_models_float32/factor_scores_main_exclude_roi_outliers.csv');data=f[(f.n_factors==3)&(f.model_type=='factor_analysis')].copy()
    data['task_cat']=data.task;data['load_cat']='load_'+data.load.astype(int).astype(str);data['validity_cat']=np.where(data.validity.astype(str).str.lower()=='true','valid_true','valid_false');data['polarity_cat']=data.polarity
    def zfac(df):
        df=df.copy()
        for f in ['factor_01','factor_02','factor_03']:df['z_'+f]=(df[f]-df[f].mean())/df[f].std(ddof=0)
        return df
    rt=zfac(data[data.response_time>0]);rt['log_rt']=np.log(rt.response_time)
    dfiles=d.r/'float32_rerun/tables';saved=csv(dfiles/'behavior_rt_models_main_exclude_roi_outliers.csv')
    out={'statsmodels':statsmodels.__version__,'n':len(rt),'clustered':{},'mixed':{}};diff=[]
    for name,g in saved.groupby('model_name'):
        # Use explicit terms, not executable model strings read from the input tables.
        cols=[] if name=='baseline' else (['z_factor_01','z_factor_02','z_factor_03'] if name=='combined' else ['z_factor_'+name[-2:]])
        rhs=' + '.join(cols+['C(task_cat)','C(load_cat)','C(validity_cat)','C(polarity_cat)']+[c+':C(task_cat)' for c in cols]);form='log_rt ~ '+rhs
        assert g.formula.eq(form).all();model=smf.ols(form+' + C(subject)',rt).fit();rob=model.get_robustcov_results(cov_type='cluster',groups=rt.subject)
        st=g.set_index('term').loc[model.model.exog_names]
        diff.append([np.max(abs(st.estimate.to_numpy()-rob.params)),np.max(abs(st.p_value.to_numpy()-rob.pvalues))])
        if name not in ('combined','single_factor_02'):continue
        j=model.model.exog_names.index('z_factor_02');j2=model.model.exog_names.index('z_factor_02:C(task_cat)[T.Transitive]')
        vec=np.eye(len(rob.params));joint=rob.f_test(vec[[j,j2]]); trans=rob.t_test(vec[j]+vec[j2]);cnt=[i for i,n in enumerate(model.model.exog_names) if n.startswith('z_factor_')]
        out['clustered'][name]=dict(beta=rob.params[j],se=rob.bse[j],p=rob.pvalues[j],transitive_slope=rob.params[j]+rob.params[j2],transitive_p=float(np.asarray(trans.pvalue).item()),joint_f2_p=float(joint.pvalue),joint_all_factors_p=float(rob.f_test(vec[cnt]).pvalue))
        out['clustered'][name]['all_interactions_p']=float(rob.f_test(vec[[i for i in cnt if ':' in model.model.exog_names[i]]]).pvalue)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                fitm=smf.mixedlm(form,rt,groups=rt.subject).fit(reml=False,method='lbfgs',maxiter=500,disp=False)
                if not np.isfinite(fitm.llf):raise ValueError('non-finite likelihood')
                out['mixed'][name]=dict(beta=fitm.params['z_factor_02'],se=fitm.bse['z_factor_02'],p=fitm.pvalues['z_factor_02'],converged=bool(fitm.converged),random_intercept_var=fitm.cov_re.iloc[0,0],llf=fitm.llf)
            except (ValueError,np.linalg.LinAlgError):out['mixed'][name]=dict(fit_failed=True)
            out['mixed'][name]['singular_warning']=any('singular' in str(w.message).lower() for w in caught)
        if name=='combined':
            acc={}
            for label,dataframe in [('all',zfac(data)),('responded',rt)]:
                model=smf.glm('accuracy ~ '+rhs+' + C(subject)',dataframe,family=sm.families.Binomial()).fit(maxiter=200,cov_type='cluster',cov_kwds={'groups':dataframe.subject})
                acc[label]=dict(n=len(dataframe),converged=bool(model.converged),terms={n:[model.params[n],model.pvalues[n]] for n in model.params.index if n.startswith('z_factor_')})
            out['accuracy']=acc
    out['max_ols_coef_error'],out['max_ols_p_error']=np.max(diff,axis=0);return out


FC=['factor_01','factor_02','factor_03']
def task_interactions(d,z):
    # Within-person task difference in each condition contrast, tested as a vector.
    out={}; pp=[]
    for cond,lev in [('load',3),('validity',True),('polarity','negate')]:
        ix=z[cond]==lev
        def agg(sub):return sub.groupby(['subject','task'])[FC].mean()
        diff=agg(z[ix])-agg(z[~ix]);a=diff.xs(S,level=1)-diff.xs(T,level=1)
        v=a.to_numpy();assert v.shape==(16,3) and np.isfinite(v).all()
        u=(np.arange(1<<16)[:,None]>>np.arange(16))&1
        stat=np.sum(((2.*u-1.)@v)**2,axis=1);p=np.mean(stat>=ss(v.sum(0))-1e-11)
        pp.append(p);out[cond]=dict(difference=v.mean(0).tolist(),p=p)
    for k,h in zip(out,holm(np.array(pp))):out[k]['holm3']=h
    return out

def critical(d):
    out={}
    for name,keep in [('72',d.main),('70',d.good),('69',d.clean)]:
        m=d.masks['paired']&keep&d.labels[:,1]&~d.labels[:,2];out[name]={}
        for typ,ind,vec in [('all',m,d.ans),('answered',m&np.isfinite(d.rt),d.ans),('RT',m&np.isfinite(d.rt),d.rt)]:
            u=d.m.loc[ind,['subject','task','load']].copy();u['y']=vec[ind]
            tab=u.groupby(['subject','task','load']).y.mean().unstack(['task','load']).dropna()
            a=tab[(S,3)]-tab[(S,2)];b=tab[(T,3)]-tab[(T,2)];inter=(b-a).to_numpy()
            out[name][typ]=dict(n=len(a),S=a.mean(),T=b.mean(),interaction=inter.mean(),p=signs(inter),
                cell_counts={f'{t[0]}{int(l)}':n for (t,l),n in u.groupby(['task','load']).size().items()})
    return out

def item_slopes(d,scores):
    # OLS within tasks, fixed participant and fixed stimulus intercepts;
    # accuracy sensitivity uses a linear probability model for comparable risk differences.
    import statsmodels.formula.api as smf
    res={};x=scores[FC].to_numpy();z=(x-x.mean(0))/x.std(0)
    for key,keep in [('72',d.main),('70',d.good),('69',d.clean)]:
        res[key]={}
        for task in [S,T]:
            res[key][task]={}
            for typ,inc in [('rt',np.isfinite(d.rt)),('rt_correct',d.ans==1),('acc',d.main),('acc_response',np.isfinite(d.rt))]:
                sel=d.main&keep&(d.task==task)&inc
                v=d.m.loc[sel,['subject','stim_file','run','beta_volume_index']].copy()
                v[FC]=z[sel[d.main]];v['outcome']=np.log(d.rt[sel]) if typ.startswith('rt') else d.ans[sel]
                m=smf.ols('outcome ~ C(subject) + C(stim_file) + '+' + '.join(FC),v).fit()
                assert m.model.rank==len(m.params)
                rr=m.get_robustcov_results(cov_type='cluster',groups=v.subject,use_t=True)
                res[key][task][typ]=dict(n=len(v),n_people=v.subject.nunique(),n_items=v.stim_file.nunique(),
                    b=rr.params[-3:].tolist(),se=rr.bse[-3:].tolist(),ci=rr.conf_int()[-3:].tolist())
    return res

def subspaces(d):
    mask=d.masks['paired'];ids=np.unique(d.people[mask]);assert len(ids)==16
    rng=np.random.default_rng(1113);rows=[];byrank={str(k):[] for k in (1,3,4)}
    for _ in range(100):
        a=np.isin(d.people,rng.permutation(ids)[:8])
        for k in (1,3,4):
            pair=[[fit(d.x[mask&half&(d.task==task)],k).fa.components_.T for task in (S,T)] for half in (a,~a)]
            def overlap(i,j):return np.cos(subspace_angles(pair[0][i],pair[1][j]))**2
            s,t=overlap(0,0).mean(),overlap(1,1).mean()
            for i,j in [(0,1),(1,0)]:
                sim=overlap(i,j);byrank[str(k)].append([sim.mean(),s,t])
                if k==3:rows.append([sim.mean(),*np.sort(sim)[::-1]])
    return dict(n=len(rows),mean=np.mean(rows,axis=0).tolist(),q=np.quantile(rows,[.1,.5,.9],axis=0).tolist(),
        byrank={k:dict(zip(['cross','S','T'],np.mean(v,0))) for k,v in byrank.items()})

def task_axis(z):
    # Fixed archive orientation; interaction depends on sign/rotation, omnibus norm does not.
    w=z.groupby(['subject','task'])[FC].mean();v=(w.xs(S,level=1)-w.xs(T,level=1)).to_numpy()
    assert v.shape==(16,3);sign=1.-2*((np.arange(1<<16)[:,None]>>np.arange(16))&1)
    def p(x):return np.mean(((sign@x)**2).sum(1)>=ss(x.sum(0))-1e-11)
    return dict(omnibus_p=p(v),profile_p=p(v-v.mean(1,keepdims=True)))

def tensor_check(d):
    q=d.dd/'tucker_float32';mask=d.masks['paired'];out={}
    for key,levels in [('load',[2,3]),('validity',[True,False]),('polarity',['affirm','negate'])]:
        stem=f'tensor_{key}_tucker_secondary_convergent_final'
        ids=csv(q/(stem+'_subject_labels.csv')).subject.tolist();assert ids==sorted(set(d.people[mask]))
        assert csv(q/(stem+'_task_labels.csv')).task.tolist()==[S,T]
        assert csv(q/(stem+'_condition_labels.csv')).condition.tolist()==levels
        b=np.array([d.x[mask&(d.people==i)&(d.task==task)&(d.m[key].to_numpy()==lev)].mean(0)
             for i in ids for task in (S,T) for lev in levels]).reshape(len(ids),2,2,100)
        v=np.load(q/(stem+'.npy'),allow_pickle=False)
        np.testing.assert_allclose(v,b,atol=1e-6,rtol=1e-6)
        y=np.load(q/f'reconstructed_{key}_s4_t2_c2_r4_tucker_secondary_convergent_final.npy',allow_pickle=False)
        assert y.shape==b.shape and np.isfinite(y).all();out[key]=1-ss(v-y)/ss(v-v.mean())
    return out

def secondary(d):
    f=csv(d.dd/'latent_models_float32/factor_scores_main_exclude_roi_outliers.csv');z=keyed(f[(f.n_factors==3)&(f.model_type=='factor_analysis')])
    assert z[K].equals(d.m.loc[d.main,K].reset_index(drop=True))
    for col in ['accuracy','response_time','load','validity','polarity']:
        assert z[col].equals(d.m.loc[d.main,col].reset_index(drop=True))
    x=d.x[d.main];b=fit(x,3);sc=b.fa.transform(b.z);orig=z[FC].to_numpy()
    sign=np.sign((orig*sc).sum(0));err=np.max(abs(orig-sc*sign));assert err<1e-5,err
    loads=b.fa.components_.T*sign
    res=dict(nmain=len(z),max_score_error=err,loadings=loads.tolist(),parcels=d.names.roi_label.tolist(),
        corr_mean=np.corrcoef(np.c_[x.mean(1),orig].T)[0,1:].tolist(),task_n={},
        vif_high=(d.vif>50).sum(),vif_kept_max=d.vif[d.main].max(),vif_max=d.vif.max(),
        n_motion=d.fail.sum(),n_roi=d.out.sum(),n_acq=len(d.fd),n_questionable=(d.main&(d.m.motion_qc_status=='QUESTIONABLE')).sum(),
        n_out_vif=(d.out&(d.vif>50)).sum(),n_both_excluded=(d.fail&d.out).sum(),
        extreme_energy=max(ss(d.x[d.people==a]) for a in np.unique(d.people))/ss(d.x))
    for task in [S,T]:
        a=d.main&(d.task==task);res['task_n'][task]=dict(total=a.sum(),missing=(a&~np.isfinite(d.rt)).sum(),
            correct=d.ans[a].sum(),orig_diff=((d.task==task)&(d.e.trial_type_original!=d.e.trial_type_corrected)).sum(),
            n_stim=d.m.loc[a,'stim_file'].nunique(),n_runs=len(d.m.loc[a,A].drop_duplicates()),median_rt=np.nanmedian(d.rt[a]))
    tt=d.r/'float32_rerun/tables';sel=csv(tt/'factor_model_selection_main_exclude_roi_outliers.csv');sel=sel[sel.model_type=='factor_analysis']
    assert (sel.n_trials_used==len(z)).all();res['cv']={}
    for _,row in sel.iterrows():res['cv'][str(int(row.n_factors))]=dict(r2=row.mean_test_reconstruction_r2,ll=row.mean_test_log_likelihood)
    res['stability']={}
    for name in ['split_half','bootstrap']:
        st=csv(tt/f'{name}_factor_stability_main_exclude_roi_outliers_perm1000.csv')
        res['stability'][name]={str(j):dict(n=len(g),mean=g.mean_factor_congruence.mean()) for j,g in st.groupby('n_factors')}
    res['same_positions']=bool((d.m.groupby(['task','stim_file'])[['run','beta_volume_index']].nunique()==1).all().all())
    res['n_controls']=d.m.n_control_trials.max()
    pc=d.masks['paired'];res.update(task_axis=task_axis(z[pc[d.main]]),conditions=conditions(d,pc),conditions70=conditions(d,pc&d.good),
        interactions=task_interactions(d,z[pc[d.main]]),critical=critical(d),item=item_slopes(d,z),
        tucker=tensor_check(d),rt=rt_sensitivity(d),split=subspaces(d))
    return res


def extra_folds(d):
    # Separate metric changes from changes in estimator/sample. Also assess masked prediction at k=4.
    bridge={};alt={}
    for key,src,tgt in [('S_T',S,T),('T_S',T,S)]:
        sets=split50();rows=[];bb=[]
        for mask,tag in [(d.main,'main'),(d.masks['old70'],'old')]:
            for who in np.unique(d.people[mask&(d.task==tgt)]):
                other=mask&(d.people!=who);train=other&(d.task==src);test=mask&(d.task==tgt)&(d.people==who)
                x=d.x[test];f=fit(d.x[train],3)
                if tag=='old':
                    z=f.sc.transform(x);e=z-f.fa.mean_-f.fa.transform(z)@f.fa.components_
                    bb.append(dict(standardized_source=1-ss(e)/ss(z),standardized_target=1-ss(e)/denominator(z),raw_target=score(f,x)))
                    continue
                h=cond_mask(f,x,sets);wi=fit(d.x[other&(d.task==tgt)],3);within=cond_mask(wi,x,sets)
                f4=fit(d.x[train],4);h4=cond_mask(f4,x,sets);r4=readout(d,f4,train,test)
                rows.append(dict(ntest=test.sum(),gain=h['gain'],gain4=h4['gain'],within_hidden=within['hidden'],
                    within_minus_cross=within['hidden']-h['hidden'],**r4))
        bridge[key]=pd.DataFrame(bb).mean().to_dict();alt[key]=summary(pd.DataFrame(rows))
    return bridge,alt

CENTRES=[(-48,9,30),(-26,-60,53),(23,-66,50)] # Published group localizer coordinates; Prado et al., 2013.
def roi_grid(n,r):
    for p in CENTRES:
        origin=nib.affines.apply_affine(np.linalg.inv(n.affine),p);b=int(np.ceil(r/min(n.header.get_zooms()[:3])))+2
        v=np.indices((2*b+1,)*3).reshape(3,-1).T+np.round(origin).astype(int)-b
        ii=v[np.linalg.norm(nib.affines.apply_affine(n.affine,v)-p,axis=1)<=r+1e-6]
        assert (ii>=0).all() and (ii<np.array(n.shape[:3])).all()
        yield tuple(ii.T)

def sphere_contrast(d,y,keep):
    mask=keep&d.labels[:,1]&~d.labels[:,2];ids=np.unique(d.people[mask]);c=[]
    for who in ids:
        vals=[]
        for name in [S,T]:
            a=mask&(d.people==who)&(d.task==name);run=d.run[a];z=np.column_stack([run==r for r in np.unique(run)]+[d.labels[a,0]]).astype(float)
            assert np.linalg.matrix_rank(z)==z.shape[1];vals.append(np.linalg.lstsq(z,y[a],rcond=None)[0][-1])
        c.append(vals)
    u,v=np.array(c).transpose(1,0,2);diff=u-v;n=len(ids);assert n==16
    ctr=diff-diff.mean(1,keepdims=True);sg=1.-2*((np.arange(1<<n)[:,None]>>np.arange(n))&1)
    p=np.mean(np.square(sg@ctr).sum(1)>=ss(ctr.sum(0))-1e-9)
    return dict(n=n,rows=mask.sum(),S=u.mean(0).tolist(),T=v.mean(0).tolist(),difference=diff.mean(0).tolist(),
        interaction_p=signs(diff).tolist(),interaction_holm=holm(signs(diff)).tolist(),region_by_task_by_load=p,
        simple_holm=holm(signs(np.c_[u[:,0],u[:,1],v[:,2]])).tolist())

def extract_regions(d):
    assert not d.reduced
    path=next((d.dd/'atlases').rglob('Schaefer2018_100Parcels_7Networks_order_FSLMNI152_2mm.nii.gz'))
    atlas=nib.load(path);assert np.array_equal(d.names.atlas_value,np.arange(1,101))
    radii=[6,8,10];values={r:np.full((len(d.x),3),np.nan) for r in radii};fractions={r:[] for r in radii}
    errors=[];masks={};imhash=hashlib.sha256()
    for (person,task,run),ix in d.m.groupby(A).groups.items():
        assert d.w.loc[ix,'beta_file'].nunique()==1 and list(d.m.loc[ix,'beta_volume_index'])==list(range(18))
        fn=Path(d.w.beta_file[ix[0]].replace('\\','/')).name
        assert Path(person).name==person and person not in ('.','..')
        loc=d.r/'trialwise_betas_lss_float32'/person/fn
        n=nib.load(loc);assert n.get_data_dtype()==np.float32 and n.dataobj.slope==1 and n.dataobj.inter==0 and n.shape[-1]==18
        key=n.shape[:3],n.affine.tobytes()
        if key not in masks:
            labels=np.asarray(resample_from_to(atlas,(n.shape[:3],n.affine),order=0).dataobj,dtype=int).ravel()
            choose=np.flatnonzero(labels);lab=labels[choose];cnt=np.bincount(lab)[1:];assert len(cnt)==100 and (cnt>0).all()
            masks[key]=choose,lab,cnt,{r:list(roi_grid(n,r)) for r in radii}
        choose,lab,cnt,coord=masks[key];data=np.asarray(n.dataobj);assert np.isfinite(data).all()
        imhash.update(n.affine.tobytes());imhash.update(data.tobytes(order='F'))
        vals=data.reshape(-1,len(ix))[choose];roi=np.array([np.bincount(lab,weights=w)[1:]/cnt for w in vals.T])
        errors.append(np.max(abs(roi.astype(np.float32).astype(float)-d.x[ix])))
        for r in radii:
            f=[]
            for k,coords in enumerate(coord[r]):
                a=data[coords];f.append(np.mean(np.any(a!=0,axis=1)))
                values[r][ix,k]=a.mean(0,dtype=float)  # fixed sphere including zeros; no outcome-dependent mask
            fractions[r].append(f)
    assert len(errors)==67 and max(errors)<1e-6
    return values,fractions,errors,imhash.hexdigest()

def additional(d):
    bridge,alt=extra_folds(d); radii=[6,8,10]
    if d.reduced:
        # No images are read in this branch. The audit fields are builder provenance.
        with np.load(d.v/'regions.npz',allow_pickle=False) as z:
            values={r:z[f'means{r}'] for r in radii}
            fractions={r:z[f'coverage{r}'] for r in radii}
            errors=z['errors'];digest=z['source_digest'].tobytes().hex()
        assert errors.shape==(67,) and np.all((errors>=0)&(errors<1e-6))
        assert all(values[r].shape==(len(d.x),3) and fractions[r].shape==(67,3) for r in radii)
        assert all(np.all((v>=0)&(v<=1)) for v in fractions.values())
    else:
        values,fractions,errors,digest=extract_regions(d)
    out={};pc=d.masks['paired']
    for r in radii:
        assert np.isfinite(values[r]).all()
        out[str(r)]=dict(min_nonzero_fraction=np.min(fractions[r],0).tolist(),
            **{tag:sphere_contrast(d,values[r],pc&keep) for tag,keep in [('72',d.main),('70',d.good)]})
    return dict(n_files=len(errors),cells=d.x.size,maximum_error=max(errors),image_aggregate=digest,
                centres=CENTRES,sphere=out,bridge=bridge,alternative=alt)
