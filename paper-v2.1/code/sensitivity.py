"""Targeted sensitivity checks for the prior review: not model selection for the primary analysis."""
import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import analysis as a

def crossed(d):
    # Include the item source of variability; no selection by estimates, p or warning count.
    # If invalid, retain the fit status; the separate participant+item FE analysis is the fallback.
    table=a.csv(d.dd/'latent_models_float32/factor_scores_main_exclude_roi_outliers.csv')
    z=a.keyed(table[(table.n_factors==3)&(table.model_type=='factor_analysis')]);assert z[a.K].equals(d.m.loc[d.main,a.K].reset_index(drop=True))
    z['item']=d.m.stim_file[d.main].to_numpy();z['Y']=np.log(z.response_time);z['T']=(z.task==a.T).astype(float)
    z['L']=(z.load==3).astype(float);z['V']=z.validity.astype(float);z['N']=(z.polarity=='negate').astype(float)
    for i,k in enumerate(a.FC):z['F'+str(i+1)]=(z[k]-z[k].mean())/z[k].std(ddof=0)
    res={}
    for m,mask in [('72',d.main),('70',d.good)]:
        df=z[mask[d.main]&z.Y.notna()].reset_index(drop=True).copy()
        vc={'subject':'0 + C(subject)','item':'0 + C(item)','task_slope':'0 + C(subject):T','F2_slope':'0 + C(subject):F2'}
        obj={'n':len(df),'n_items':df.item.nunique()}
        with warnings.catch_warnings(record=True) as ww:
            warnings.simplefilter('always')
            try:
                mod=smf.mixedlm('Y ~ T*(L + F1 + F2 + F3) + V + N',df,groups=np.ones(len(df)),re_formula='0',vc_formula=vc,use_sparse=True)
                fit=mod.fit(reml=False,method='lbfgs',disp=False,maxiter=300)
                finite=np.isfinite(fit.llf) and np.isfinite(fit.fe_params).all() and np.isfinite(fit.bse_fe).all()
                obj.update(converged=bool(fit.converged),finite=bool(finite))
                if finite:
                    obj['vcomp']=dict(zip(mod.exog_vc.names,fit.vcomp.tolist()))
                    obj['coefficients']={k:[float(y),float(fit.bse_fe[k])] for k,y in fit.fe_params.items()}
                    obj['slope_T']=float(fit.fe_params['F2']+fit.fe_params['T:F2'])
            except (ValueError,np.linalg.LinAlgError) as exc:obj['error']=type(exc).__name__
        obj['boundary']=any('boundary' in str(w.message).lower() for w in ww)
        obj['warnings']=sorted(set(type(w.message).__name__ for w in ww));obj['caution']=bool(obj['warnings'] or not obj.get('converged') or not obj.get('finite'))
        res[m]=obj
    return res

def calculate(d):
    out={}
    for k,src,tgt in [('S_T',a.S,a.T),('T_S',a.T,a.S)]:
        xx=[]
        for p in np.unique(d.people[d.main&(d.task==tgt)]):
            srcmask=(d.people!=p)&(d.task==src);te=(d.people==p)&(d.task==tgt);train=d.main&srcmask;test=d.main&te
            fit=a.fit(d.x[train],3);u=d.x[test];z=fit.sc.transform(u);pc=np.linalg.eigh(fit.z.T@fit.z)[1][:,-1:]
            vals=dict(main_r2=a.score(fit,u),pca1=a.rscore(u,fit.sc.inverse_transform((z@pc)@pc.T)))
            # Use a motion/design-only test cohort. No target intensity enters the training threshold.
            x=d.x[d.masks['design']&srcmask];y=d.x[d.masks['design']&te]
            n=np.linalg.norm(a.StandardScaler().fit_transform(x),axis=1);bad=n>n.mean()+3*n.std();f=a.fit(x[~bad],3)
            vals.update(train_qc_delete=int(bad.sum()),train_qc_gain=a.cond_mask(f,y,a.split50())['gain'],train_qc_full=a.score(f,y))
            # Response present vs omitted, not correct vs wrong. Same training participants and transforms.
            za=fit.fa.transform(fit.z);zb=fit.fa.transform(z);mu=za.mean(0);sd=za.std(0)
            la=d.labels[train];lb=d.labels[test];ans=np.isfinite(d.rt[train]);truth=np.isfinite(d.rt[test])
            vals['single_class']=int(len(np.unique(ans))==1)
            for name,lt,le in [('base',la,lb),('plus',np.c_[la,(za-mu)/sd],np.c_[lb,(zb-mu)/sd])]:
                if vals['single_class']:pr=np.repeat(ans.mean(),len(truth))  # same empirical constant for both readers
                else:pr=a.LogisticRegression(C=1.,max_iter=1000,tol=1e-8).fit(lt,ans).predict_proba(le)[:,1]
                vals['response_brier_'+name]=np.mean((truth-pr)**2)
            xx.append(vals)
        t=pd.DataFrame(xx);out[k]=t.mean().to_dict();out[k]['n']=len(t);out[k]['single_class']=t.single_class.sum();out[k]['omission_people']=len(np.unique(d.people[d.main&(d.task==tgt)&~np.isfinite(d.rt)]));out[k]['deletion_range']=[t.train_qc_delete.min(),t.train_qc_delete.max()]
    return dict(diagnostics=out,crossed=crossed(d))
