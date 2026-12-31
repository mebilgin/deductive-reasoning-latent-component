"""Secondary diagnosis of a stronger visible-network baseline."""
import numpy as np, sys
from pathlib import Path
import analysis as a, followup as f

def shuffle_bank(d,n=100):
    rng=np.random.default_rng(8301);bank=[]
    for o,h in a.split50():
        labels=d.net[o];hemi=d.hemi[o];groups=np.unique(labels)
        copies=np.tile(labels,(n+1,1))
        for i in range(1,n+1):
            for side in np.unique(hemi):
                sel=hemi==side;copies[i,sel]=rng.permutation(labels[sel])
        mat=(copies[:,:,None]==groups[None,None,:]).astype(float);mat/=mat.sum(axis=1,keepdims=True)
        bank.append(mat)
    return bank

def net_and_more(fit,x,o,h,mat):
    # Conditional posterior FA3 scores computed solely from visible test parcels.
    z=(x[:,o]-fit.sc.mean_[o])/fit.sc.scale_[o]
    projection=np.linalg.solve(fit.cov[np.ix_(o,o)],fit.fa.components_[:,o].T)
    out=[]
    for M in [mat,np.c_[mat,projection]]:
        W=np.linalg.lstsq(fit.z[:,o]@M,fit.z[:,h],rcond=None)[0]
        out.append((z@M@W)*fit.sc.scale_[h]+fit.sc.mean_[h])
    return np.asarray(out)

def perm_predictions(fit,x,o,h,M):
    # Batched normal equations on a small full-rank design; checked against SVD.
    z=(x[:,o]-fit.sc.mean_[o])/fit.sc.scale_[o]; g=fit.z[:,o];P=M.transpose(0,2,1)
    W=np.linalg.solve(P@(g.T@g)@M,P@(g.T@fit.z[:,h]))
    return ((z@M)@W)*fit.sc.scale_[h]+fit.sc.mean_[h]

def panel(d,mask,bank):
    result={};splits=a.split50();ks=[x.shape[-1] for x in bank];n=bank[0].shape[0]-1
    for key,src,tgt in f.DIRECTIONS:
        rows=[];persons=np.unique(d.people[mask & (d.task==tgt)])
        for p in persons:
            tr=mask&(d.task==src)&(d.people!=p);te=mask&(d.task==tgt)&(d.people==p)
            assert not set(d.item[te])&set(d.item[tr]);x=d.x[te];fits={k:a.fit(d.x[tr],k) for k in sorted(set(ks+[3]))}
            ssq=np.zeros(4+n);den=0.
            for (o,h),M in zip(splits,bank):
                k=M.shape[-1];truth=x[:,h];den+=a.denominator(truth)
                net,more=net_and_more(fits[3],x,o,h,M[0]);matched=a.predict_hidden(fits[k],x,o,h)[0];fa3=a.predict_hidden(fits[3],x,o,h)[0]
                ssq[:4]+=[a.ss(truth-u) for u in (net,more,matched,fa3)]
                if n:
                    preds=perm_predictions(fits[3],x,o,h,M)
                    np.testing.assert_allclose(net,preds[0],atol=1e-7,rtol=1e-7)
                    ssq[4:]+=np.square(preds[1:]-truth).sum((1,2))
            rows.append(1-ssq/den)
        allrows=np.array(rows);scores=allrows.mean(0);base,more,match,fa3=scores[:4]
        z=dict(n=len(rows),network=base,net_plus_three=more,matched_FA=match,FA3=fa3,net_minus_matched=base-match,added_to_net=more-base,
                n_better_matched=int(sum(allrows[:,0]>allrows[:,2])),n_added_positive=int(sum(allrows[:,1]>allrows[:,0])),n_net_over_fa3=int(sum(allrows[:,0]>allrows[:,3])))
        if n:
            r=scores[4:];z.update(shuffle_n=n,shuffle_mean=r.mean(),shuffle_range=[r.min(),r.max()],shuffle_quantile=np.quantile(r,[.05,.50,.95]).tolist(),
                                  shuffle_at_or_above=int((r>=base).sum()))
        result[key]=z
    return result

def study(v):
    d=f.locked(v);bank=shuffle_bank(d);short=[m[:1] for m in bank];design=d.masks['design']
    z=f.jack(d,design,lambda d,m:panel(d,m,short),lambda ky:ky in {'net_minus_matched','added_to_net'})
    new=panel(d,design,bank)
    for tag in new:
        for ky,val in z['point'][tag].items():np.testing.assert_allclose(val,new[tag][ky],atol=1e-10)
    z['point']=new
    k=np.array([m.shape[-1] for m in bank]);return dict(design=z,main=panel(d,d.main,bank),masks_by_visible_networks={str(g):int(sum(k==g)) for g in np.unique(k)})

if __name__=='__main__':
    report=study(sys.argv[1])
    with Path(sys.argv[2]).open('x',encoding='utf-8') as stream:stream.write(a.dumps(report)+'\n')
    print('Completed paired network checks on V2.')
