"""Out-of-fold calibration of ranking evidence for every candidate, no old predictions."""
from crossfit_trials import *
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor
def data(k):
    d=build(k)
    p=d['top']
    rows=np.arange(len(p))[:,None]
    rank=np.full((len(p),H,len(names)),18,dtype='int8')
    for j in range(len(names)):rank[rows,p[:,j],j]=np.arange(16)
    r,h=np.where(rank.min(2)<10)
    rr=rank[r,h].astype('f')
    q=d['ids']
    f=d['features'][r,:5]
    train=Y[folds[k][0]] if k.startswith('strict') else Y[:q.min()]
    prior=(train*2/(5+train.sum(1,keepdims=True))).mean(0)
    pos=np.log(prior[h,None]+.0001)
    logrank=np.log(rr+1)
    m=logrank.mean(1,keepdims=True)
    spread=logrank.std(1,keepdims=True)
    cnt=(rr<5).mean(1,keepdims=True)
    Xr=np.column_stack([logrank,logrank-m,rr/18,1/(rr+1),m,spread,cnt,f,pos,pos*m,m*f,cnt*f,pos*f,(logrank-m)*f[:,0,None],(logrank-m)*f[:,2,None]]).astype('f')
    if k!='test':
        m0=Y[q]*2/(5+Y[q].sum(1,keepdims=True))
        sums=np.zeros((len(p),H),'f')
        np.add.at(sums,d['jj'],m0)
        count=np.bincount(d['jj'])[r]
        return Xr,sums[r,h]/count,count,r,h
    return Xr,None,None,r,h
def learn(samples,key):
    design=np.vstack([v[0] for v in samples])
    label=np.concatenate([v[1] for v in samples])
    weight=np.concatenate([v[2] for v in samples])
    query,_,_,r,h=data(key)
    for power in [.55,1.]:
        w=weight**power
        for method in ['linear','logit','tree']:
            if method=='linear':
                clf=Ridge(alpha=210)
                clf.fit(design,label,sample_weight=w)
                values=clf.predict(query)
            elif method=='logit':
                # Fractional logistic likelihood via positive / negative sample expansion.
                mask=label>0
                mat=np.vstack([design,design[mask]])
                l=np.r_[np.zeros(len(label)),np.ones(mask.sum())]
                ww=np.r_[w*(1-3*label),w[mask]*3*label[mask]]
                scale=design.std(0).clip(.1)
                clf=LogisticRegression(C=.005,solver='lbfgs',max_iter=600)
                clf.fit(mat/scale,l,sample_weight=ww)
                values=clf.predict_proba(query/scale)[:,1]/3
            else:
                clf=HistGradientBoostingRegressor(max_leaf_nodes=12,learning_rate=.07,max_iter=85,l2_regularization=5,min_samples_leaf=80,early_stopping=False,random_state=191)
                clf.fit(design,label,sample_weight=w)
                values=clf.predict(query)
            result=np.full((r.max()+1,H),-100,'f')
            result[r,h]=values
            yield f'cal_{method}_{power}',result
if __name__=='__main__':
    with threadpool_limits(2):
        folds['early']=(ids[:round(.4*n)],ids[round(.4*n):round(.55*n)])
        for key in ['last','test','0','1','2']:
            samples=[data(i) for i in ['early','0','1','2'] if folds[i][1].max()<folds[key][1].min()]
            run('calibration',lambda t,q:learn(samples,key),[key])
