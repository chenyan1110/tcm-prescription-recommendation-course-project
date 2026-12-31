"""Learn cross-fit policy weights using earlier unseen validation records as supervision."""
from independent_lab import *
from domain_trials import domain
from function_trials import generate
from moment_trials import trials
from listwise_trials import models
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
names=['odds_5.0','hierarchy_173','anchor_0_15','entropy_0.004_1','within_0.5_0.3','ntk_1_8','canonical_relu_48','gp_3_8','latent_binary_0.15_1_1.0','latent_lift_0.15_1_1.0','intercept_f1_0.03_1','list_plackett_20','list_brier_20']
def build(key):
    path=out/f'router_cache_{key}.npz'
    if path.exists():return dict(np.load(path))
    t,q=folds[key]
    a,ii,c,b,jj,y,w,m,sums=get(t,q)
    results={}
    for method in [algorithms,domain,generate,trials,models]:
        for name,p in method(t,q):
            if name in names:results[name]=np.argsort(-p,axis=1)[:,:16].astype('int16')
    tops=np.stack([results[n] for n in names],axis=1)
    freq=X[G[t]].sum(0)
    seen=np.bincount(G[t],minlength=len(X))[b]
    common=X[b]@freq
    shift=np.log((X[G[q]].mean(0)+.001)/(X[G[t]].mean(0)+.001))
    breadth=(X[b]*shift).max(1)
    dist=(X[b]@np.log(freq+1))/S[b,0]
    # Agreement, not the target, is observable for new records.
    ranks=np.zeros((len(b),H),'f')
    for i in range(len(names)):ranks[np.arange(len(b))[:,None],tops[:,i,:5]]+=1
    votes=np.sort(ranks)[:,-10:]
    features=np.column_stack([np.log1p(seen),np.log1p(common),S[b,0],dist,breadth,votes/len(names),X[b]])
    data=dict(top=tops,features=features,ids=q,jj=jj)
    if key!='test':
        pay=np.array([np.take_along_axis(m2,p[jj,:5],1).sum(1) for m2 in [2*Y[q]/(5+Y[q].sum(1,keepdims=True))] for p in tops.transpose(1,0,2)]).T
        data['rewards']=pay-pay.mean(1,keepdims=True)
    np.savez_compressed(path,**data)
    print('cache',key,flush=True)
    return data
def mix(train,hold):
    Z=np.vstack([r['features'][r['jj']] for r in train])
    labels=np.vstack([r['rewards'] for r in train])
    apply=hold['features']
    p=hold['top']
    for name,est in [('ridge',Ridge(alpha=600)),('trees',ExtraTreesRegressor(n_estimators=48,min_samples_leaf=240,max_features=.45,random_state=19,n_jobs=2)),('global',None)]:
        pred=est.fit(Z,labels).predict(apply) if est is not None else np.tile(labels.mean(0),(len(apply),1))
        for temp in [.001,.004,.015]:
            w=softmax(pred/temp,axis=1)
            for power in [0.,.6,1.5]:
                rank=(1/(np.arange(16)+3))**power if power else (np.arange(16)<5)
                weight=w[:,:,None]*rank
                scores=np.zeros((len(p),H),'f')
                np.add.at(scores,(np.arange(len(p))[:,None,None],p),weight)
                yield f'router_{name}_{temp}_{power}',scores
if __name__=='__main__':
    with threadpool_limits(2):
        folds['early']=(ids[:round(.4*n)],ids[round(.4*n):round(.55*n)])
        train=[build('early')]
        for k in ['0','1','2','last','test']:
            hold=build(k)
            # Only use rewards whose IDs precede all holdout IDs.
            valid=[r for r in train if r['ids'].max()<hold['ids'].min()]
            run('router',lambda t,q:mix(valid,hold),[k])
            if k in ['0','1','2']:train.append(hold)
