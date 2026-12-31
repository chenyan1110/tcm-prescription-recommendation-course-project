from forward_base import *
from direct_match import ref as train_ref
import torch,contextlib
def prepare():
    est=LogisticRegression(C=1,class_weight='balanced',max_iter=400).fit(X[G[np.r_[ids,test]]],np.r_[np.zeros(len(ids)),np.ones(len(test))])
    z=est.decision_function(X[G[ids]])
    rng=np.random.default_rng(1219)
    score=z+rng.gumbel(size=n)
    for k,minimum in [('strictshift',0),('strictlate',.6)]:
        eligible=ids[ids>=round(minimum*n)]
        q=np.sort(eligible[np.argsort(-score[eligible])[:round(.15*n)]])
        # Persist the exact split: BLAS thread count can change near ties.
        path=work/(k+'_ids.npy')
        archive=out/f'router_cache_{k}.npz'
        if path.exists():q=np.load(path)
        elif archive.exists():q=np.load(archive)['ids']
        np.save(path,q)
        t=ids[~np.isin(recipe,recipe[q])]
        folds[k]=(t,q)
        for i,(lo,hi) in enumerate([(.4,.55),(.55,.7)]):
            folds[k+'s'+str(i)]=(t[:round(lo*len(t))],t[round(lo*len(t)):round(hi*len(t))])
        print(k,len(t),len(q),z[t].mean(),z[q].mean(),est.decision_function(X[G[test]]).mean(),flush=True)
if __name__=='__main__':
    torch.set_num_threads(3)
    with threadpool_limits(3):
        prepare()
        for k in ['strictshift','strictlate']:
            t,q=folds[k]
            with (work/(k+'.log')).open('a') as stream,contextlib.redirect_stdout(stream):
                train_ref(t,q,out/k.replace('strict','check'))
            getset(k)
            print('ready',k,flush=True)
