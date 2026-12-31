"""Independent learning experiments; only train labels and contest features enter generation."""
import json,sys
from pathlib import Path
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from scipy.special import expit,logit,softmax
from scipy.linalg import cho_solve,cho_factor,eigh
from scipy.sparse import csr_matrix
ROOT=Path(__file__).resolve().parent
out=ROOT/'result_lab'
out.mkdir(exist_ok=True)
f=pd.read_csv(ROOT/'data/user_features.csv')
tst=pd.read_csv(ROOT/'data/test.csv')
n=len(f)-len(tst)
H=len(pd.read_csv(ROOT/'data/items.csv'))
Y=np.zeros((n,H),'f')
pairs=pd.read_csv(ROOT/'data/train_interactions.csv')
Y[pairs.user_id,pairs.item_id]=1
X=np.zeros((len(f),390),'f')
for j,t in enumerate(f.symptom_ids):X[j,json.loads(t)]=1
X,G=np.unique(X,axis=0,return_inverse=True)
S=X.sum(1,keepdims=True)
D=X@np.load(ROOT/'features/symptom_bge.npz')['vectors'].astype('f')
D/=np.linalg.norm(D,axis=1,keepdims=True)
ids=np.arange(n)
test=np.arange(n,len(f))
folds={'last':(ids[:21610],ids[21610:]),'test':(ids,test)}
for k,(lo,hi) in enumerate([(.55,.7),(.7,.85),(.85,1)]):
    folds[str(k)]=(ids[:round(lo*n)],ids[round(lo*n):round(hi*n)])
for i in range(1,4):
    record=json.loads((ROOT/f'cold_symptom_validation_fold{i}.json').read_text())[str(i)]
    mask=X[G[ids]][:,record['excluded_symptom_ids']].any(1)
    folds['cold'+str(i)]=(ids[~mask],ids[mask])
def inv(A):
    return cho_solve(cho_factor(A),np.eye(len(A),dtype='f'))
def get(t,q):
    a,ii,c=np.unique(G[t],return_inverse=True,return_counts=True)
    b,jj=np.unique(G[q],return_inverse=True)
    y=Y[t]; w=2/(5+y.sum(1,keepdims=True))
    m=y*w
    sums=np.zeros((len(a),H),'f')
    np.add.at(sums,ii,m)
    return a,ii,c.astype('f'),b,jj,y,w,m,sums
def algorithms(t,q):
    a,ii,c,b,jj,y,w,m,sums=get(t,q)
    x,z=X[a],X[b]
    prior=m.mean(0)
    freq=x.T@c
    count=x.T@sums
    # Discriminant analysis: learn shared precision of symptom distributions
    # and compare each herb's weighted symptom centroid to the background.
    hot=x/S[a]**.5; query=z/S[b]**.5
    mu=c@hot/len(t)
    delta=hot-mu
    gram=delta.T@(delta*c[:,None])
    means=delta.T@sums/(m.sum(0)+.3)
    for l in [15,90,320]:
        B=inv(gram+np.eye(len(gram),dtype='f')*l)@means*len(t)
        disc=(query-mu)@B-.5*(means*B).sum(0)
        for v in [.32,.65]:
            yield f'fisher_{l}_{v}',np.log(prior+.0001)+disc*v
    # Sparse inverse covariance (EASE): conditional scores on joint symptom-herb graph.
    keep=np.where(prior>.0004)[0]
    A=np.column_stack([X[G[t]]/S[G[t]]**.4,y[:,keep]])
    weights=w/w.mean()
    mean=(weights.T@A)/len(t)
    A-=mean
    cov=A.T@(A*weights)
    for lam in [25,125,600]:
        P=inv(cov+np.eye(len(cov),dtype='f')*lam)
        result=np.zeros_like(count[:1]).repeat(len(b),0)
        result[:,keep]=mean[:,390:]-(z/S[b]**.4-mean[:,:390])@P[:390,390:]/np.diag(P)[390:]
        yield f'ease_{lam}',result
    # Empirical Bayes log-odds: estimate excess dispersion for every symptom
    # from chi-squared residuals; distinct product and noisy-OR combination.
    p=(m.sum(0)+.1)/(w.sum()+1)
    trials=(x.T@(np.bincount(ii,weights=w.ravel()).astype('f')))[:,None]
    obs=count-trials*p
    excess=((obs**2-count*.18*(1-p)).sum(1,keepdims=True)/(trials**2+.01)).clip(.001,1.)
    for shrink in [1.,5.,18.]:
        pseudo=np.clip(shrink*.2/excess,1,100)
        prob=(count+p*pseudo)/(trials+pseudo)
        ll=logit(prob)-logit(p)
        yield f'odds_{shrink}',logit(p)+z@ll/S[b]**.65
        yield f'noisy_{shrink}',-z@np.log1p(-prob)
        yield f'power_{shrink}',z@np.sqrt(prob)
    # Predictive feature selection via class-specific relevance trees:
    # root symptom picked by mutual information; conditional second-symptom likelihood.
    freq_weight=(freq/(freq+75))[:,None]
    assoc=(count+10*p)/(trials+10)
    info=np.sum(assoc*np.log(assoc/p)-assoc+p,axis=1)*freq_weight[:,0]
    root=np.argmax(z*info,axis=1)
    rows=np.empty((len(b),H),'f')
    for r in np.unique(root):
        v=np.flatnonzero(z[:,r]*(root==r))
        if not len(v):continue
        hit=np.flatnonzero(x[:,r])
        corr=x[hit].T@sums[hit]
        back=assoc[r]*(assoc/p)**.45
        est=(corr+4*back)/(corr.sum(1,keepdims=True)+4*back.sum(1,keepdims=True))
        rows[v]=(z[v]@est+assoc[r]/assoc[r].sum())/(S[b[v]]+1)
    yield 'conditional_tree',rows
    # Label powerset decomposition using balanced recursive spectral splits.
    # Conditional branch probability estimated by shrinkage at each node.
    chosen=np.where(prior>.00012)[0]
    ysmall=y[:,chosen]
    graph=ysmall.T@(ysmall*w)
    np.fill_diagonal(graph,0)
    for seed in [173,729]:
        rng=np.random.default_rng(seed)
        output=np.zeros((len(z),H),'f')
        def split(index,mass):
            if len(index)==1:
                output[:,chosen[index[0]]]=mass
                return
            net=graph[np.ix_(index,index)]
            deg=np.sqrt(net.sum(0)+.1)
            net=net/deg[:,None]/deg
            eig=eigh(net,subset_by_index=[len(index)-2,len(index)-2])[1][:,0]
            order=np.argsort(eig+rng.normal(0,.18/np.sqrt(len(index)),len(index)))
            left,right=np.array_split(index[order],2)
            lc=count[:,chosen[left]].sum(1)
            rc=count[:,chosen[right]].sum(1)
            frac=prior[chosen[left]].sum()/prior[chosen[index]].sum()
            prob=(lc+6*frac)/(lc+rc+6)
            logr=np.log(prob.clip(1e-6)/np.maximum(1-prob,1e-6))
            ratio=expit(logit(frac)+z@(logr-logit(frac))/S[b,0]**.65)
            split(left,mass*ratio)
            split(right,mass*(1-ratio))
        split(np.arange(len(chosen)),np.ones(len(z),'f'))
        yield f'hierarchy_{seed}',output
    # Tree augmented ingredient probabilities estimated by conditional dependency.
    # Orthogonal series expansion of the joint density (reduced-rank correspondence).
    observed=hot.T@sums
    baseline=observed.sum(0)/observed.sum()
    r=observed.sum(1,keepdims=True)
    M=(observed-r*baseline)/np.sqrt((r+4)*(baseline+.0003))
    U,sv,_=np.linalg.svd(M,full_matrices=False)
    for rank in [12,40,100]:
        proj=U[:,:rank]
        profile=baseline+(proj@(proj.T@M))*np.sqrt((baseline+.0003)/(r+4))
        yield f'correspondence_{rank}',z@profile
def run(tag,methods,which):
    for fold in which:
        t,q=folds[fold]
        u,back=np.unique(G[q],return_inverse=True)
        result={}
        if fold!='test':
            m=Y[q]*2/(5+Y[q].sum(1,keepdims=True))
            rare=(X[G[q]]@((X[G[test]].sum(0)*len(t)/len(test)+5)/(X[G[t]].sum(0)+5)>2))>0
        for name,p in methods(t,q):
            assert p.shape==(len(u),H) and np.isfinite(p).all(),name
            top=np.argsort(-p,kind='stable')[:,:5][back]
            if fold=='test':
                result[name]=top.astype('int16')
            else:
                s=np.take_along_axis(m,top,axis=1).sum(1)
                result[name]=[float(s.mean()),float(s[rare].mean()) if rare.any() else None]
        if fold=='test':
            np.savez_compressed(out/f'{tag}_test.npz',ids=q,**result)
            print(tag,fold,len(result),flush=True)
        else:
            print(tag,fold,len(result),sorted(result.items(),key=lambda t:-t[1][0])[:3],flush=True)
            (out/f'{tag}_{fold}.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':
    with threadpool_limits(2):run('stat',algorithms,sys.argv[1:] or folds)
