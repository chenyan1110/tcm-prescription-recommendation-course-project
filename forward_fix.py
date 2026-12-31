"""Compare independent temporal bias estimators without using target labels."""
from forward_base import *
def readjust(t,q,u,jj,c,b,p,truth):
    idx=np.arange(len(b))[:,None]
    pool=np.unique(np.concatenate([top(b).ravel(),top(p).ravel(),np.argpartition(-p,10,axis=1)[:,:10].ravel()]))
    b=b[:,pool];p=p[:,pool]
    y=Y[t][:,pool]
    cal=np.log(np.maximum(.001,p))
    g=np.partition(b,-20)[:,-20:]
    anchor=(b-g.mean(1,keepdims=True))/g.std(1,keepdims=True)*.38
    one=(S[u]==1)
    def topk(a):return pool[np.argpartition(-a,4)[:,:5]]
    yield 'v3',topk(anchor)
    yield 'cal',topk(cal)
    # Recency shocks standardized by population-wide logit variation.
    def logfreq(v):return logit((v.sum(0).astype(float)+5)/(len(v)+10))
    prior=logfreq(Y[t])
    def shock(length):
        d=logfreq(Y[t[-length:]])-prior
        return ((d-d.mean())/d.std())[pool]
    simple=shock(2000)
    multiscale=.2*shock(750)+.4*simple+.4*shock(4000)
    # Time-series leave-last-block-out estimate of negative autocorrelation.
    observed=(y.sum(0)+5)/(len(t)+10)
    def historical():
        for length in [1000,2000,4000]:
            pieces=np.array_split(y,len(y)//length)
            rates=np.stack([logfreq(v) for v in pieces])
            centered=rates-rates.mean(0)
            ac=(centered[1:]*centered[:-1]).sum(0)/(np.sum(centered[:-1]**2,axis=0)+.5)
            yield ac*centered[-1]
    empirical=np.mean(list(historical()),0)
    # V3 may put too much weight on mean reversion in datasets with little measured drift.
    gap=np.abs(np.log((X[G[q]].mean(0)+.001)/(X[G[t]].mean(0)+.001)))
    dist=(X[u]@gap[:,None])/S[u]
    count=np.bincount(G[t],minlength=len(X))[u,None]
    for method,d in [('recent',simple),('smooth',multiscale),('ar',-empirical)]:
        for k in [.08,.16,.24,.36]:
            for mode,gate in [('full',1),('single',one),('support',count/(count+25)),('stable',np.exp(-dist))]:
                corrected=cal-k*d*gate
                yield f'{method}_{k}_{mode}',topk(corrected)
    for alpha in [0,.2,.4,.6,.8]:
        mix=alpha*anchor+(1-alpha)*cal
        for k in [0,.07,.14,.21,.28]:
            yield f'mix_{alpha}_{k}',topk(mix-k*multiscale)
            yield f'gated_{alpha}_{k}',topk(mix-k*simple*one)
    # Apply asymmetric disagreement correction only where a current rank and
    # recent shift both support keeping the same candidate.
    border=np.sort(anchor)[:,-5,None]
    for a in [.1,.25,.5]:
        for k in [.1,.2,.35]:
            score=cal+a*anchor
            yield f'hysteresis_{a}_{k}',topk(score-k*np.minimum(simple,0)*(anchor>=border))
            yield f'confirm_{a}_{k}',topk(score-k*simple*((anchor-border)*simple<0))
def evaluate(family,method,selected):
    row={}
    for key in selected:
        args=getset(key);t,q,u,jj,c,b,p,truth=args
        records={}
        cached={}
        if key!='test':
            ref0=np.take_along_axis(truth,top(b),1).sum(1)
            rising=(X[u]@((X[G[test]].mean(0)+.0005)/(X[G[t]].mean(0)+.0005)>2))>0
        for name,pred in method(*args):
            assert pred.shape==(len(u),5)
            if key=='test':
                cached[name]=pred[jj].astype('int16')
                continue
            diff=np.take_along_axis(truth,pred,1).sum(1)-ref0
            records[name]=[float(diff.sum()/len(q)),float(diff[S[u,0]==1].sum()/len(q)),float(diff[rising].sum()/max(1,c[rising].sum()))]
        if key=='test':
            np.savez_compressed(work/(family+'_test.npz'),ids=q,**cached)
        else:
            row[key]=records
            print(key,sorted(records.items(),key=lambda t:-t[1][0])[:2],flush=True)
    (work/(family+'.json')).write_text(json.dumps(row,indent=1))
    df=pd.DataFrame({k:{m:v[0] for m,v in records.items()} for k,records in row.items()})
    df.to_csv(work/(family+'.csv'))
    if 'last' in df:
        print(df.loc[df['last']>0].sort_values('strict_reverse',ascending=False).head(6).to_string())
if __name__=='__main__':
    with threadpool_limits(2):evaluate('fix',readjust,keys)
