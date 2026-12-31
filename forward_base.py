from rank_calibration import *
from scipy.special import logit
from functools import lru_cache
work=ROOT/'result_forward'
work.mkdir(exist_ok=True)
folds['early']=(ids[:round(.4*n)],ids[round(.4*n):round(.55*n)])
recipe=np.unique(np.packbits(Y.astype('uint8'),axis=1),axis=0,return_inverse=True)[1]
for i in range(3):
    q=ids[(ids>=round(.7*n))&((ids//160)%3==i)]
    t=ids[~np.isin(recipe,recipe[q])]
    folds['strict'+str(i)]=(t,q)
    for j,(lo,hi) in enumerate([(.4,.55),(.55,.7)]):
        folds[f'strict{i}s{j}']=(t[t<round(lo*n)],t[(t>=round(lo*n))&(t<round(hi*n))])
t,q=ids[5402:],ids[:5402]
folds['strict_reverse']=(t,q)
for i,(lo,hi) in enumerate([(.4,.55),(.55,.7),(.7,.85),(.85,1.)]):
    folds['strict_reverse'+str(i)]=(t[:round(lo*len(t))],t[round(lo*len(t)):round(hi*len(t))])
keys=['0','1','2','last','strict0','strict1','strict2','strict_reverse','test']
def norm(z):return (z-z.mean(1,keepdims=True))/z.std(1,keepdims=True)
def ref(key):
    t,q=folds[key]
    if key=='test':
        a=np.load(ROOT/'result_optimized_v3/test_scores_v3.npz')
        assert np.array_equal(a['user_ids'],q)
        return a['joint']
    if key in ['0','1','2'] and not (work/key/'hybrid.npy').exists():
        a=np.load(ROOT/'top5_rank_diagnostics'/('fold_%.2f.npz'%[.55,.70,.85][int(key)]))
        assert np.array_equal(a['ids'],q)
        return a['baseline']
    folder=work/key if key in ['0','1','2'] else out/({'last':'fixed','strict_reverse':'reverse'}.get(key,key.replace('strict','check')))
    d,m,b,h=[norm(np.load(folder/(v+'.npy'))) for v in ['domain_asl','metric_asl','bce','hybrid']]
    def prior(j):return logit((Y[j].sum(0).astype(float)+5)/(len(j)+10))
    trend=prior(t[-2000:])-prior(t)
    return .725*(.8*d+.1*m+.1*b)+.275*h-.06*(trend-trend.mean())/trend.std()
def samples(key):
    if key=='strict_reverse':return [key+str(j) for j in range(4)]
    if key.startswith('strict'):return [key+'s0',key+'s1']
    return [k for k in ['early','0','1','2'] if folds[k][1].max()<folds[key][1].min()]
def top(v):return np.argsort(-v,kind='stable')[:,:5]
def getset(key):
    t,q=folds[key]
    cache=build(key)
    assert np.array_equal(q,cache['ids'])
    u,ix,jj,c=np.unique(G[q],return_index=True,return_inverse=True,return_counts=True)
    assert np.array_equal(jj,cache['jj'])
    base=ref(key)[ix]
    file=work/(key+'_prob.npy')
    if not file.exists():
        p=next(p for name,p in learn([data(k) for k in samples(key)],key) if name=='cal_logit_0.55')
        np.save(file,p)
    cal=np.load(file)
    truth=None
    if key!='test':
        truth=np.zeros_like(cal)
        np.add.at(truth,jj,Y[q]*2/(5+Y[q].sum(1,keepdims=True)))
    return t,q,u,jj,c,base,cal,truth
if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf8')
    h=pd.read_csv(ROOT/'data/items.csv').herb_name
    s=pd.read_csv(ROOT/'data/symptoms.csv').symptom_name
    with threadpool_limits(2):
        for key in ['last','strict0','strict1','strict2','strict_reverse','test','0','1','2']:
            t,q,u,jj,c,base,cal,truth=getset(key)
            old,new=top(base),top(cal)
            if truth is None:
                assert np.array_equal(new[jj],np.load(out/'calibration_test.npz')['cal_logit_0.55'])
                continue
            def score(p):return np.take_along_axis(truth,p,1).sum(1)
            diff=(score(new)-score(old))/len(q)
            print(key,score(old).sum()/len(q),diff.sum(),flush=True)
            if key=='last':
                for i in np.argsort(diff)[:12]:
                    print(' '.join(s[np.flatnonzero(X[u[i]])]),c[i],round(diff[i],6),' '.join(h[list(set(old[i])-set(new[i]))]),'->',' '.join(h[list(set(new[i])-set(old[i]))]))
                d=np.zeros(H)
                for i in range(len(u)):
                    d[old[i]]-=truth[i,old[i]]
                    d[new[i]]+=truth[i,new[i]]
                print([(h[j],round(d[j]/len(q),5)) for j in np.argsort(d)[:14]])
