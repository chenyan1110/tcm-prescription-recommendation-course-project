from forward_order import *
import forward_order as fo
fo.stroke.update(斑=12,罂=11,细=8,神=9,炙=8,橘=16,小=3,荜=9,羌=7,荷=10,芡=7,常=11,轻=9,覆=18,阳=6,雷=13,钩=9,槐=13,绿=11,马=3,通=10,侧=8,萝=11,梨=11,儿=2,虎=8,鸡=7,淡=11,苏=7,狗=8,熊=14,禹=9,炮=9,泽=8,苔=8,续=11,草=9,鹿=11,莪=10,藕=18,薤=16,酸=14,枸=9,诃=7,猪=11,菟=11,黄=11,麻=11,羚=11)
letters=np.array([fo.stroke.get(i[0],0) for i in herbs])
def safety(t,q,u,jj,c,b,p,truth):
    pool=np.unique(np.r_[np.argpartition(-b,20)[:,:20].ravel(),np.argpartition(-p,16)[:,:16].ravel()])
    b=b[:,pool];p=p[:,pool]
    h=np.partition(b,-20)[:,-20:]
    a=(b-h.mean(1,keepdims=True))/h.std(1,keepdims=True)*.38
    border=np.partition(a,-5)[:,-5,None]
    cal=np.log(np.maximum(p,.001))
    y=Y[t];x=X[G[t]];z=X[u]
    def pick(v):
        ix=np.argpartition(-v,4)[:,:5]
        return pool[np.take_along_axis(ix,np.argsort(-np.take_along_axis(v,ix,1)),1)]
    blocks=np.stack([part.mean(0) for part in np.array_split(y,len(y)//24)])
    base=y.mean(0)
    excess=(blocks-.48-.5*base).clip(0)
    peak=excess.max(1)
    center=letters[excess.argmax(1)]
    keep=(peak>.08)&(center>0)
    reverse=q.max()<t.min()
    outside=np.all(np.diff(q)==1) and (reverse or q.min()>t.max())
    bound=np.median(center[keep][:10] if reverse else center[keep][-10:])
    distance=(bound-letters if reverse else letters-bound)
    nextgroup=np.where(letters>0,expit(distance*2)*np.exp(-np.maximum(distance-2,0)*.22),0)*outside
    m=y[:,pool]*2/(5+y.sum(1,keepdims=True))
    def rate(m):return (z@((x.T@m+42*m.mean(0))/(x.sum(0)[:,None]+42)))/S[u]
    raw=rate(m)
    title=(excess.max(0)>.12).astype('f')
    trend=logit((y[-2000:].sum(0)+5)/2010)-logit((y.sum(0)+5)/(len(t)+10))
    risk=np.maximum(-((trend-trend.mean())/trend.std())[pool],0)*(a>=border)*(S[u]==1)
    def graph(f):
        r=f/np.sqrt(f.sum(1,keepdims=True))
        g=r.T@r
        np.fill_diagonal(g,0)
        return g
    train=graph(x);target=graph(X[G[q]])
    A=train/(train.sum(1,keepdims=True)+18)
    B=(target+18*A)/(target.sum(1,keepdims=True)+18)
    src=(x.T@m+45*m.mean(0))/(x.sum(0)[:,None]+45)
    rem=np.linalg.solve(np.eye(len(A))+.85*A,src-m.mean(0))
    d=np.linalg.solve(np.eye(len(A))-.55*B,(B-A)@rem)
    correction=((z@d)/(z@src+.001)).clip(-.65,.65)
    r=y[:,pool]
    sums=np.vstack([np.zeros_like(r[:1]),r.cumsum(0)])
    i=np.arange(len(r))
    def density(k):
        lo=(i-k).clip(0);hi=(i+k+1).clip(max=len(r))
        return ((sums[hi]-sums[lo]-r)/(hi-lo-1)[:,None]).astype('f')
    ob=expit((np.maximum(density(12),density(35))-base[pool]*.5-.61)*18)
    effect=np.log((rate(m*(1-ob))+.0003)/(raw+.0003))-.13*ob.max(0)
    lift=np.log((X[G[q]].mean(0)+.001)/(x.mean(0)+.001))
    drift=((z*lift).max(1,keepdims=True)/1.1).clip(0,1)
    base=.45*a+.55*cal+.12*risk+.16*nextgroup[pool]+.45*effect+1.15*correction
    stable=.75*a+.25*cal+.16*nextgroup[pool]
    support=np.bincount(G[t],minlength=len(X))[u,None]
    for name,confidence in [('count',c[:,None]/len(q)*100),('support',support/len(t)*100),('single',(S[u]==1).astype('f')),('familiar',1-drift),('joint',(1-drift)*(S[u]==1))]:
        for tau in [.25,.75,1.5]:
            conf=confidence/(confidence+tau)
            for m,refscore in [('v3',a),('mild',stable)]:
                for mode,score in [('shrink',base+conf*(refscore-base)),('force',np.where(conf>.5,refscore,base)),('prior',base+.32*conf*(a>=border)),('popular',base+.32*conf*(a>=border)*np.minimum(1,y.mean(0)[pool]/.15))]:
                    if mode in ['prior','popular'] and m=='mild':continue
                    yield f'safe_{name}_{tau}_{m}_{mode}',pick(score)
    # Budget changes by the gap in scores within each symptom group.
    orig=pick(a)
    indices=np.searchsorted(pool,orig)
    for k in [.06,.12,.2,.32]:
        for lim in [1,2,3]:
            score=base+k*(a>=border)
            forced=indices[:,:5-lim]
            score[np.arange(len(a))[:,None],forced]+=10
            yield f'budget_{k}_{lim}',pick(score)
if __name__=='__main__':
    from forward_shift import prepare
    with threadpool_limits(3):
        prepare()
        evaluate('safety',safety,['0','1','2','last','strict0','strict1','strict2','strict_reverse','strictshift','test'])
