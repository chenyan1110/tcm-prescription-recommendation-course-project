"""Use stroke-count metadata on herb names to model clustered title effects."""
from forward_base import *
from forward_fix import evaluate
by_stroke={2:'人丁',3:'三干大山川土女',4:'木天牛升五巴乌车水丹',5:'白半石甘生玄艾龙芍牡瓜',6:'当朱红麦全冰地竹百肉合血防芜芦',7:'附陈远苍赤乳没杏吴杜沉阿补何芫连沙诃皂',8:'知青泽苦枳牵金使延松夜灵法郁茵枇茴',9:'茯香厚独姜前砂栀草荆柏穿珍威枸柿胡莱',10:'柴桔桑秦桃桂莪益射高党夏莲海',11:'黄麻菊猪羚鹿旋续菟蛇菖甜葛',12:'滑紫雄犀款硫琥锁寒葱',13:'槟蒲蜈蒺蓖蔓蝉硼',14:'酸磁蕤',15:'僵熟薤',16:'薄薏',17:'藿檀藁',18:'瞿蟾',19:'鳖',21:'麝'}
stroke={c:i for i,chars in by_stroke.items() for c in chars}
stroke.update(麦=7,芍=6,牡=7,乳=8,枳=9,陈=7,防=6,灵=7,茴=9,茵=9,牵=9,莱=10,葛=12,槟=14,藿=19,蕤=15,蟾=19,鳖=19,薄=16)
herbs=pd.read_csv(ROOT/'data/items.csv').herb_name
st=np.array([stroke.get(i[0],0) for i in herbs])
def order(t,q,u,jj,c,b,p,truth):
    pool=np.unique(np.r_[np.argpartition(-b,20)[:,:20].ravel(),np.argpartition(-p,18)[:,:18].ravel()])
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
    # Estimate publication order only from strong ingredient clusters in training.
    peak=excess.max(1)
    center=st[excess.argmax(1)]
    keep=(peak>.08)&(center>0)
    def bound(ix):
        return np.median(center[keep][ix])
    lo=bound(slice(0,10));hi=bound(slice(-10,None))
    reverse=q.max()<t.min()
    contiguous=np.all(np.diff(q)==1)
    outside=contiguous and (reverse or q.min()>t.max())
    distance=(lo-st if reverse else st-hi)
    nextgroup=np.where(st>0,expit(distance*2)*np.exp(-np.maximum(distance-2,0)*.22),0)
    if not outside:nextgroup*=0
    # Counterfactual model of ingredient exposures for adjacent name families.
    print('order',lo,hi,len(q),outside,flush=True)
    prev=excess.sum(0)*24/(y.sum(0)+10)
    m=y[:,pool]*2/(5+y.sum(1,keepdims=True))
    def rate(m):return (z@((x.T@m+42*m.mean(0))/(x.sum(0)[:,None]+42)))/S[u]
    raw=rate(m)
    title=(excess.max(0)>.12).astype('f')
    trend=logit((y[-2000:].sum(0)+5)/2010)-logit((y.sum(0)+5)/(len(t)+10))
    risk=np.maximum(-((trend-trend.mean())/trend.std())[pool],0)*(a>=border)*(S[u]==1)
    q0=cal+.25*a+.28*risk
    co=(y[:,pool].T@m)
    np.fill_diagonal(co,0)
    prob=co/(co.sum(1,keepdims=True)+.1)
    for mode,weights in [('future',nextgroup),('novel',nextgroup*(1-title)),('missing',1-title)]:
        wt=weights[pool]
        induced=wt*raw
        partner=np.log((induced@prob+.0001)/(raw+.0002))
        partner-=partner.mean(1,keepdims=True)
        for k in [.18,.36,.62,1.]:
            for name,score in [('cal',q0),('mix',.45*cal+.55*a),('base',a)]:
                for kind,d in [('title',wt),('secondary',wt+.26*partner.clip(-1,1)),('discount',wt-.35*title[pool]-prev[pool])]:
                    yield f'order_{mode}_{k}_{name}_{kind}',pick(score+k*d)
if __name__=='__main__':
    with threadpool_limits(2):evaluate('order',order,['0','1','last','strict0','strict1','strict2','strict_reverse','test'])
