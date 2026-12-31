"""Independent domain methods. No old predictions used."""
from independent_lab import *
from scipy.sparse.linalg import svds
from sklearn.linear_model import LogisticRegression
def domain(t,q):
    a,ii,c,b,jj,y,w,m,sums=get(t,q)
    x=X[G[t]];z=X[b]
    split=np.array_split(np.arange(len(t)),32)
    E=np.column_stack([X/S**.5,D*.9,np.ones((len(S),1),'f')])
    # Anchor regression against block variation, including extrapolation.
    k=np.column_stack([X/S**.48,np.ones((len(S),1),'f')])
    mu=k[G[t]].mean(0)
    u=k[G[t]]-mu
    prior=m.mean(0)
    dx=np.stack([u[i].mean(0) for i in split])
    dy=np.stack([m[i].mean(0)-prior for i in split])
    xx=u.T@u
    xy=u.T@m
    n=len(t)/len(split)
    for gamma in [0,8,60]:
        for penalty in [15,85]:
            coef=inv(xx+(gamma-1)*n*(dx.T@dx)+penalty*np.eye(len(xx),dtype='f'))@(xy+(gamma-1)*n*(dx.T@dy))
            p=prior+(k[b]-mu)@coef
            yield f'anchor_{gamma}_{penalty}',p
            delta=k[G[q]].mean(0)-mu
            r=delta@dx.T@inv(dx@dx.T+.001*np.eye(len(dx),dtype='f'))
            yield f'projection_{gamma}_{penalty}',p+r@(dy-dx@coef)
    # Explicitly predict prescription prevalence from symptom profile at different resolutions.
    for nb in [12,48,120]:
        blocks=np.array_split(np.arange(len(t)),nb)
        xx=np.stack([x[i].mean(0) for i in blocks])
        yy=np.stack([m[i].mean(0) for i in blocks])
        scale=np.sqrt(x.mean(0)+.002)
        V=(xx-x.mean(0))/scale
        target=(X[G[q]].mean(0)-x.mean(0))/scale
        beta=target@V.T@inv(V@V.T+.15*np.eye(nb,dtype='f'))
        correction=beta@(yy-prior)
        # Separate broad symptom shifts from those explained by individual predictions
        R=(x.T@m+30*prior)/(x.sum(0)[:,None]+30)
        base=z@R/S[b]
        predicted=np.stack([(x[i]/x[i].sum(1,keepdims=True)).mean(0) for i in blocks])@R
        residual=beta@(yy-predicted)
        yield f'ecological_{nb}',base+correction
        yield f'ecoresid_{nb}',base+residual
    # Distributionally robust kernel means via median across partitions.
    freq=x.sum(0)
    counts=np.stack([x[i].sum(0) for i in split])
    block_obs=np.stack([x[i].T@m[i] for i in split])
    local=(x.T@m+30*prior)/(freq[:,None]+30)
    loc_prior=np.stack([m[i].mean(0) for i in split])
    for pseudo in [3,20]:
        p=(block_obs+pseudo*local)/(counts[:,:,None]+pseudo)
        p.sort(axis=0)
        for trim in [3,12]:
            pred=p[trim:-trim].mean(0)
            yield f'trim_{pseudo}_{trim}',z@pred
            yield f'trimlog_{pseudo}_{trim}',np.log(prior+.0001)+z@np.log((pred+.0001)/(prior+.0001))/S[b]**.7
    del p,block_obs
    # Test-vs-source classifier temperature selection via held out block likelihood.
    group=G[t];cov=E[a].T@(c[:,None]*E[a])
    rhs=E[a].T@sums
    # Quadratic entropic tilting of the training distribution.
    features=np.column_stack([X/S**.4,np.log(S)])
    tar=features[G[q]].mean(0)
    from scipy.optimize import minimize
    for lam in [.0004,.004]:
        def fun(v):
            s=features[a]@v+np.log(c)
            w=softmax(s)
            return np.logaddexp.reduce(s)-tar@v+.5*lam*v@v,features[a].T@w-tar+lam*v
        op=minimize(fun,np.zeros(len(tar)),jac=True,method='L-BFGS-B')
        ratio=np.clip(softmax(features[a]@op.x+np.log(c))*len(t)/c,.12,9).astype('f')
        # Entropy balancing and inverse propensity train two independent weighted fits.
        for sign in [1,-1]:
            coef=ratio**sign
            lhs=E[a].T@((c*coef)[:,None]*E[a])
            beta=inv(lhs+60*np.eye(len(lhs),dtype='f'))@(E[a].T@(sums*coef[:,None]))
            yield f'entropy_{lam}_{sign}',E[b]@beta
    # Instrumental variables-style two-stage fit of labels through centered within-block signal.
    pc=prior+.0002
    A=(x.T@m+20*prior)/(freq[:,None]+20)
    for weight in [0,.5,1]:
        vals=[]
        for block in split:
            rr=(m[block].sum(0)+150*pc)/(len(block)+150)
            vals.append(m[block]*(pc/rr)**weight)
        V=np.vstack(vals)
        local=(x.T@V+20*V.mean(0))/(freq[:,None]+20)
        effect=np.log((local+.0001)/(V.mean(0)+.0001))
        for power in [.3,.75]:
            yield f'within_{weight}_{power}',np.log(pc)+z@effect/S[b]**power
if __name__=='__main__':
    with threadpool_limits(2):run('domain',domain,sys.argv[1:] or folds)
