"""Generalized method of moments, using low-dimensional ingredient exposures as balancing variables."""
from independent_lab import *
from sklearn.decomposition import TruncatedSVD
from scipy.optimize import minimize
def trials(t,q):
    a,ii,c,b,jj,y,w,m,sums=get(t,q)
    x=X[G[t]];z=X[b]; v=X[G[q]]
    prior=m.mean(0);n=len(t)
    E=np.column_stack([X/S**.5,D,np.ones((len(X),1),'f')])
    A=E[G[t]];B=E[b]
    R=A.T@A
    R.flat[::len(R)+1]+=45
    delta=(v.mean(0)-x.mean(0))
    scale=np.sqrt(x.mean(0)+.004)
    for key,source in [('binary',y/np.sqrt(y.sum(1,keepdims=True))),('f1',m/np.sqrt(prior+.001)),('lift',y/np.sqrt(.02+y.mean(0)))]:
        code=TruncatedSVD(n_components=64,random_state=624).fit_transform(csr_matrix(source))
        code=np.column_stack([code,np.log(y.sum(1)+1)])
        code-=code.mean(0)
        code/=code.std(0).clip(.0001)
        # Exponential family balancing using a low-rank cross-covariance.
        F=(code.T@x/n)/scale
        C=code.T@code/n
        for reg in [.03,.15]:
            param=inv(F@F.T+reg*C+.0001*np.eye(len(F),dtype='f'))@(F@(delta/scale))
            exposure=code@param
            # Damp outliers across source blocks and apply score equations.
            exposures=[np.clip(exposure,-1.8,1.8)]
            block=np.arange(n)*54//n
            center=np.bincount(block,weights=exposure)/np.bincount(block)
            exposures.append(np.clip(exposure-center[block],-1.8,1.8))
            for j,r in enumerate(exposures):
                wt=np.exp(r).astype('f')
                wt/=wt.mean()
                rep=np.bincount(ii,weights=wt).astype('f')
                sums2=np.zeros_like(sums)
                np.add.at(sums2,ii,m*wt[:,None])
                for k in [.5,1.]:
                    gram=E[a].T@(E[a]*((1-k)*c+k*rep)[:,None])
                    gram.flat[::len(gram)+1]+=45
                    coef=cho_solve(cho_factor(gram),E[a].T@((1-k)*sums+k*sums2))
                    yield f'latent_{key}_{reg}_{j}_{k}',B@coef
            # Direct method of moments for label-prior shift, conditional covariance correction.
            cross=code.T@m/n
            shift=param@cross
            base=B@cho_solve(cho_factor(R),A.T@m)
            for beta in [.4,1]:
                yield f'intercept_{key}_{reg}_{beta}',base+beta*shift
            # Remove covariate shift already captured by the average conditional model.
            shift-=((v.mean(0)-x.mean(0))@((x.T@m+30*prior)/(x.sum(0)[:,None]+30)-prior))
            yield f'orthogonal_{key}_{reg}',base+shift
if __name__=='__main__':
    with threadpool_limits(2):run('moments',trials,sys.argv[1:] or folds)
