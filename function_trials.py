"""Analytic random networks, Laplacian harmonic functions and label coding."""
from independent_lab import *
def generate(t,q):
    a,ii,c,b,jj,y,w,m,sums=get(t,q)
    prior=m.mean(0)
    # Neural tangent recursion on the sphere, evaluated on observed signatures.
    V=np.column_stack([X/np.sqrt(S),D]).astype('f')/np.sqrt(2.)
    mat=V[np.r_[a,b]]@V[a].T
    nt=mat.copy()
    L=len(a)
    residual=sums/c[:,None]-prior
    for depth in range(1,7):
        mat=np.clip(mat,-1,1)
        d=1-np.arccos(mat)/np.pi
        mat=d*mat+np.sqrt(np.maximum(1-mat**2,0))/np.pi
        nt=nt*d+mat
        if depth in [1,3,6]:
            for mode,M in [('ntk',nt/(depth+1)),('gp',mat)]:
                for penalty in [8,60]:
                    K=M[:L].copy()
                    K.flat[::L+1]+=penalty/c+.015
                    coef=cho_solve(cho_factor(K,check_finite=False),residual,check_finite=False)
                    yield f'{mode}_{depth}_{penalty}',M[L:]@coef+prior
    # Harmonic extension on a graph that includes both labelled and unlabelled sets.
    nodes=np.union1d(a,b)
    train=np.searchsorted(nodes,a);query=np.searchsorted(nodes,b)
    cross=V[nodes]@V[nodes].T
    np.fill_diagonal(cross,-2)
    knn=np.argpartition(-cross,15,axis=1)[:,:15]
    rows=np.arange(len(nodes))[:,None]
    for tau in [.04,.15]:
        val=np.exp((cross[rows,knn]-1)/tau)
        adj=csr_matrix((val.ravel(),(np.repeat(rows[:,0],15),knn.ravel())),shape=cross.shape)
        adj=(adj+adj.T)*.5
        adj=adj.multiply(1/np.maximum(.0001,adj.sum(1).A)).tocsr()
        for alpha in [10,60]:
            bias=np.zeros((len(nodes),H),'f')
            bias[train]=(sums-c[:,None]*prior)/(c[:,None]+alpha)
            decay=np.full((len(nodes),1),.94,'f')
            decay[train]*=alpha/(c[:,None]+alpha)
            estimate=bias.copy()
            for _ in range(12):
                estimate=bias+decay*(adj@estimate)
            yield f'harmonic_{tau}_{alpha}',estimate[query]+prior
    # Conditional mean embedding using random hidden units, reduced by canonical correlations.
    rng=np.random.default_rng(639)
    for transform in ['relu','fourier']:
        W=rng.standard_normal((V.shape[1],768),dtype='f')
        R=V@W
        phi=np.maximum(R,0) if transform=='relu' else np.cos(1.8*R+rng.uniform(0,6.28,768).astype('f'))
        phi-=np.average(phi[a],weights=c,axis=0)
        T=phi[a].T@(phi[a]*c[:,None])
        C=phi[a].T@sums
        T.flat[::len(T)+1]+=2500.
        L=np.linalg.cholesky(T)
        from scipy.linalg import solve_triangular
        scale=np.sqrt(.002+prior)
        B=solve_triangular(L,C/scale,lower=True)
        Z=solve_triangular(L,phi[b].T,lower=True).T
        _,U=eigh(B@B.T,subset_by_index=(len(B)-96,len(B)-1))
        for r in [16,48,96]:
            P=U[:,-r:]
            yield f'canonical_{transform}_{r}',prior+((Z@P)@(P.T@B))*scale
if __name__=='__main__':
    with threadpool_limits(2):run('functions',generate,sys.argv[1:] or folds)
