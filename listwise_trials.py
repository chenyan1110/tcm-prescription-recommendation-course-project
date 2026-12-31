"""Listwise learning with analytic Newton updates and set-valued feedback."""
from independent_lab import *
from scipy.sparse import csr_matrix
def models(t,q):
    a,ii,c,b,jj,y,w,m,sums=get(t,q)
    cols=np.argsort(-m.sum(0))[:240]
    order=np.arange(len(a))
    r=sums[:,cols]/c[:,None]
    mass=r.sum(1,keepdims=True)
    base=np.log(m[:,cols].mean(0)+.0001)
    # A shared geometry for functional gradient descent with symptom main effects and interactions.
    pair=X[a].T@(X[a]*c[:,None])
    i,j=np.where(np.triu(pair>12,1))
    T=np.column_stack([X/S**.33,D,.6*X[:,i]*X[:,j],np.ones((len(X),1),'f')])
    v=T[a]
    lhs=v.T@(v*c[:,None])
    lhs.flat[::len(lhs)+1]+=38
    smooth=cho_solve(cho_factor(lhs),v.T*c)
    # Scale exposure to the composition of each symptom signature, not number of drugs.
    for key in ['plackett','boundary','spherical','lambdarank','brier']:
        coef=np.zeros((v.shape[1],len(cols)),'f')
        z=np.broadcast_to(base,r.shape).copy()
        for step in range(30):
            # conditional logistic top-k surrogate, threshold uniquely chosen for 5 expected items
            cut=np.partition(z,-5,axis=1)[:,-5,None]
            if key=='plackett':
                p=softmax(z,axis=1)
                grad=(r-mass*p)/(p*mass+.02)
            elif key=='spherical':
                p=softmax(z,axis=1)
                proj=(r*p).sum(1,keepdims=True)/(p*p).sum(1,keepdims=True)
                grad=(r-p*proj)/(p*proj+.018)
            elif key=='brier':
                p=expit(z)
                grad=(r-p)/(p+.018)
            elif key=='lambdarank':
                # Pair each training positive with near-boundary negative rivals.
                top=np.argpartition(-z,8,axis=1)[:,:8]
                grad=np.zeros_like(z)
                for j in range(8):
                    h=top[:,j]
                    dz=z-z[order,h,None]
                    better=r*expit(-dz)-r[order,h,None]*expit(dz)
                    grad+=better
                    grad[order,h]-=better.sum(1)
                grad=grad/(.35+8*r+np.abs(grad))
            else:
                for i in range(5):
                    p=expit((z-cut)/.44)
                    cut+=.44*((p.sum(1,keepdims=True)-5)/(p*(1-p)).sum(1,keepdims=True).clip(.01)).clip(-2,2)
                g=p*(1-p)
                advantage=r-(g*r).sum(1,keepdims=True)/g.sum(1,keepdims=True).clip(.0001)
                grad=advantage*g/(.003+g*.05)
            update=smooth@np.clip(grad,-2,2)
            coef+=.28*update
            z=v@coef+base
            if step in [3,9,19,29]:
                result=np.full((len(b),H),-1000,'f')
                result[:,cols]=T[b]@coef+base
                yield f'list_{key}_{step+1}',result
if __name__=='__main__':
    with threadpool_limits(2):run('list',models,sys.argv[1:] or folds)
