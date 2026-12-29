"""Woodbury systems and numerical comparisons."""
from .prep import *
from scipy.linalg import cho_factor,cho_solve
import time
KAPPA=1e-5
def root(F):
    if not np.allclose(F,F.T,rtol=1e-13,atol=1e-15) or not np.isfinite(F).all():
        raise ValueError('Non-symmetric or missing risk')
    try:return np.linalg.cholesky(F)
    except np.linalg.LinAlgError:
        v,V=np.linalg.eigh(F)
        bound=max(abs(v))*SPEC['eigen_tolerance']
        if min(v)<-bound:raise ValueError('Indefinite covariance')
        return V[:,v>bound]*np.sqrt(v[v>bound])
class System:
    """A local instance is never shared between ID sets, dates or risk definitions."""
    def __init__(self,X,d,F,diag=False):
        if not np.isfinite(d).all() or np.any(d<=0) or not np.isfinite(X).all():raise ValueError('Invalid risk')
        self.d=d
        if diag:
            v=np.diag(F)
            if np.any(v<0) or not np.all(F==np.diag(v)):raise ValueError('Non-diagonal')
            self.U=X[:,v>0]*np.sqrt(v[v>0])
        else:self.U=X@root(F)
        self.W=self.U/d[:,None]
        self.K=cho_factor(np.eye(self.U.shape[1])+self.U.T@self.W)
    def solve(self,b):
        q=b/(self.d if b.ndim==1 else self.d[:,None])
        return q-self.W@cho_solve(self.K,self.U.T@q)
def reference(X,d,F,b,diag=True):
    # Plain square-root solve as in the first analysis.
    U=X*np.sqrt(F.diagonal()) if diag else X@root(F)
    q=b/d
    W=U/d[:,None]
    return q-W@np.linalg.solve(np.eye(U.shape[1])+U.T@W,U.T@q)
def optimal(X,d,F,A,diag=False):
    h=System(X,d,F,diag).solve(A)/KAPPA
    sig=d[:,None]*h+X@(F@(X.T@h))
    err=np.linalg.norm(KAPPA*sig-A,axis=0)/np.maximum(np.linalg.norm(A,axis=0),1e-20)
    balance=np.abs((h*A).sum(0)-KAPPA*(h*sig).sum(0))
    if not (np.max(err)<1e-9 and np.max(balance)<1e-5):raise ArithmeticError((err,balance))
    return h,err,balance
def benchmark():
    records=[]
    def measure(func):
        func()
        vals=[]
        for _ in range(SPEC['benchmark']['repeats']):
            start=time.perf_counter()
            func()
            vals.append((time.perf_counter()-start)*1000)
        return np.quantile(vals,[.25,.5,.75])
    for date in SPEC['benchmark']['dates']:
        with np.load(cachepath()/f'{date}.npz') as a:
            X,d,C=a['X'],a['d'],a['C']
        B=np.random.default_rng(2026).normal(size=(len(X),4))
        for n in SPEC['benchmark']['sizes']+[len(X)]:
            x,v,b=X[:n],d[:n],B[:n]
            for code,F in risks(C).items():
                if code not in ('D1','F1'):continue
                diag=code=='D1'
                def build():return System(x,v,F,diag)
                sys1=build()
                def single():return build().solve(b[:,0])
                def repeated():return np.column_stack([build().solve(col) for col in b.T])
                def plain():return reference(x,v,F,b[:,0],diag)
                def dense(rhs):return np.linalg.solve(np.diag(v)+(x@F)@x.T,rhs)
                batched=sys1.solve(b)
                ref=dense(b) if n<len(X) else repeated()
                err=np.linalg.norm(batched-ref)/np.linalg.norm(ref)
                single_err=np.linalg.norm(plain()-ref[:,0])/np.linalg.norm(ref[:,0])
                assert max(err,single_err)<1e-9
                functions={'setup':build,'single':single,'plain':plain,'four_repeated':repeated,
                           'four_batch':lambda:build().solve(b),'four_cached':lambda:sys1.solve(b),
                           'one_cached':lambda:sys1.solve(b[:,0])}
                if n<len(X):functions.update(dense=lambda:dense(b[:,0]),dense_four=lambda:dense(b))
                for method,fn in functions.items():
                    q1,med,q3=measure(fn)
                    records.append(dict(date=date,n=n,risk=code,method=method,full=n==len(X),q1=q1,ms=med,q3=q3,
                            batch_error=err,plain_error=single_err))
        print('Benchmark',date,flush=True)
    csv('benchmarks',pd.DataFrame(records))
