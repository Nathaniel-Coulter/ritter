"""Forward selection. All sample-dependent operations live inside fit."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from .conventions import ALPHA
from .paths import *

MIX=[.2,.6,1.]
FRAC=[1.,.3,.1,.03,.01,.003,.001]
RIDGE=[.0001,.001,.01,.1,1.,10.,100.]
GRID=[('Zero',0.,0.)]+[('Elastic',r,v) for r in MIX for v in FRAC]+[('Quadratic',0.,v) for v in RIDGE]

def splits(dates):
    test=[d for d in dates if d>='20060101']
    maturity=dict(zip(dates,dates[1:]+[None]))
    use=[d for d in dates if d<test[0] and maturity[d]<test[0]]
    folds=[]
    seen=set()
    for q in range(4):
        val=[d for d in use if d[:4]=='2005' and (int(d[4:6])-1)//3==q]
        train=[d for d in use if d>='20040101' and maturity[d]<val[0]]
        purge=[d for d in dates if train[-1]<d<val[0]]
        assert len(purge)==1 and maturity[train[-1]]<val[0] and maturity[val[-1]]<test[0]
        assert set(val).isdisjoint(seen)
        assert set(train).isdisjoint(val) and not set(val).intersection(test)
        seen.update(val)
        folds.append((train,val,purge))
    assert seen=={d for d in use if d[:4]=='2005'}
    assert set(use).isdisjoint(test) and maturity[use[-1]]<test[0]
    return use,test,folds,maturity

@dataclass
class Forecast:
    setting: tuple
    def design(self,z,fit=False):
        if fit:
            self.median=np.nanmedian(np.where(np.isfinite(z),z,np.nan),axis=0)
        z=np.where(np.isfinite(z),z,self.median)
        if self.setting[0]=='Quadratic':
            if fit:
                self.poly=PolynomialFeatures(2,include_bias=False).fit(z)
            z=self.poly.transform(z)
        if fit:
            self.scaler=StandardScaler().fit(z)
        return self.scaler.transform(z)

    def fit(self,z,y):
        family,r,v=self.setting
        m=len(y)
        x=self.design(z,True)
        if family=='Elastic':
            self.penalty=v*np.max(np.abs(x.T@(y-y.mean())))/(m*r)
            self.reg=ElasticNet(alpha=self.penalty,l1_ratio=r,fit_intercept=True,
                                tol=1e-9,max_iter=5000,precompute=True,selection='cyclic')
        else:
            assert family=='Quadratic'
            self.penalty=m*v
            self.reg=Ridge(alpha=self.penalty,solver='cholesky')
        self.reg.fit(x,y)
        assert self.scaler.n_samples_seen_==m
        return self

    def predict(self,z):
        return self.reg.predict(self.design(z))

    def describe(self):
        labels=self.poly.get_feature_names_out(ALPHA) if hasattr(self,'poly') else ALPHA
        return dict(setting=self.setting,penalty=self.penalty,intercept=self.reg.intercept_,
                    coefficients=dict(zip(labels,self.reg.coef_.tolist())),
                    medians=self.median.tolist(),means=self.scaler.mean_.tolist(),
                    scales=self.scaler.scale_.tolist())

def score(y,a):
    good=np.isfinite(y)
    y,a=y[good],a[good]
    ic=np.nan
    if len(y)>1 and np.ptp(a)>0 and np.ptp(y)>0:
        v,w=rankdata(y),rankdata(a)
        v-=v.mean()
        w-=w.mean()
        ic=(v@w)/(np.linalg.norm(v)*np.linalg.norm(w))
    return dict(mse=np.mean((y-a)**2),zero=np.mean(y*y),ic=ic)

def arrays(panel,dates):
    block=panel[panel.DataDate.isin([int(t) for t in dates]) & panel.Y.notna()]
    sizes=block.groupby('DataDate',sort=False).size()
    assert sizes.index.astype(str).tolist()==dates
    return block[ALPHA].to_numpy(float),block.Y.to_numpy(float),sizes.to_numpy().cumsum()[:-1]


# Original split logic, scoring and two benchmark estimators above retained for parity.
from .prep import SPEC,cachepath
from sklearn.preprocessing import SplineTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import pickle,time
S=SPEC['spline'];B=SPEC['boost']
GRID+= [('Spline',k,c) for k,c in product(S['knots'],S['ridge_per_row'])]
GRID+= [('Boost',l,rate,n,reg) for l,rate,n,reg in product(B['leaves'],B['rates'],B['rounds'],B['l2'])]
class Nonlinear:
    def __init__(self,setting):self.setting=setting
    def transform(self,z,fit=False):
        if fit:self.median=np.nanmedian(np.where(np.isfinite(z),z,np.nan),axis=0)
        z=np.where(np.isfinite(z),z,self.median)
        if self.setting[0]=='Boost':return z
        if fit:
            self.maps={}
            for j,x in enumerate(z.T):
                knots=np.unique(np.quantile(x,np.linspace(0,1,self.setting[1])))
                if len(knots)>1:
                    self.maps[j]=SplineTransformer(knots=knots[:,None],degree=3,
                        extrapolation='constant',include_bias=False).fit(x[:,None])
        X=np.column_stack([v.transform(z[:,j:j+1]) for j,v in self.maps.items()])
        if fit:self.scaler=StandardScaler().fit(X)
        return self.scaler.transform(X)
    def fit(self,z,y):
        X=self.transform(z,True)
        if self.setting[0]=='Boost':
            _,leaves,rate,n,reg=self.setting
            self.reg=HistGradientBoostingRegressor(max_leaf_nodes=leaves,learning_rate=rate,
                max_iter=n,l2_regularization=reg,min_samples_leaf=B['min_samples_leaf'],
                early_stopping=False,random_state=2026,loss='squared_error')
        else:self.reg=Ridge(alpha=len(y)*self.setting[2],solver='cholesky')
        self.reg.fit(X,y)
        return self
    def predict(self,z):return self.reg.predict(self.transform(z))
def learner(s):
    return Forecast(s) if s[0] in ['Elastic','Quadratic'] else Nonlinear(s)
def fit_rows(cache,years):
    panel=np.vstack([np.load(cache/f'fit{y}.npy') for y in years])
    return panel[:,0].astype(int),np.asfortranarray(panel[:,1:-1]),panel[:,-1].copy()
def fold_job(work,cache,i,tr,va,which):
    file=target(work/f'cv{i}_{which}.csv')
    if file.exists():return
    t,z,y=fit_rows(cache,[2004,2005])
    train,valid=np.isin(t,np.array(tr,int)),np.isin(t,np.array(va,int))
    a,b=np.asfortranarray(z[train]),y[train]
    x,Y=np.asfortranarray(z[valid]),y[valid]
    assert not np.any(train&valid) and np.unique(t[valid]).tolist()==[int(v) for v in va]
    split=np.where(np.diff(t[valid]))[0]+1
    records=[]
    def add(j,pred,**details):
        for day,w,h in zip(va,np.split(Y,split),np.split(pred,split)):
            records.append(dict(fold=i,date=day,model=j,family=GRID[j][0],fit=len(b),rows=len(w),
                forecast_mean=h.mean(),forecast_sd=h.std(),**score(w,h),**details))
    if which=='base':
        add(0,np.zeros(len(x)))
        for j,s in enumerate(GRID):
            if s[0]!='Elastic':continue
            model=Forecast(s).fit(a,b)
            assert model.reg.n_iter_<5000
            add(j,model.predict(x),penalty=model.penalty,iterations=model.reg.n_iter_,
                active=np.count_nonzero(model.reg.coef_),gap=model.reg.dual_gap_)
    elif which.startswith('b'):
        leaves,rate=list(product(B['leaves'],B['rates']))[int(which[1:])]
        for reg in B['l2']:
            s=('Boost',leaves,rate,max(B['rounds']),reg)
            model=learner(s).fit(a,b)
            for n,pred in enumerate(model.reg.staged_predict(model.transform(x)),1):
                if n in B['rounds']:
                    add(GRID.index(('Boost',leaves,rate,n,reg)),pred,iterations=n)
    else:
        # Reuse only the training block's standardized design and sufficient statistics.
        for k in ([0] if which=='q' else S['knots']):
            fam='Quadratic' if not k else 'Spline'
            model=learner((fam,k,1))
            transform=model.design if not k else model.transform
            A=transform(a,True)
            V=transform(x)
            center=A.mean(axis=0)
            A-=center
            G=A.T@A
            h=A.T@(b-b.mean())
            for j,s in enumerate(GRID):
                if s[:2]!=(fam,k):continue
                coef=np.linalg.solve(G+np.eye(len(h))*len(b)*s[2],h)
                add(j,b.mean()+(V-center)@coef,penalty=len(b)*s[2],active=len(h))
            del A,V
    tmp=file.with_suffix('.partial')
    pd.DataFrame(records).to_csv(target(tmp),index=False)
    tmp.replace(file)
    print('Fold',i,which,'complete',flush=True)

def fit_job(work,cache,window,j):
    years=range(2004 if window=='primary' else 2003,2006)
    t,x,y=fit_rows(cache,years)
    assert max(t)==20051229
    s=GRID[j]
    m=learner(s).fit(x,y)
    file=target(work/f'{window}_{s[0]}.pkl')
    file.write_bytes(pickle.dumps(m,protocol=5))
    check=pickle.loads(file.read_bytes())
    sample=x[::251]
    a=m.predict(sample)
    np.testing.assert_allclose(a,check.predict(sample),atol=1e-14)
    row=dict(window=window,family=s[0],model=j,setting=str(s),rows=len(y),first=min(t),last=max(t),
             digest=sha(file),prediction_mean=a.mean(),prediction_sd=a.std(),
             intercept=float(m.reg._baseline_prediction[0,0] if s[0]=='Boost' else m.reg.intercept_))
    if s[0] in ['Elastic','Quadratic']:
        save(RES/f'{window}_{s[0]}.json',m.describe())
    # One input at a time, remaining signals held at the training medians.
    effects=[]
    for h,name in enumerate(ALPHA):
        quantiles=np.arange(.05,.951,.05)
        grid=np.tile(m.median,(len(quantiles),1))
        grid[:,h]=np.quantile(x[:,h],quantiles)
        for q,value,pred in zip(quantiles,grid[:,h],m.predict(grid)):
            effects.append(dict(window=window,family=s[0],signal=name,q=q,value=value,effect_bp=pred*1e4))
    print('Fitted',window,s,flush=True)
    return row,effects

def select(cv):
    rows=[]
    for j,g in cv.groupby('model',sort=True):
        assert len(g)==251 and g.date.is_unique
        rows.append(dict(model=int(j),family=GRID[j][0],settings=str(GRID[j]),mse=g.mse.mean(),
            gain=100*(1-g.mse.sum()/g.zero.sum()),ic=g.ic.mean(),defined=g.ic.count(),
            missing=g.ic.isna().sum(),scale=g.forecast_sd.mean()))
    return pd.DataFrame(rows).sort_values(['mse','model'],kind='stable')
def modelwork():
    return directory(cachepath()/fingerprint(['src/models.py','design.json'])[:12])
def train(workers=5):
    cache=cachepath()
    work=modelwork()
    dates=read('coverage').date.astype(str).tolist()
    use,test,folds,maturity=splits(dates)
    assert (use[-1],maturity[use[-1]],test[0],maturity['20061229'],maturity[test[-1]])==('20051229','20051230','20060103','20070103',None)
    d=read('coverage').set_index('date').eligible
    def count(days):return d.loc[list(map(int,days))].sum()
    csv('folds',pd.DataFrame([dict(fold=i,start=tr[0],end=tr[-1],n_fit=len(tr),fit_rows=count(tr),
         purge=gap[0],first=va[0],last=va[-1],n_valid=len(va),valid_rows=count(va))
         for i,(tr,va,gap) in enumerate(folds,1)]))
    cal=pd.DataFrame([dict(date=t,realized=maturity[t],role='fit' if t in use else 'test' if t in test else 'purged',
        primary=t[:4] in ['2004','2005','2006'],
        **{f'fold{i}':'fit' if t in tr else 'validate' if t in va else 'purge' if t in gap else ''
           for i,(tr,va,gap) in enumerate(folds,1)}) for t in dates])
    csv('calendar',cal)
    start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs=[pool.submit(fold_job,work,cache,i,tr,va,key) for key in ['base','q','s','b0','b1','b2','b3']
              for i,(tr,va,gap) in enumerate(folds,1)]
        for job in jobs:job.result()
        cv=pd.concat([pd.read_csv(q,float_precision='round_trip') for q in sorted(work.glob('cv*.csv'))],ignore_index=True)
        cv=cv.sort_values(['model','date'])
        assert len(cv)==len(GRID)*251
        csv('validation',cv)
        summary=select(cv)
        csv('grid',summary)
        top=summary[summary.model!=0].drop_duplicates('family')
        assert len(top)==4
        print(top.to_string(index=False),flush=True)
        jobs=[pool.submit(fit_job,work,cache,w,int(j)) for w in ['primary','extended'] for j in top.model]
        res=[j.result() for j in jobs]
    csv('effects',pd.DataFrame([x for _,effects in res for x in effects]))
    meta=pd.DataFrame([r for r,_ in res])
    csv('fits',meta)
    choice=dict(selected=top.family.iloc[0],baseline=top[top.family.isin(['Elastic','Quadratic'])].family.iloc[0],
                settings=top.set_index('family').settings.to_dict(),last_label=20051230,first_test=20060103,
                fit_hash=sha(RES/'fits.csv'),validation=sha(RES/'validation.csv'),design=sha(ROOT/'design.json'))
    save(RES/'selection.json',choice)
    save(AUDIT/'frozen_selection.json',choice)
    print('Frozen',choice,'seconds',time.perf_counter()-start,flush=True)
def restore(window):
    meta=read('fits')
    assert sha(RES/'fits.csv')==load(AUDIT/'frozen_selection.json')['fit_hash']
    models={}
    for row in meta[meta.window==window].itertuples():
        file=modelwork()/f'{window}_{row.family}.pkl'
        assert sha(file)==row.digest
        models[row.family]=pickle.loads(file.read_bytes())
    return models
