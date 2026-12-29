"""Daily estimation, full triangular covariance reconstruction and unit diagnostics."""
from .paths import *
from .conventions import RISK,STYLE,ALPHA,universe,specific,diagonal
import numpy as np,pandas as pd,pyarrow.parquet as pq
from concurrent.futures import ProcessPoolExecutor
import importlib.util
SPEC=load(ROOT/'design.json')
def matrix(frame,names):
    a=pd.Index(names)
    i,j=a.get_indexer(frame.Factor1),a.get_indexer(frame.Factor2)
    v=frame.VarCovar.to_numpy(float)
    n=len(a)
    if min(i.min(),j.min())<0 or len(v)!=n*(n+1)//2 or not np.isfinite(v).all():
        raise ValueError('Incomplete covariance')
    keys=np.minimum(i,j)*n+np.maximum(i,j)
    if len(np.unique(keys))!=len(v):raise ValueError('Repeated or mirrored pair')
    C=np.empty((n,n))
    C[i,j]=v
    C[j,i]=v
    assert np.array_equal(C,C.T)
    return C,int((i<j).sum()),int((i>j).sum())
def project(X,raw,check=False):
    r=np.clip(raw,-.25,.25)
    g,_,rank,_=np.linalg.lstsq(X,r,rcond=1e-12)
    fit=X@g
    y=r-fit
    norm=np.linalg.norm
    orth=norm(X.T@y)/(norm(X)*norm(r) or 1.)
    assert orth<1e-10 and y@y<=r@r+1e-10
    pinv=np.nan
    if check:
        pinv=norm(fit-X@(np.linalg.pinv(X,rcond=1e-12)@r))
        assert pinv<1e-9
    return r,g,y,dict(rank=rank,orth=orth,reconstruction=norm(r-(fit+y)),pinv=pinv)
def risks(C):
    H=C*1e-4
    D=np.diag(np.diag(H))
    return dict(D1=D,D252=D/252,F1=H,F252=H/252)
def flags(raw,dv,cv,spread):
    return dict(nonfinite=~np.isfinite(raw),loss100=raw<=-1,outside=np.abs(raw)>.25,jump=raw>1,
        missing_spread=~np.isfinite(spread),daily_zero=dv==0,daily_missing=~np.isfinite(dv),
        composite_zero=cv==0,composite_missing=~np.isfinite(cv),
        conflict=np.isfinite(dv)&np.isfinite(cv)&((dv>0)!=(cv>0)),different_flags=(dv>0)!=(cv>0))
def part(year,location,cache):
    data=Path(location)
    s=pq.ParquetFile(data/f'pandas-frames.{year}.parquet')
    c=pq.ParquetFile(data/f'covariance.{year}.parquet')
    assert c.num_row_groups==s.num_row_groups
    info=[];ratios=[];proxy=[];frames=[];unique=set()
    meta=dict(stock=str(s.schema_arrow),covariance=str(c.schema_arrow),groups=s.num_row_groups)
    for k in range(s.num_row_groups):
        day=s.read_row_group(k,use_threads=False).to_pandas()
        cov=c.read_row_group(k,use_threads=False).to_pandas()
        t=int(day.DataDate.iloc[0])
        assert t//10000==year and (day.DataDate==t).all() and (cov.DataDate==t).all()
        keys=day.ID.to_numpy(str)
        unique.update(keys.tolist())
        u=universe(day)
        idx=np.flatnonzero(day.IssuerMarketCap.to_numpy()>1e9)
        assert np.array_equal(keys[idx],u.ID)
        X=u[RISK].to_numpy(float)
        Z=u[ALPHA].to_numpy(float)
        d=specific(u.SpecRisk)
        assert np.isfinite(X).all()
        raw=u.Ret.to_numpy(float)
        assert np.isfinite(raw).all()
        r,g,y,diag=project(X,raw,k==0 or t==20080916)
        u['Ret_raw']=raw;u['Ret']=r;u['Y']=y
        names=sorted(set(cov.Factor1)|set(cov.Factor2))
        extra=[n for n in names if n not in RISK]
        order=RISK+extra
        allC,_,_=matrix(cov,order)
        C=allC[:65,:65]
        ev=np.linalg.eigvalsh(C)
        assert len(C)==65 and ev[0]>=-1e-11*ev[-1]
        np.testing.assert_array_equal(diagonal(cov,t),C.diagonal()*1e-4)
        if k==0:
            alt=cov.sample(frac=1,random_state=2026).copy()
            alt.loc[::2,['Factor1','Factor2']]=alt.loc[::2,['Factor2','Factor1']].to_numpy()
            np.testing.assert_array_equal(matrix(alt,order)[0],allC)
        if t==20040102:
            import patsy
            design=patsy.dmatrix('0 + '+' + '.join(RISK),u,return_type='dataframe',NA_action='raise')
            assert design.index.equals(u.index) and list(design)==RISK and day.shape==(12435,93)
            np.testing.assert_array_equal(design,X)
            assert np.isclose(day.SpecRisk.iloc[0],9.014505) and np.isclose(diagonal(cov,t,['1DREVRSL'])[0],.000195886921)
        total=u.TotalRisk.to_numpy()
        valid=np.isfinite(total)&(total>0)
        spec=u.SpecRisk.to_numpy()
        for risk,F in risks(C).items():
            v=(X*X)@F.diagonal() if risk[0]=='D' else np.sum((X@F)*X,axis=1)
            hat=100*np.sqrt(252*(d+v[...]))
            a,b=hat[valid],total[valid]
            ratios.append(dict(date=t,risk=risk,n=len(a),ratio=np.median(a)/np.median(b),
                individual=np.median(a/b),p05=np.quantile(a/b,.05),p95=np.quantile(a/b,.95),
                mad=np.median(abs(a-b)),log_rmse=np.mean(np.log(a/b)**2)**.5))
        if t<20051230:
            obs=total**2-spec**2
            for partname,nm,M in [('core',RISK,C),('all',order,allC)]:
                missing=set(nm)-set(u.columns)
                if missing:
                    proxy.append(dict(date=t,design=partname,missing=' '.join(missing)))
                    continue
                V=u[nm].to_numpy(float)
                est=np.sum((V@M)*V,axis=1)
                for factor in (1,252):
                    use=valid&np.isfinite(est)&(obs>1e-6)
                    delta=est[use]*factor-obs[use]
                    proxy.append(dict(date=t,design=partname,factors=len(nm),multiplier=factor,n=use.sum(),
                        negative=(obs<0).sum(),excluded=(~use).sum(),ratio=np.median(est[use]*factor/obs[use]),
                        median_abs=np.median(abs(delta)),p95_abs=np.quantile(abs(delta),.95),mean_error=delta.mean()))
        liq=day[['DailyVolume','CompositeVolume','BidAskSpread']].to_numpy(float)
        ret=day.Ret.to_numpy(float)
        counts={f'{name}_{key}':v.sum() for name,ix in [('all',slice(None)),('eligible',idx)]
                for key,v in flags(ret[ix],*liq[ix].T).items()}
        info.append(dict(date=t,rows=len(day),eligible=len(u),above=(raw>.25).sum(),below=(raw<-.25).sum(),
            threshold=(day.IssuerMarketCap==1e9).sum(),missing_cap=day.IssuerMarketCap.isna().sum(),
            invalid_signals=(~np.isfinite(Z)).sum(),missing_risk=(~np.isfinite(X)).sum(),min_specific=d.min(),
            factors=len(order),pairs=len(cov),core_pairs=65*66//2,lex_upper=(cov.Factor1<cov.Factor2).sum(),
            lex_lower=(cov.Factor1>cov.Factor2).sum(),min_eig=ev[0],max_eig=ev[-1],cond=ev[-1]/ev[0],**counts,**diag))
        if year<2006 and t<20051230:frames.append(np.column_stack([np.full(len(y),t),Z,y]))
        if t>=20051230 or t in SPEC['benchmark']['dates']:
            np.savez(target(cache/f'{t}.npz'),X=X,Z=Z,d=d,C=C,ret=ret,idx=idx,liq=liq,keys=keys,g=g,y=y)
    assert sum(x['rows'] for x in info)==s.metadata.num_rows and sum(x['pairs'] for x in info)==c.metadata.num_rows
    if frames:np.save(target(cache/f'fit{year}.npy'),np.vstack(frames))
    save(cache/f'schema{year}.json',meta)
    print('Read',year,len(info),flush=True)
    return info,ratios,proxy,unique
def prepare(data,workers):
    import exchange_calendars as xc
    expected=load(ROOT/'inputs.json')
    for name,h in expected.items():
        path=data/name
        if linked(path) or path.stat().st_nlink!=1 or sha(path)!=h:raise ValueError('Check input '+name)
    digest=fingerprint(['inputs.json','design.json','src/prep.py','src/conventions.py'])
    cache=directory(WORK/digest[:16])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs=[pool.submit(part,y,data,cache) for y in range(2003,2011)]
        allparts=[j.result() for j in jobs]
    for i,name in enumerate(['coverage','units','systematic']):
        csv(name,pd.DataFrame([row for chunk in allparts for row in chunk[i]]))
    ids=np.array(sorted(set.union(*(x[3] for x in allparts))))
    np.save(target(cache/'ids.npy'),ids)
    dates=read('coverage').date.tolist()
    sessions=xc.get_calendar('XNYS',start='2002-12-01',end='2011-01-15').sessions_in_range('2003-01-01','2010-12-31')
    assert dates==sessions.strftime('%Y%m%d').astype(int).tolist()
    assert len(dates)==2015
    save(WORK/'prepared.json',dict(key=digest,dates=len(dates),ids=len(ids)))
    return cache
def cachepath():
    key=fingerprint(['inputs.json','design.json','src/prep.py','src/conventions.py'])
    assert load(WORK/'prepared.json')['key']==key
    return target(WORK/key[:16])
