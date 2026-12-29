"""Independent formation, fixed and re-optimized comparisons. No labels in form()."""
from .models import restore,score
from .risk import *
from .conventions import ALPHA
FAMILIES=['Elastic','Quadratic','Spline','Boost']
def dictionary(sel):
    base,main=sel['baseline'],sel['selected']
    rows=[]
    def add(key,parent,model=base,risk='D1',sizing='optimal',screen='cap',timing='close'):
        rows.append(dict(run=key,parent=parent,model=model,risk=risk,scale=252 if risk.endswith('252') else 1,
            sizing=sizing,screen=screen,timing=timing))
    add('A','archive')
    add('Main','A',main)
    for name in FAMILIES:add('B'+name,'A',name)
    for code in ['D252','F1','F252']:
        add('C'+code,'A',base,code,'fixed')
        add('D'+code,'A',base,code)
        add('M'+code,'D'+code,base,code,'matched')
    for k in ['daily','composite','quoted']:add('E'+k,'A',screen=k)
    for code in ['F1','F252']:
        add('U'+code,'Main',main,code)
        add('G'+code,'U'+code,main,code,screen='daily')
        add('MG'+code,'G'+code,main,code,'matched','daily')
    add('MMain','Main',main,'D1','matched')
    add('Delay','A',base,'D1','lagged','cap','next')
    add('Blocked','Edaily',base,'D1','inventory','daily','volume and quote')
    add('Dual','Edaily',base,'D1','inventory','daily','both volume fields')
    return pd.DataFrame(rows)
def masks(lag):
    pos=np.isfinite(lag)&(lag>0)
    return {'cap':np.ones(len(lag),bool),'daily':pos[:,0],'composite':pos[:,1],'quoted':pos[:,0]&pos[:,2]}
def form(X,d,C,pred,lag,desc):
    """Batch only compatible right hand sides. No outcomes accepted."""
    F=risks(C);eligible=masks(lag)
    answers={};err={};bal={}
    for (cov,screen),group in desc[desc.sizing=='optimal'].groupby(['risk','screen']):
        take=eligible[screen]
        names=list(group.model.unique())
        A=np.column_stack([pred[k] for k in names])
        H=np.zeros_like(A)
        errors=balances=np.full(len(names),np.nan)
        if np.any(take):
            H[take],errors,balances=optimal(X[take],d[take],F[cov],A[take],cov.startswith('D'))
        for row in group.itertuples():
            j=names.index(row.model)
            answers[row.run]=H[:,j];err[row.run]=errors[j];bal[row.run]=balances[j]
    reference=np.abs(answers['A']).sum()
    for row in desc.itertuples():
        if row.sizing=='fixed':answers[row.run]=answers['A']
        if row.sizing=='matched':
            h=answers[row.parent]
            answers[row.run]=h*(reference/(np.abs(h).sum() or 1))
    H=np.column_stack([answers[k] for k in desc.run])
    return H,err,bal,eligible

def measures(X,d,C,g,Y,Z,raw,H,pred,models,desc,t,window,err,bal,eligible,lag):
    f=risks(C)
    e=X.T@H
    gross=np.abs(H).sum(0)
    Vs=(d[:,None]*np.square(H)).sum(0)
    r=raw.clip(-.25,.25)
    spec_pnl=Y@H
    total=r@H
    raw_p=raw@H
    rows=[];fac=[];contrib=[]
    for j,row in enumerate(desc.itertuples()):
        name=row.run
        h=H[:,j];ex=e[:,j];F=f[row.risk]
        fc=ex*(F@ex)
        fcash=ex*g
        vs=Vs[j];vf=ex@F@ex
        var=vs+vf
        sigma=np.sqrt(var)
        alpha=pred[row.model]
        G=gross[j]
        keep=eligible[row.screen]
        assert abs(fcash.sum()+spec_pnl[j]-total[j])<1e-5
        assert abs(fc.sum()-vf)<1e-5+abs(vf)*1e-10
        if row.sizing=='matched' and G:assert abs(G-gross[0])<1e-4
        if row.sizing=='fixed':assert np.array_equal(h,H[:,0])
        rows.append(dict(window=window,date=t,run=name,eligible=len(raw),investable=keep.sum(),
            no_history=(~np.isfinite(lag).any(1)).sum(),excluded_notional=np.abs(H[~keep,0]).sum(),
            signal_coverage=abs(alpha[keep]).sum()/(abs(alpha).sum() or 1),
            forecast_profit=h@alpha,specific_var=vs,factor_var=vf,risk=sigma,
            share=100*vs/var if var else np.nan,vol_ratio=100*np.sqrt(vs/var) if var else np.nan,
            solve_error=err.get(name,np.nan),balance=bal.get(name,np.nan),
            beta_exposure=ex[0],max_position=abs(h).max(),top10=np.partition(abs(h),-10)[-10:].sum()/G if G else np.nan,
            effective=G*G/(h@h) if G else np.nan,style_pnl=fcash[:6].sum(),industry_pnl=fcash[6:].sum(),
            style_var=fc[:6].sum(),industry_var=fc[6:].sum(),residual_pnl=spec_pnl[j],
            projection_profit=total[j],valuation_raw=raw_p[j],specific_max=(d*h*h).max(),
            event_holding=h[np.argmax(raw)] if t==20070619 else np.nan))
        if name in ['A','Main','DD252','DF1','DF252','CD252','CF1','CF252','GF1','GF252','Edaily','UF1']:
            fac.append(pd.DataFrame(dict(window=window,run=name,date=t,factor=RISK,exposure=ex,
                per_million=ex*1e6/G if G else np.nan,variance=fc,volatility=fc/sigma if sigma else np.nan,
                pct=100*fc/var if var else np.nan,profit=fcash)))
        if row.model=='Elastic' and name in ('A','BElastic','Main','DF1','DF252','DD252'):
            m=models['Elastic']
            values=np.r_[h.sum()*m.reg.intercept_,(h@m.design(Z))*m.reg.coef_]
            assert abs(values.sum()-h@alpha)<1e-6
            contrib.append(dict(window=window,date=t,run=name,**dict(zip(['intercept']+ALPHA,values))))
    return rows,fac,contrib
def stockday(cache,t):
    with np.load(cache/f'{int(t)}.npz') as a:return {k:a[k] for k in a.files}
def sleeve_dir():
    return directory(modelpath()/fingerprint(['src/holdings.py','src/risk.py','results/selection.json'])[:12])
def modelpath():
    from .models import modelwork
    return modelwork()
def build_year(w,year):
    cache=cachepath()
    dest=sleeve_dir()
    label=f'{w}_{year}'
    if (dest/f'{label}.done').exists():return
    models=restore(w)
    choices=load(RES/'selection.json')
    desc=dictionary(choices).iloc[:-3]
    cal=read('calendar')
    ts=cal.loc[cal.date//10000==year,'date'].tolist()
    prev=stockday(cache,cal.date.iloc[cal.date.tolist().index(ts[0])-1])
    rows=[];factors=[];effects=[];forecasts=[]
    for b in range(0,len(ts),25):
        dates=ts[b:b+25]
        days=[stockday(cache,t) for t in dates]
        z=np.vstack([a['Z'] for a in days])
        chunks=np.cumsum([len(a['Z']) for a in days])[:-1]
        preds={k:np.split(models[k].predict(z),chunks) for k in FAMILIES}
        for k,(t,a) in enumerate(zip(dates,days)):
            idx=a['idx'];ids=a['keys'][idx]
            loc=pd.Index(prev['keys']).get_indexer(ids)
            lag=prev['liq'][loc].copy()
            lag[loc<0]=np.nan
            pred={model:values[k] for model,values in preds.items()}
            X,d,C=a['X'],a['d'],a['C']
            H,err,bal,eligible=form(X,d,C,pred,lag,desc)
            if k==0 and b==0:
                test={**a,'ret':-a['ret'],'y':np.zeros_like(a['y'])}
                again=form(test['X'],test['d'],test['C'],pred,lag,desc)[0]
                np.testing.assert_array_equal(H,again)
                np.testing.assert_allclose(reference(X,d,risks(C)['D1'],pred[choices['baseline']])/KAPPA,
                                            H[:,0],rtol=1e-8,atol=1e-5)
            # First use of ex-post fields for this decision
            for fam,forecast in pred.items():
                forecasts.append(dict(window=w,family=fam,date=t,n=len(idx),avg=forecast.mean(),sd=forecast.std(),
                                      **score(a['y'],forecast)))
            rec,fac,imp=measures(X,d,C,a['g'],a['y'],a['Z'],a['ret'][idx],H,pred,models,desc,t,w,err,bal,eligible,lag)
            rows.extend(rec);factors.extend(fac);effects.extend(imp)
            np.savez(target(dest/f'{w}_{t}.npz'),keys=ids,H=H,pred=np.column_stack([pred[m] for m in FAMILIES]))
            prev=a
    for name,df in [('forecasts',pd.DataFrame(forecasts)),('risk',pd.DataFrame(rows)),
                    ('attribution',pd.concat(factors,ignore_index=True)),('linear',pd.DataFrame(effects))]:
        df.to_parquet(target(dest/f'{name}_{label}.parquet'),index=False)
    save(dest/f'{label}.done',dict(dates=len(ts)))
    print('Holdings',label,flush=True)
def books(workers):
    desc=dictionary(load(RES/'selection.json'))
    csv('runs',desc)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs=[pool.submit(build_year,w,y) for w in ['primary','extended']
               for y in ([2006] if w=='primary' else range(2006,2011))]
        for job in jobs:job.result()
    for name in ['forecasts','risk','attribution','linear']:
        df=pd.concat([pd.read_parquet(p) for p in sorted(sleeve_dir().glob(name+'_*.parquet'))],ignore_index=True)
        if name in ['forecasts','linear']:csv(name,df)
        elif name=='risk':df.to_parquet(target(sleeve_dir()/'riskdata.parquet'),index=False)
        else:df.to_parquet(target(RES/'attribution.parquet'),index=False,compression='zstd')
