"""Equal-date inference, realized attribution, implementation scenarios and scorecards."""
from .trades import *
PERIODS=['Primary','Extended','Additional','2006','2007','2008','2009','2010']
def segment(b,p):
    w='primary' if p=='Primary' else 'extended'
    keep=b.window==w
    if p=='Additional':keep &= b.date>=20070101
    if p.isnumeric():keep &= b.date//10000==int(p)
    return b[keep].sort_values('date',kind='stable')
def boot_sums(X,L,draws=20000,seed=2026):
    # One array of random starts per sample and block length, shared by all columns.
    n=len(X)
    rng=np.random.default_rng(seed)
    m=(n+L-1)//L
    grid=rng.integers(0,n,size=(draws,m))
    sums=np.vstack([np.zeros(X.shape[1]),np.cumsum(np.vstack([X,X[:L]]),0)])
    lookup=sums[L:L+n]-sums[:n]
    last=n-(m-1)*L
    j=grid[:,-1]
    out=sums[j+last]-sums[j]
    for i in range(0,draws,128):
        out[i:i+128]+=lookup[grid[i:i+128,:-1]].sum(axis=1)
    return out
def hac(v,lags=10):
    x=v-np.mean(v)
    n=len(x)
    ss=x@x+2*sum((1-i/(lags+1))*(x[i:]@x[:-i]) for i in range(1,min(lags+1,n)))
    return np.sqrt(max(0,ss))/n
def drawdown(y):
    c=np.r_[0.,np.cumsum(y)]
    return (c-np.maximum.accumulate(c)).min()
def inference(b,fore,choice):
    results=[];hacs=[]
    for p in PERIODS[:3]:
        v=segment(fore,p)
        f={k:g.reset_index(drop=True) for k,g in v.groupby('family')}
        a=f[choice['baseline']];n=len(a)
        trades={name:g.reset_index(drop=True) for name,g in segment(b,p).groupby('run')}
        cols={'zero':a.zero.to_numpy()};ratios=[]
        for k,g in f.items():
            assert np.array_equal(a.date,g.date) and np.array_equal(a.n,g.n)
            cols[k]=g.mse.to_numpy()
            for label,arr in [('ic',g.ic),('dic',g.ic-a.ic)]:
                cols[k+label]=arr.fillna(0).to_numpy()
                cols[k+label+'N']=arr.notna().to_numpy(float)
                ratios.append((k,label,k+label,k+label+'N'))
            diff=(g.mse-a.mse).to_numpy()
            hacs.append(dict(period=p,family=k,days=n,mean_loss_delta=diff.mean(),se=hac(diff),
                             bandwidth=10,primary=p=='Primary' and k==choice['selected']))
        for name in ['A','Main','BBoost','BQuadratic','BSpline','GF1','GF252','MMain','MGF1']:
            assert np.array_equal(trades[name].date,a.date)
            for kind in ('clip','net5','raw'):
                cols[name+'_'+kind]=(trades[name][kind]-trades['A'][kind]).to_numpy()
        matrix=pd.DataFrame(cols)
        for L in [10,5,20]:
            draws=pd.DataFrame(boot_sums(matrix.to_numpy(),L),columns=matrix.columns)
            point=matrix.sum()
            def summary(key,metric,fn,count=n):
                values=fn(draws)
                lo,hi=np.nanpercentile(values,[2.5,97.5]) if count else (np.nan,np.nan)
                results.append(dict(period=p,run=key,metric=metric,n=n,defined=count,block=L,draws=20000,seed=2026,
                                    estimate=fn(point) if count else np.nan,low=lo,high=hi))
            for name in f:
                summary(name,'gain',lambda x:100*(1-x[name]/x.zero))
                summary(name,'gain_delta',lambda x:100*(x[choice['baseline']]-x[name])/x.zero)
            for name,label,key,den in ratios:
                summary(name,label,lambda x:x[key]/x[den],int(point[den]))
            for c in matrix.columns:
                if '_' in c:
                    name,kind=c.split('_')
                    summary(name,'mean_delta_'+kind,lambda x:x[c]/n)
    csv('intervals',pd.DataFrame(results))
    csv('hac',pd.DataFrame(hacs))

def summarize():
    b=pd.read_parquet(RES/'daily.parquet')
    fore=read('forecasts')
    choice=load(RES/'selection.json')
    scorecard=[];costs=[];ranked=[];profiles=[];timing=[];forecast_stats=[]
    factors=pd.read_parquet(RES/'attribution.parquet')
    tails=pd.concat([pd.read_parquet(WORK/f'inventory_{w}/tails.parquet') for w in ('primary','extended')])
    for p in PERIODS:
        data=segment(b,p)
        base=data[data.run=='A'].reset_index(drop=True)
        for k,groups in segment(fore,p).groupby('family'):
            forecast_stats.append(dict(period=p,family=k,n=len(groups),rows=groups.n.sum(),ic=groups.ic.mean(),
                defined=groups.ic.count(),mse=groups.mse.mean(),zero=groups.zero.mean(),gain=100*(1-groups.mse.sum()/groups.zero.sum()),
                prediction_sd=groups.sd.mean(),prediction_mean=groups.avg.mean()))
        for k,g in data.groupby('run'):
            g=g.reset_index(drop=True)
            assert np.array_equal(g.date,base.date)
            if k=='Delay':
                keep=g.date!=20060103
                timing.append(dict(period=p,first=g[keep].date.min(),last=g.date.max(),n=keep.sum(),
                    original=base[keep]['clip'].sum(),delayed=g[keep]['clip'].sum(),raw=g[keep].raw.sum(),
                    original_raw=base[keep].raw.sum(),unavailable=g.incomplete.sum(),blocked=g.blocked_entries.sum()))
            v=dict(period=p,run=k,days=len(g),first=g.date.min(),last=g.date.max(),observations=g.eligible.sum(),
                   mean_names=g.investable.mean(),cash_days=(g.gross==0).sum(),missing_marks=g.incomplete.sum(),
                   full_turn=g.turnover.mean(),turn95=g.turnover.quantile(.95),turn99=g.turnover.quantile(.99),
                   rms=(g.risk.pow(2).mean())**.5,solve_max=g.solve_error.max(),balance_max=g.balance.max(),
                   risk_cut=100*(1-g.risk/base.risk).mean(),concentration=g.top10.mean(),effective_n=g.effective.mean(),
                   emax=g.max_position.max(),quote_pct=100*g.quote_traded.sum()/g.Q.sum() if g.Q.sum() else np.nan,
                   excluded_notional=g.excluded_notional.mean(),coverage=g.signal_coverage.mean(),
                   freeze_peak=g.frozen.max(),pending_peak=(g.waiting_buy-g.waiting_sell).max(),
                   stale_peak=g.unpriced.max(),missing_ids=g.unseen_ids.sum(),mean_abs_net=abs(g.net).mean())
            for n in ['long','short','gross','net','forecast_profit','risk','share','vol_ratio','style_var','industry_var','specific_var','factor_var']:
                v[n]=g[n].mean()
            for n in ['Q0','Q','Qcap','recurring','opening','terminal','borrow50','borrow200','unseen_exit',
                      'style_pnl','industry_pnl','residual_pnl','late_exits','blocked_entries','tail','leave_day','leave_event','eventcap','clip20','net5']:
                v[n]=g[n].sum(min_count=1)
            for n in ['raw','clip']:
                y=g[n].to_numpy();z=g['z_'+n].dropna()
                v.update({n:y.sum(),n+'_mean':y.mean(),n+'_sd':y.std(ddof=1),n+'_dd':drawdown(y),
                    n+'_ratio':y.std(ddof=1)/v['rms'] if v['rms'] else np.nan,
                    n+'_zmean':z.mean(),n+'_zsd':z.std(),n+'_gt2':(abs(z)>2).mean(),n+'_gt3':(abs(z)>3).mean()})
            v['net5_dd']=drawdown(g.net5.to_numpy())
            v['break_even']=1e4*v['clip']/v['Q'] if v['Q'] else np.nan
            v['bp_gross']=1e4*v['clip']/g.gross.sum() if g.gross.sum() else np.nan
            scorecard.append(v)
            # Ending positions are liquidated only at the actual end of the book.
            for payoff in ['clip','raw','clip20','eventcap']:
                y=g[payoff].to_numpy()
                for trade in ['Q','Q0','Qcap']:
                    for terminal in [False,True]:
                        if terminal and g.terminal.sum()==0:continue
                        q=g[trade].to_numpy().copy()
                        if terminal:q[-1]+=g.terminal.iloc[-1]
                        for borrow in [0,50,200]:
                            if trade!='Q' and borrow:continue
                            carry=-g.short.to_numpy()*borrow*1e-4/252
                            be=(y.sum()-carry.sum())*1e4/q.sum() if q.sum() else np.nan
                            for bp in SPEC['cost_bp']:
                                fees=cost(q,bp)
                                net=y-fees-carry
                                costs.append(dict(period=p,run=k,payoff=payoff,trade=trade,liquidate=terminal,
                                    fee_bp=bp,borrow_bp=borrow,traded=q.sum(),pre=y.sum(),fees=fees.sum(),borrow=carry.sum(),
                                    net=net.sum(),drawdown=drawdown(net),break_even=be,
                                    consumed=100*(fees.sum()+carry.sum())/y.sum() if y.sum()>0 else np.nan))
        fac=segment(factors,p).groupby(['run','factor']).agg(mean_exposure=('exposure','mean'),
            mean_per_million=('per_million','mean'),dispersion=('per_million','std'),abs_mean=('per_million',lambda x:x.abs().mean()),
            dollars=('profit','sum'),variance=('variance','mean'),volatility=('volatility','mean'),pct=('pct','mean')).reset_index()
        profiles.append(fac.assign(period=p))
        for k,g in segment(tails,p).groupby('run'):
            vals=g.impact.to_numpy();order=np.argsort(-abs(vals))
            for count in (1,5,10):
                impact=vals[order[:count]]
                ranked.append(dict(period=p,run=k,top=count,signed=impact.sum(),absolute=abs(impact).sum(),
                    share_net=impact.sum()/vals.sum(),share_abs=abs(impact).sum()/abs(vals).sum(),
                    otherwise_raw=data[data.run==k].raw.sum()-impact.sum()))
    for name,rows in [('scorecard',scorecard),('tail_summary',ranked),('delay',timing),('forecast_summary',forecast_stats)]:
        csv(name,pd.DataFrame(rows))
    csv('factor_summary',pd.concat(profiles,ignore_index=True))
    pd.DataFrame(costs).to_parquet(target(RES/'costs.parquet'),index=False,compression='zstd')
    annual=read('units')
    csv('annual_units',annual.groupby([annual.date//10000,'risk']).median(numeric_only=True).drop(columns='date').rename_axis(['year','risk']).reset_index())
    cv=read('validation')
    folds=cv.groupby(['family','model','fold']).agg(days=('date','size'),loss=('mse','mean'),zero=('zero','mean'),ic=('ic','mean'),defined=('ic','count')).reset_index()
    folds['gain']=100*(1-folds.loss/folds.zero)
    csv('validation_folds',folds)
    inference(b,fore,choice)
    print('Summarized',len(b),len(costs),'scenarios',flush=True)
