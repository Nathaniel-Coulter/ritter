"""Trade by ID across the union of consecutive positions. No return enters today's order."""
from .holdings import *
def rebalance(old,ret,target_h,can):
    # ret is the matured, preceding row. Mark missing prior returns stale.
    drift=old*(1+np.where(np.isfinite(ret),ret,0.)[:,None])
    filled=np.where(can,target_h,drift)
    trades=filled-drift
    pending=target_h-filled
    assert np.allclose(drift+trades,filled,atol=1e-6)
    return drift,filled,trades,pending
def cost(q,bps):
    return np.asarray(q)*bps/10000
def align(prev_ids,old,ret,ids,targets):
    joint=np.union1d(prev_ids,ids)
    prev=np.zeros((len(joint),old.shape[1]))
    now=np.zeros_like(prev)
    mark=np.zeros(len(joint))
    p=np.searchsorted(joint,prev_ids);j=np.searchsorted(joint,ids)
    if len(np.unique(j))!=len(ids) or len(np.unique(p))!=len(prev_ids):raise ValueError('Duplicate')
    prev[p]=old;mark[p]=ret;now[j]=targets
    return joint,prev,mark,now,j
def ledger(window):
    desc=read('runs')
    book=list(desc.run);n=len(book)
    focus=[book.index(k) for k in ['A','Main','GF1','GF252','Edaily','DF1','DF252']]
    event=20070619
    cal=read('calendar')
    dates=cal.loc[(cal.role=='test') & (cal.primary if window=='primary' else True),'date'].tolist()
    cache=cachepath();dest=sleeve_dir()
    folder=directory(WORK/f'inventory_{window}')
    old=np.zeros((0,n));prior=np.array([],str);prior_ret=np.empty(0)
    previous=stockday(cache,20051230)
    last_pending=np.zeros((0,n))
    cash=np.zeros(n)
    days=[];impacts=[];tails=[];pendinglog=[]
    for k,t in enumerate(dates):
        a=stockday(cache,t)
        with np.load(dest/f'{window}_{t}.npz') as z:
            ids=z['keys'];H=z['H']
        assert np.array_equal(ids,a['keys'][a['idx']])
        joint,prior_h,rprev,orders,j=align(prior,old,prior_ret,ids,np.pad(H,((0,0),(0,3))))
        oldidx=np.searchsorted(joint,prior)
        today=pd.Index(a['keys']).get_indexer(joint)
        loc=pd.Index(previous['keys']).get_indexer(joint)
        lag=previous['liq'][loc].copy()
        lag[loc<0]=np.nan
        vol=np.isfinite(lag)&(lag>0)
        exists=today>=0
        orders[:,-3]=prior_h[:,0]  # previous target, without subsequent drift
        orders[:,-2:]=orders[:,[book.index('Edaily')]]
        can=np.ones_like(orders,dtype=bool)
        can[:,-3]=exists
        can[:,-2]=exists&vol[:,0]&vol[:,2]
        can[:,-1]=exists&vol[:,0]&vol[:,1]
        # Unavailable delayed orders are cancelled. Carry a disappearing legacy position.
        drift,h,dh,waiting=rebalance(prior_h,rprev,orders,can)
        marked=a['ret'][today].copy()
        marked[~exists]=np.nan
        raw=np.where(np.isfinite(marked),marked,0.)
        r=raw.clip(-.25,.25)
        extra=raw-r
        Q=abs(dh).sum(0)
        Q0=abs(h-prior_h).sum(0)
        Qcap=abs(h-prior_h*(1+np.nan_to_num(rprev).clip(-.25,.25))[:,None]).sum(0)
        buys=dh.clip(min=0).sum(0);sells=dh.clip(max=0).sum(0)
        gross=abs(h).sum(0)
        long=h.clip(min=0).sum(0);short=h.clip(max=0).sum(0)
        raw_p=raw@h;clipped=r@h
        diff=extra@h
        inc=np.zeros(n);event_raw=np.zeros(n)
        if t==event:
            hit=j[raw[j].argmax()]
            inc=h[hit]*extra[hit]
            event_raw=h[hit]*raw[hit]
        unpriced=abs(h[~np.isfinite(marked)]).sum(0)
        liq=a['liq'][today].copy()
        liq[~exists]=np.nan
        quote=np.isfinite(liq[:,2])&(liq[:,2]>0)
        pre_cash=cash.copy()
        cash-=dh.sum(0)
        np.testing.assert_allclose(pre_cash+drift.sum(0),cash+h.sum(0),atol=1e-5)
        np.testing.assert_allclose([Q,gross,raw_p-clipped],[buys-sells,long-short,diff],atol=1e-5)
        flags_now=flags(a['ret'][a['idx']],*a['liq'][a['idx']].T)
        for col in focus:
            for typ,mask in flags_now.items():
                subs=j[mask]
                impacts.append((window,book[col],t,typ,len(subs),abs(h[subs,col]).sum(),
                    h[subs,col]@raw[subs],h[subs,col]@extra[subs]))
            for i in j[extra[j]!=0]:
                tails.append((window,book[col],t,joint[i],h[i,col],raw[i],h[i,col]*extra[i]))
        closed=np.zeros(n,int);closed[:]=((last_pending!=0)&(waiting[oldidx]==0)&(orders[oldidx]==0)&(prior_h[oldidx]!=0)).sum(0)
        noexit=(~exists)&(abs(drift).sum(1)>0)
        terminal=abs(h*(1+raw[:,None])).sum(0) if k==len(dates)-1 else np.zeros(n)
        # Raw payoff drift is held fixed across all payoff-only sensitivities.
        data=dict(window=window,run=book,date=t,realized=cal.loc[cal.date==t,'realized'].item(),
            long=long,short=short,gross=gross,net=long+short,short_magnitude=-short,
            buys=buys,sells=sells,Q=Q,Q0=Q0,Qcap=Qcap,turnover=np.divide(Q,gross,out=np.full(n,np.nan),where=gross>0),
            opening=Q if k==0 else np.zeros(n),recurring=Q if k else np.zeros(n),terminal=terminal,
            cap_drift_delta=Q-Qcap,quote_traded=abs(dh[quote]).sum(0),missing_quote_Q=abs(dh[~quote]).sum(0),
            unseen_exit=abs(dh[noexit]).sum(0),unseen_ids=((prior_h!=0)&(~exists)[:,None]).sum(0),
            reversals=(h*prior_h<0).sum(0),entry=((prior_h==0)&(h!=0)).sum(0),exit=((prior_h!=0)&(h==0)).sum(0),
            prior_extreme=abs(prior_h[abs(rprev)>.25]).sum(0),prior_invalid=abs(prior_h[(rprev<=-1)|~np.isfinite(rprev)]).sum(0),
            unpriced=unpriced,incomplete=unpriced>0,blocked_entries=((waiting!=0)&(prior_h==0)).sum(0),
            waiting_buy=waiting.clip(min=0).sum(0),waiting_sell=waiting.clip(max=0).sum(0),
            frozen=abs(h*(~can)).sum(0),pending_exit=((orders==0)&(h!=0)).sum(0),late_exits=closed,cash=cash,
            clip=clipped,raw=raw_p,tail=diff,clip20=raw.clip(-.20,.20)@h,eventcap=raw_p-inc,
            leave_event=raw_p-event_raw,leave_day=raw_p if t!=event else np.full(n,np.nan),
            largest_tail=(extra[:,None]*h)[abs(extra[:,None]*h).argmax(0),np.arange(n)],
            active=(h!=0).sum(0),borrow50=-short*.005/252,borrow200=-short*.02/252,
            net5=clipped-cost(Q,5),opening_order=(k==0))
        days.append(pd.DataFrame(data))
        for col in [-3,-2,-1]:
            for ix in np.flatnonzero((waiting[:,col]!=0)|((~exists)&(h[:,col]!=0))):
                pendinglog.append((t,book[col],joint[ix],h[ix,col],waiting[ix,col],exists[ix]))
        np.savez(target(folder/f'{t}.npz'),ids=joint,h=h,dh=dh,raw=marked,pending=waiting[:,-3:])
        active=(abs(h).sum(axis=1)>0)
        old=h[active];prior=joint[active];prior_ret=marked[active];last_pending=waiting[active]
        previous=a
        if k%250==0:print('Inventory',window,t,flush=True)
    tail=pd.DataFrame(tails,columns=['window','run','date','id','holding','raw','impact'])
    tail.to_parquet(target(folder/'tails.parquet'))
    pd.DataFrame(pendinglog,columns=['date','run','id','marked','pending','observed']).to_parquet(target(folder/'frozen.parquet'))
    return pd.concat(days,ignore_index=True),pd.DataFrame(impacts,columns=['window','run','date','flag','count','gross','raw','tail']),tail
def execute():
    with ProcessPoolExecutor(max_workers=2) as pool:
        rec=list(pool.map(ledger,['primary','extended']))
    trades,impact,tail=[pd.concat([x[j] for x in rec],ignore_index=True) for j in range(3)]
    risk=pd.read_parquet(sleeve_dir()/'riskdata.parquet')
    out=trades.merge(risk,on=['window','date','run'],how='left',validate='1:1')
    compare=out.projection_profit.notna()
    np.testing.assert_allclose(out.loc[compare,'clip'],out.loc[compare,'projection_profit'],atol=1e-5)
    np.testing.assert_allclose(out.loc[compare,'raw'],out.loc[compare,'valuation_raw'],atol=1e-5)
    out.sort_values(['window','run','date'],inplace=True)
    by=out.groupby(['window','run'])
    for key in ['raw','clip','net5','clip20','eventcap']:
        out['cumulative_'+key]=by[key].cumsum()
        out['drawdown_'+key]=out['cumulative_'+key]-by['cumulative_'+key].cummax().clip(lower=0)
    for key in ['clip','raw']:
        out['z_'+key]=(out[key]-out.forecast_profit)/out.risk.replace(0,np.nan)
        out['rolling_'+key]=by[key].transform(lambda v:v.rolling(63).std())/np.sqrt(by.risk.transform(lambda v:(v**2).rolling(63).mean())).replace(0,np.nan)
    out.to_parquet(target(RES/'daily.parquet'),index=False,compression='zstd')
    for w in ['primary','extended']:
        csv(w,out[(out.window==w)&(out.run=='Main')])
    impact['year']=impact.date//10000
    csv('anomaly_flags',impact.groupby(['window','run','year','flag'])[['count','gross','raw','tail']].sum().reset_index())
    extremes=[]
    for (w,k),v in tail.groupby(['window','run']):
        tab=v.groupby('date').impact.sum()
        for name,values in [('security',v.set_index('date').impact),('day',tab)]:
            for side,sub in [('loss',values[values<0].nsmallest(10)),('gain',values[values>0].nlargest(10))]:
                for rank,(t,q) in enumerate(sub.items(),1):extremes.append([w,k,name,side,rank,t,q])
    csv('extremes',pd.DataFrame(extremes,columns=['window','run','level','sign','rank','date','impact']))
    return out
