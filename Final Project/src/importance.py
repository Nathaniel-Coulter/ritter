"""Validation only. Conditional ablation after selection, never fed back into fitting."""
from .models import *
from .prep import cachepath,ProcessPoolExecutor
def ablate(i,tr,va,winners):
    t,z,y=fit_rows(cachepath(),[2004,2005])
    train,valid=np.isin(t,np.array(tr,int)),np.isin(t,np.array(va,int))
    a,b=np.asfortranarray(z[train]),y[train]
    x,Y=np.asfortranarray(z[valid]),y[valid]
    assert min(t[valid])>max(t[train]) and max(t[valid])<=20051229
    starts=np.r_[0,np.where(np.diff(t[valid]))[0]+1]
    def losses(h):
        return np.add.reduceat((Y-h)**2,starts)/np.diff(np.r_[starts,len(Y)])
    base=losses(0)
    rows=[]
    for j in winners:
        model=learner(GRID[j]).fit(a,b)
        loss=losses(model.predict(x))
        for col,key in enumerate(ALPHA):
            v=x.copy(order='F')
            v[:,col]=model.median[col]
            miss=losses(model.predict(v))
            rows.extend((i,int(day),j,GRID[j][0],key,l,r,q) for day,l,r,q in zip(va,loss,miss,base))
    return rows
def explain(workers=4):
    folds=splits(read('coverage').date.astype(str).tolist())[2]
    grid=read('grid')
    winners=grid[grid.model!=0].drop_duplicates('family').model.tolist()
    with ProcessPoolExecutor(max_workers=min(4,workers)) as pool:
        jobs=[pool.submit(ablate,i,tr,va,winners) for i,(tr,va,_) in enumerate(folds,1)]
        out=pd.DataFrame([row for j in jobs for row in j.result()],columns=['fold','date','model','family','signal','original','neutralized','zero'])
    check=out.merge(read('validation')[['date','model','mse']],on=['date','model'],validate='m:1')
    np.testing.assert_allclose(check.original,check.mse,atol=1e-12,rtol=1e-8)
    csv('ablation',out)
    g=out.groupby(['family','signal'])[['original','neutralized','zero']].sum()
    g['loss_increase_pp']=100*(g.neutralized-g.original)/g.zero
    csv('importance',g.reset_index())
    print(g.loc['Spline'].loss_increase_pp.sort_values(ascending=False))
if __name__=='__main__':
    initialize()
    explain()
