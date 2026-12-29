import unittest,tempfile,os
from numpy.testing import assert_allclose as close
from src.statistics import *
from src.models import GRID,select,Nonlinear,splits
class Mechanics(unittest.TestCase):
    def setUp(self):
        self.X=np.array([[1.,0.],[0.,1.],[1.,1.]])
        self.d=1e-4*np.array([1.,2.,3.])
        self.a=np.array([.00022,-.00022,.00006])
        self.raw=np.array([.30,-.02,.005])
    def fixture(self,F,want,pnl,risk):
        x,d,a=self.X,self.d,self.a
        h=optimal(x,d,F,a[:,None])[0].ravel()
        Sigma=np.diag(d)+x@F@x.T
        close(h,want,rtol=1e-10)
        close(h,np.linalg.solve(Sigma,a)/KAPPA)
        r,g,y,_=project(x,self.raw,True)
        close(y,[.075,.075,-.075])
        close(h@r,pnl)
        close(np.sqrt(h@Sigma@h),risk)
        close(h@a,KAPPA*h@Sigma@h)
        self.assertFalse(np.isclose(h@y,pnl))
        return h
    def test_full(self):
        F=1e-4*np.array([[1.,.5],[.5,4.]])
        h=self.fixture(F,[111538.46153846,-59230.76923077,17692.30769231],29157.6923076923,1965.471170757)
        e=self.X.T@h
        close(e@(F@e),1823431.952662722)
    def test_diagonal(self):
        h=self.fixture(np.diag([1e-4,4e-4]),[1e5,-5e4,2e4],26100,1849.32420089)
        close(h@self.raw,31100)
        close(specific([100*np.sqrt(252)*.01]),[1e-4])
    def test_woodbury_rank(self):
        r=np.random.default_rng(2026)
        X=r.normal(size=(23,4));X[:,2]=X[:,0];X[:,3]=0
        B=r.normal(size=(23,5));d=np.arange(1.,24.)
        for F in [np.ones((4,4)),np.zeros((4,4)),np.eye(4)]:
            a=System(X,d,F)
            close(a.solve(B),np.linalg.solve(np.diag(d)+X@F@X.T,B),atol=1e-11)
            close(a.solve(B[:,1]),a.solve(B)[:,1],atol=1e-11)
            close(a.solve(np.zeros(len(X))),0.)
            close(System(X[::-1],d[::-1],F).solve(B[::-1])[::-1],a.solve(B),atol=1e-11)
        with self.assertRaises(ValueError):root(np.diag([1.,-1.]))
        with self.assertRaises(ValueError):System(X,-d,np.eye(4))
    def test_orientation(self):
        cv=pd.DataFrame(dict(Factor1=['b','a','b'],Factor2=['a','a','b'],VarCovar=[.2,2,1],DataDate=1))
        close(matrix(cv,['b','a'])[0],[[1,.2],[.2,2]])
        close(diagonal(cv,1,['a']),.0002)
        mirror=cv.rename(columns={'Factor1':'Factor2','Factor2':'Factor1'}).iloc[::-1]
        close(matrix(mirror,['a','b'])[0],[[2,.2],[.2,1]])
        for bad in [cv.iloc[1:],pd.concat([cv,mirror]),pd.concat([cv.iloc[:2],mirror.iloc[2:]])]:
            with self.assertRaises(ValueError):matrix(bad,['a','b'])
    def test_turnover_across_year(self):
        # Labels deliberately reordered across consecutive calendar years.
        dates=[20061229,20070103]
        ids=np.array(['B','A'])
        old=np.array([[-50.],[100.]])
        _,_,tr,_=rebalance(np.zeros_like(old),np.zeros(2),old,np.ones_like(old,bool))
        close(abs(tr).sum(),150)
        joint,prior,mark,orders,_=align(ids,old,np.array([-.1,.1]),np.array(['C','A']),np.array([[30.],[-20.]]))
        d,h,tr,_=rebalance(prior,mark,orders,np.ones_like(prior,bool))
        close(d[:,0],[110,-45,0]);close(abs(tr).sum(),205)
        close(abs(h-prior).sum(),200);close(cost(205,5),.1025)
        close(abs(h).sum(),50)
        assert int(read('calendar').set_index('date').loc[dates[0],'realized'])==dates[1]
    def test_pending(self):
        old=np.array([[10.],[20.]])
        drift,h,tr,wait=rebalance(old,np.array([10.,np.nan]),np.zeros_like(old),np.array([[False],[True]]))
        close(h.ravel(),[110,0]);close(wait.ravel(),[-110,0]);close(abs(tr).sum(),20)
        d,h,t,p=rebalance(h,np.array([.1,0.]),np.zeros_like(old),np.ones_like(old,bool))
        close(abs(t).sum(),121);close(p,0)
        self.assertFalse(masks(np.array([[10,10,np.nan]]))['quoted'][0])
    def test_costs(self):
        q=np.array([150,205,50.])
        gross=1.
        net=gross-np.array([cost(q,k).sum() for k in SPEC['cost_bp']])
        self.assertEqual(net[0],gross);self.assertTrue((np.diff(net)<=0).all())
        close(cost(q,1e4*gross/q.sum()).sum(),gross)
    def test_universe_and_alignment(self):
        d=pd.DataFrame(dict(ID=['a','b','c'],IssuerMarketCap=[1e9,1e9+1,np.nan],DataDate=1))
        assert list(universe(d).ID)==['b']
        assert list(universe(d.assign(IssuerMarketCap=[2e9,0,0])).ID)==['a']
        with self.assertRaises(ValueError):universe(pd.concat([d,d]))
        r,g,y,q=project(np.ones((3,2)),[-.3,.9,.1],True)
        close(r,[-.25,.25,.1]);close(y.sum(),0,atol=1e-14);self.assertEqual(q['rank'],1)
    def test_boundary(self):
        with tempfile.TemporaryDirectory(dir=directory(WORK/'tmp')) as tmp:
            a=Path(tmp);v=a/'second';v.mkdir()
            target(v/'ok',v)
            for p in [v/'..'/'x',a/'other',a/'SECOND_old'/'file']:
                with self.assertRaises(ValueError):target(p,v)
            if os.name=='nt':target(Path(str(v).upper())/'okay',v)
            alias=v/'alias'
            try:alias.symlink_to(a,target_is_directory=True)
            except OSError:
                # Simulate a reparse flag when symlinks require elevated Windows rights.
                from unittest.mock import patch
                with patch('src.paths.linked',side_effect=lambda p:p==alias):
                    with self.assertRaises(ValueError):target(alias/'escape',v)
            else:
                with self.assertRaises(ValueError):target(alias/'escape',v)
    def test_fitted_transform(self):
        rg=np.random.default_rng(10);z=rg.normal(size=(200,9));z[:,1]=0;z[0,0]=np.nan
        s=Nonlinear(('Spline',6,1)).fit(z,rg.normal(size=200))
        mean=s.scaler.mean_.copy()
        s.predict(z*1e3);close(s.scaler.mean_,mean)
        close(s.median,np.nanmedian(z,axis=0));self.assertNotIn(1,s.maps)
    def test_timing(self):
        rg=np.random.default_rng(2026)
        x=rg.normal(size=(20,2));Z=rg.normal(size=20)
        v=read('runs').query("run=='A'")
        info=dict(X=x,d=np.ones(20),C=np.eye(2),pred={v.model.iloc[0]:Z},lag=np.ones((20,3)),desc=v)
        copy=dict(**info,Ret=rg.normal(size=20),Y=Z[::-1],future=np.ones(20))
        def know(d):return form(**{k:d[k] for k in info})[0]
        h=know(copy);copy.update(Ret=-copy['Ret'],Y=-Z,future=np.zeros(20))
        close(know(copy),h)
        self.assertFalse(np.array_equal(rebalance(h,Z,h,True)[2],rebalance(h,-Z,h,True)[2]))
    def test_circular(self):
        x=np.arange(26.).reshape(13,2);L=5
        starts=np.random.default_rng(2026).integers(0,13,(100,3))
        indices=((starts[:,:,None]+np.arange(L))%13).reshape(100,-1)[:,:13]
        close(boot_sums(x,L,100),x[indices].sum(1))
        close(boot_sums(x,L,100),boot_sums(x,L,100))
        close(hac(x[:,0]-x[:,0]),0)
class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.b=pd.read_parquet(RES/'daily.parquet')
    def test_folds(self):
        c=read('calendar');f=read('folds')
        self.assertTrue(c.realized.iloc[-1]!=c.realized.iloc[-1])
        self.assertEqual(len(c),2015)
        for r in f.itertuples():
            label=c['fold'+str(r.fold)]
            self.assertLess(c[label=='fit'].realized.max(),r.first)
            self.assertLess(c[label=='validate'].realized.max(),20060103)
            self.assertEqual(c[label=='purge'].date.item(),r.purge)
        self.assertEqual(c[c.role=='fit'].realized.max(),20051230)
    def test_grid(self):
        cv=read('validation');choice=load(RES/'selection.json')
        group=cv.groupby('model')
        assert len(group)==66 and group.date.nunique().eq(251).all()
        loss=group.mse.mean().drop(0)
        assert choice['selected']==GRID[loss.idxmin()][0]
        assert choice['baseline']==GRID[loss.loc[1:28].idxmin()][0]
        assert read('fits').rows.tolist().count(1221061)==4
        assert cv[cv.family=='Elastic'].iterations.max()<5000
    def test_intervals(self):
        b=read('intervals');m=load(RES/'selection.json')['baseline']
        for key in ('gain_delta','dic'):
            close(b[(b.run==m)&(b.metric==key)][['estimate','low','high']],0)
        assert b[b.metric=='mean_delta_clip'].query("run=='A'").high.eq(0).all()
        assert set(b.block)=={5,10,20}
    def test_risk_and_keys(self):
        c=read('coverage')
        assert len(c)==2015 and c.rows.sum()==23926281 and c.eligible.sum()==5050705
        assert c.core_pairs.eq(2145).all() and c.min_eig.min()>0
        assert c.orth.max()<1e-10 and c.pinv.max()<1e-9
        b=self.b.dropna(subset=['risk'])
        close(b.risk**2,b.specific_var+b.factor_var,atol=1e-6)
        close(b.factor_var,b.style_var+b.industry_var,atol=1e-5)
        close(b['clip'],b.style_pnl+b.industry_pnl+b.residual_pnl,atol=1e-5)
        assert b.solve_error.max()<1e-9 and b.balance.max()<1e-5
        for w,g in b.groupby('window'):
            ref=g[g.run=='A']
            for key in ['CD252','CF1','CF252']:
                close(g[g.run==key][['gross','clip','raw','Q']],ref[['gross','clip','raw','Q']],atol=1e-5)
            for key in ['MD252','MF1','MF252','MMain','MGF1','MGF252']:close(g[g.run==key].gross,ref.gross)
    def test_trade_ledgers(self):
        for (w,k),g in self.b.groupby(['window','run']):
            assert g.date.is_unique and len(g)==(251 if w=='primary' else 1259)
            close(g.Q,g.buys-g.sells,atol=1e-5)
            close(g.net,g.long+g.short,atol=1e-5)
            close(g.gross,g.long-g.short,atol=1e-5)
            close(g.raw-g['clip'],g['tail'],atol=1e-5)
            close(g.borrow50,-g.short*.005/252)
            close(g.net5,g['clip']-.0005*g.Q,atol=1e-5)
            assert not g.opening.iloc[1:].any() and not g.terminal.iloc[:-1].any()
            for name in ['raw','clip','clip20','net5','eventcap']:
                c=g[name].to_numpy().cumsum()
                close(c,g['cumulative_'+name],atol=1e-5)
                close(c-np.maximum.accumulate(np.r_[0,c])[1:],g['drawdown_'+name],atol=1e-5)
    def test_cost_table(self):
        c=pd.read_parquet(RES/'costs.parquet')
        close(c.pre-c.fees-c.borrow,c.net,atol=1e-5)
        close(c.fees,c.traded*c.fee_bp*1e-4,atol=1e-5)
        close(c.break_even,cost_ratio(c.pre-c.borrow,c.traded))
        for p in PERIODS:
            g=segment(self.b,p).groupby('run')
            subset=c[c.period==p]
            for col in ['clip','raw','clip20','eventcap']:
                s=subset[subset.payoff==col]
                close(s.pre,s.run.map(g[col].sum()))
            for field in ['Q','Q0','Qcap']:
                s=subset[subset.trade==field]
                close(s.traded,s.run.map(g[field].sum())+s.liquidate*s.run.map(g.terminal.sum()))
            close(subset.borrow,subset.run.map(-g.short.sum())*subset.borrow_bp/1e4/252)
    def test_event(self):
        b=self.b
        day=b[(b.window=='extended')&(b.date==20070619)].set_index('run')
        close(day.at['A','event_holding'],129109.82939,rtol=1e-8)
        close(day.at['Edaily','event_holding'],0)
        close(day.at['A','tail'],270969216.99,atol=.01)
        g=b[(b.run=='A')&(b.window=='extended')]
        close(g.eventcap.sum(),73587620.92,atol=.01)
        close(g.leave_day.sum(),g.raw.sum()-day.at['A','raw'])
    def test_ablation(self):
        a=read('ablation')
        assert a.date.max()==20051229 and len(a)==251*9*4
        v=a.merge(read('validation'),on=['date','model','fold','family'],validate='m:1')
        assert len(v)==len(a)
        close(v.original,v.mse,rtol=1e-8,atol=1e-12)
    def test_factor_ledger(self):
        fac=pd.read_parquet(RES/'attribution.parquet')
        keys=['window','date','run']
        x=fac.groupby(keys)[['profit','variance','volatility','pct']].sum()
        y=self.b.set_index(keys).loc[x.index]
        close(x.profit,y.style_pnl+y.industry_pnl,atol=1e-5)
        close(x.variance,y.factor_var,atol=1e-5)
        close(x.volatility,y.factor_var/y.risk,atol=1e-6)
        close(x.pct,100-y.share,atol=1e-7)
        assert fac.groupby(keys).size().eq(65).all()
    def test_forecast_pairing(self):
        d=read('forecasts')
        groups=d.groupby(['window','date'])
        assert groups.n.nunique().eq(1).all() and groups.family.nunique().eq(4).all()
        assert len(groups)==1510 and not d.duplicated(['window','date','family']).any()
        for p in PERIODS[:3]:
            g=segment(d,p)
            a=g[g.family==load(RES/'selection.json')['baseline']]
            r=read('intervals')
            y=r[(r.period==p)&(r.run==a.family.iloc[0])&(r.metric=='gain')&(r.block==10)].iloc[0]
            close(y.estimate,100*(1-a.mse.sum()/a.zero.sum()))
    def test_ledger_delay(self):
        for w in ['primary','extended']:
            g=self.b[(self.b.window==w)&(self.b.run=='Delay')]
            assert g.iloc[0].gross==0 and g.iloc[1].gross>0
            assert (g.incomplete==(g.unpriced>0)).all()
            assert g.loc[g.unpriced>0,'incomplete'].any()
            for k in ['Blocked','Dual']:
                st=self.b[(self.b.window==w)&(self.b.run==k)]
                assert st.blocked_entries.sum()>0 and st.waiting_sell.min()<0
def cost_ratio(a,q):return 1e4*a/q.replace(0,np.nan)
