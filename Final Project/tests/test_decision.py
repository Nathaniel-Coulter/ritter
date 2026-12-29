"""Independent unit, boundary and real-ledger checks for the retrospective comparisons."""
import unittest
import numpy as np
import pandas as pd
from numpy.testing import assert_allclose as close
from src.decision import fee_profile, ratio, paired, comparisons, FEES
from src.paths import RES, read, load

class Profiles(unittest.TestCase):
    def test_parallel_identical_and_zero_trade(self):
        self.assertEqual(fee_profile(1,1,0,0)['intersection'],'identical')
        for q in [0,10]:
            v=fee_profile(2,1,q,q)
            self.assertTrue(np.isnan(v['cross_bp']))
            self.assertEqual(v['intersection'],'parallel')
            self.assertEqual(v['higher_at_large_fee'],'A')
        v=fee_profile(0,5,0,10000)
        self.assertTrue(np.isnan(v['A_be_bp']) and np.isnan(ratio(2,0)))
        self.assertEqual(v['Main_be_bp'],5)
        self.assertEqual(v['cross_bp'],5)

    def test_both_fee_directions(self):
        for args,winner in [((4,2,20000,10000),'Main'),((2,4,10000,20000),'A')]:
            v=fee_profile(*args)
            self.assertEqual(v['cross_bp'],2)
            self.assertEqual(v['higher_at_large_fee'],winner)
            self.assertEqual(v['intersection'],'positive')
            close(v['delta_pre_usd']+v['saved_fee5_usd'],3 if winner=='Main' else -3)
        self.assertEqual(fee_profile(1,2,10000,0)['intersection'],'negative')
        self.assertEqual(fee_profile(1,1,0,10000)['intersection'],'zero')
        self.assertLess(fee_profile(-1,2,10000,20000)['A_be_bp'],0)

    def test_input_domain(self):
        for args in [(1,2,-1,0),(np.nan,1,2,3),(1,2,np.inf,3)]:
            with self.assertRaises(ValueError): fee_profile(*args)

class DecisionLedger(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cal=read('calendar')
        b=pd.read_parquet(RES/'daily.parquet')
        cls.b=b[b.run.isin(['Main','A'])].copy()
        cls.ext=cls.b[cls.b.window=='extended']
        cls.p,cls.y,cls.grid,cls.events=comparisons(cls.b)
        cls.e=cls.p.set_index('period').loc['Extended']

    def test_pairing_is_strict_and_order_free(self):
        b=self.b
        a=paired(b,self.cal)
        pd.testing.assert_frame_equal(a.reset_index(drop=True),paired(b.sample(frac=1,random_state=2),self.cal).reset_index(drop=True))
        self.assertEqual(len(a),1510)
        for bad in [pd.concat([b,b.iloc[:1]]),b.iloc[1:],b[b.date!=20070103],b.assign(Q=np.nan)]:
            with self.assertRaises(ValueError):paired(bad,self.cal)

    def test_selection_and_validation_edge(self):
        choice=load(RES/'selection.json')
        self.assertEqual(choice['settings'][choice['selected']],"('Spline', 6, 1)")
        w=read('grid').groupby('family').gain.max()
        close(w.Spline-w.Elastic,.0015148706058565,atol=1e-12)
        v=read('forecast_summary').pivot(index='period',columns='family',values='mse')
        self.assertTrue((v.loc[['Primary','Extended'],'Spline']>v.loc[['Primary','Extended'],'Elastic']).all())

    def test_rates_and_units(self):
        v=self.e
        close([v.cross_bp,v.A_be_bp,v.Main_be_bp],[2.81500365,5.56797026,5.87010674],rtol=0,atol=1e-7)
        close(v.saved_fee5_usd,v.saved_traded_usd/2000,atol=1e-7)
        self.assertTrue(v.delta2_usd<0<v.delta5_usd)
        first=self.p.iloc[0]
        self.assertTrue(first.cross_bp<0 and first.delta_pre_usd>0 and first.saved_traded_usd>0)
        self.assertTrue(first.A_net5_usd<first.Main_net5_usd<0)

    def test_paths_using_signed_orders(self):
        for i,r in enumerate(self.p.itertuples()):
            z=self.b[(self.b.window==r.fit)&self.b.date.between(r.first_yyyymmdd,r.last_yyyymmdd)]
            self.assertEqual(len(z),2*r.days)
            grid=self.grid[self.grid.period==r.period]
            self.assertEqual(tuple(grid.fee_bp),FEES)
            for t in grid.itertuples():
                net=(z['clip']-(z.buys-z.sells)*t.fee_bp*.0001).groupby(z.run).sum()
                close([t.A_net_usd,t.Main_net_usd,t.delta_usd],[net.A,net.Main,net.Main-net.A],rtol=1e-12,atol=1e-5)
                self.assertLess(t.max_path_error_usd,1e-5)

    def test_continuity_and_annual_contributions(self):
        b=self.ext
        x=b.pivot(index='date',columns='run',values='net5').sort_index()
        annual=(x.Main-x.A).groupby(x.index//10000).sum()
        close(annual,self.y.delta5_usd,rtol=0,atol=1e-6)
        self.assertTrue((annual.loc[2008:]<0).all())
        self.assertGreater(abs(annual.loc[2006]-self.p.delta5_usd.iloc[0]),1e5)
        close(100*annual.loc[2006]/annual.sum(),self.y.share_delta5_pct.iloc[0])
        close(self.y.share_delta5_pct.sum(),100)
        for k in ['A','Main']:
            g=b[b.run==k].set_index('date').sort_index()
            end=g.loc[20061229]
            start=g.loc[20070103]
            self.assertEqual(end.realized,20070103)
            self.assertTrue(start.opening==0 and not start.opening_order and start.Q==start.recurring)
            close(start.cumulative_net5-end.cumulative_net5,start.net5)
            close(g.iloc[-1].cumulative_net5-end.cumulative_net5,self.p.iloc[2][k+'_net5_usd'],atol=1e-5)
        fake=b.copy()
        fake.loc[fake.date==20070103,'opening']=1
        with self.assertRaises(ValueError):paired(pd.concat([self.b[self.b.window=='primary'],fake]),self.cal)

    def test_interval_explicit_date_resampling(self):
        x=self.ext.pivot(index='date',columns='run',values='net5').sort_index()
        d=(x.Main-x.A).to_numpy()
        n=len(d)
        # Materialize actual wrapped dates in small batches, independent of the prefix-sum code.
        for length in (5,10,20):
            rng=np.random.default_rng(2026)
            starts=rng.integers(0,n,(20000,(n+length-1)//length))
            chunks=[]
            for chunk in np.split(starts,100):
                ix=(chunk[:,:,None]+np.arange(length)).reshape(len(chunk),-1)[:,:n]%n
                chunks.append(d[ix].mean(axis=1))
            limits=np.percentile(np.concatenate(chunks),[2.5,97.5])
            close(limits,[self.e[f'low{length}_usd_day'],self.e[f'high{length}_usd_day']],rtol=0,atol=1e-7)
            self.assertTrue(limits[0]<0<limits[1])
        close(d.mean(),self.e.mean5_usd_day,rtol=0,atol=1e-8)

    def test_single_event_for_each_fit(self):
        for t in self.events.itertuples():
            z=self.ext[self.ext.run==t.run]
            day=z[z.date==20070619].iloc[0]
            rest=z[z.date!=20070619]
            close(rest.raw,rest.eventcap,atol=1e-7)
            ret=load(RES/'event_diagnostic.json')['max_ret']
            delta=day.event_holding*(ret-.25)
            close(delta,t.event_usd,rtol=1e-12,atol=1e-5)
            close(100*delta/z['tail'].sum(),t.event_pct,rtol=0,atol=1e-8)
            close(t.capped_usd+t.other_usd+t.event_usd,t.raw_usd,rtol=0,atol=1e-6)

    def test_tables_reconstruct(self):
        for frame,name in zip((self.p,self.y,self.grid,self.events),('fee_comparison','fee_years','fee_grid','event_bridge')):
            pd.testing.assert_frame_equal(frame,read(name).astype(frame.dtypes),check_exact=False,rtol=1e-11,atol=1e-7)
