"""Retrospective matched comparisons. No forecasts, trades or selection are changed."""
import numpy as np
import pandas as pd
from .paths import RES, read, csv
from .statistics import PERIODS, segment, boot_sums

FEES = (0, 1, 2, 5, 10, 20)
RUNS = ('A', 'Main')

def ratio(a, b):
    return a / b if b != 0 else np.nan

def fee_profile(pa, pm, qa, qm):
    """Dollars in. Signed difference is Main less A. A fee is in bp per traded dollar."""
    if not np.isfinite([pa, pm, qa, qm]).all() or min(qa, qm) < 0:
        raise ValueError('Expected finite dollars and nonnegative traded amounts')
    dp, dq = pm - pa, qa - qm
    cross = ratio(-10000 * dp, dq)
    if dq == 0:
        status = 'identical' if dp == 0 else 'parallel'
        higher = 'both' if dp == 0 else ('Main' if dp > 0 else 'A')
    else:
        status = 'negative' if cross < 0 else ('zero' if cross == 0 else 'positive')
        higher = 'Main' if dq > 0 else 'A'
    return dict(A_pre_usd=pa, Main_pre_usd=pm, A_traded_usd=qa, Main_traded_usd=qm,
                delta_pre_usd=dp, saved_traded_usd=dq, saved_fee5_usd=dq * .0005,
                cross_bp=cross, intersection=status, higher_at_large_fee=higher,
                A_be_bp=ratio(10000 * pa, qa), Main_be_bp=ratio(10000 * pm, qm))

def paired(ledger, calendar):
    """Enforce a complete (window, date) bijection against eligible decision dates."""
    keys = ['window', 'date']
    fields = ['clip', 'Q', 'net5', 'opening', 'raw', 'eventcap']
    data = ledger.loc[ledger.run.isin(RUNS), keys + ['run'] + fields]
    if data.isna().any().any() or not np.isfinite(data[fields]).all().all() or data.Q.lt(0).any():
        raise ValueError('Invalid ledger value')
    left, right = [data[data.run == k].drop(columns='run') for k in RUNS]
    both = left.merge(right, how='outer', on=keys, validate='1:1', suffixes=('_A','_Main'),
                      indicator=True).sort_values(keys)
    if not both._merge.eq('both').all():
        raise ValueError('Incomplete pairing')
    days = calendar.loc[calendar.role == 'test', 'date'].sort_values().to_numpy()
    expected = {'primary':days[days // 10000 == 2006], 'extended':days}
    if set(both.window) != set(expected):
        raise ValueError('Missing or unexpected window')
    for w, g in both.groupby('window'):
        if not np.array_equal(g.date, expected[w]):
            raise ValueError('Date missing or outside evaluation window')
        for k in RUNS:
            if not np.array_equal(g['opening_'+k], np.r_[g['Q_'+k].iloc[0], np.zeros(len(g)-1)]):
                raise ValueError('Entry must occur once per book')
    return both.drop(columns='_merge')

def analyze(ledger, calendar, intervals):
    """Return three samples, five continuing years, direct fee paths' endpoints and event bridge."""
    pairs = paired(ledger, calendar)
    periods, years, grid, events = [], [], [], []
    for p in PERIODS:
        g = segment(pairs, p)
        def arr(field):
            return [g[field+'_'+k].to_numpy() for k in RUNS]
        a, m = arr('clip')
        qa, qm = arr('Q')
        row = dict(period=p, fit=g.window.iloc[0], first_yyyymmdd=g.date.iloc[0],
                   last_yyyymmdd=g.date.iloc[-1], days=len(g),
                   **fee_profile(a.sum(), m.sum(), qa.sum(), qm.sum()))
        for c in FEES:
            net_a = a - qa * c / 10000
            net_m = m - qm * c / 10000
            direct = net_m.cumsum() - net_a.cumsum()
            analytic = (m-a).cumsum() + c * (qa-qm).cumsum() / 10000
            np.testing.assert_allclose(direct, analytic, rtol=1e-12, atol=1e-5)
            np.testing.assert_allclose(direct[-1], row['delta_pre_usd'] + c*row['saved_traded_usd']/10000,
                                       rtol=1e-12, atol=1e-5)
            if not p.isnumeric():
                grid.append(dict(period=p, fee_bp=c, A_net_usd=net_a.sum(), Main_net_usd=net_m.sum(),
                                 delta_usd=direct[-1], max_path_error_usd=np.abs(direct-analytic).max()))
            if c == 2:
                row.update(delta2_usd=direct[-1])
            if c == 5:
                np.testing.assert_allclose([net_a,net_m], arr('net5'), rtol=1e-12, atol=1e-7)
                diff = net_m - net_a
                row.update(A_net5_usd=net_a.sum(), Main_net5_usd=net_m.sum(), delta5_usd=diff.sum())
        if p.isnumeric():
            years.append(row)
            continue
        row.update(mean5_usd_day=diff.mean())
        for L in (5,10,20):
            values = boot_sums(diff[:,None], L, draws=20000, seed=2026)[:,0] / len(diff)
            lo, hi = np.percentile(values, [2.5,97.5])
            r = intervals.loc[(intervals.period==p) & (intervals.run=='Main') &
                              (intervals.metric=='mean_delta_net5') & (intervals.block==L)]
            np.testing.assert_allclose(r[['estimate','low','high']].to_numpy(), [[diff.mean(),lo,hi]],
                                       rtol=1e-11, atol=1e-7)
            row[f'low{L}_usd_day'], row[f'high{L}_usd_day'] = lo, hi
        periods.append(row)
        if p == 'Extended':
            for k in RUNS:
                raw, single, cap = (g[col+'_'+k].sum() for col in ('raw','eventcap','clip'))
                events.append(dict(run=k, raw_usd=raw, eventcap_usd=single, capped_usd=cap,
                                   event_usd=raw-single, other_usd=single-cap,
                                   event_pct=ratio(100*(raw-single),raw-cap)))
    yr = pd.DataFrame(years)
    ext = next(x for x in periods if x['period']=='Extended')
    yr['share_delta5_pct'] = [ratio(100*x,ext['delta5_usd']) for x in yr.delta5_usd]
    return (pd.DataFrame(periods),yr,pd.DataFrame(grid),pd.DataFrame(events))

def comparisons(ledger):
    return analyze(ledger,read('calendar'),read('intervals'))

def generate():
    frames = comparisons(pd.read_parquet(RES/'daily.parquet'))
    for name, frame in zip(('fee_comparison','fee_years','fee_grid','event_bridge'),frames):
        csv(name,frame)
