"""Render a short, executable tour from the regenerated ledgers in a clean kernel."""
import json,os,sys,tempfile,asyncio
from traitlets.config import Config
from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient
from .paths import ROOT,target

def build_notebook(work):
    if sys.platform=='win32':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    cfg=Config()
    cfg.KernelManager.transport_encryption='auto'
    intro=nb.v4.new_markdown_cell
    cell=nb.v4.new_code_cell
    doc=nb.v4.new_notebook(cells=[
        intro("# Residual forecasts and portfolio implementation\nNathaniel Coulter  \nThis companion recomputes checks from the date ledgers. Use the runner for fitting from authorized inputs. Amounts are dollars. This retrospective study keeps the historical choice fixed. Elastic Net is A and the additive cubic spline is Main. The evaluation dates were already examined."),
        cell("""from src.statistics import *
from src.models import select
pd.set_option('display.max_columns',14)
b=pd.read_parquet(RES/'daily.parquet')
s=read('scorecard')
forecast=read('forecasts')
chosen=load(RES/'selection.json')['selected']
def show(data):
    print(data.to_string(index=False,float_format=lambda x: format(x,',.2f') if abs(x)>=1000 else format(x,'.6g')))
print('Selected',chosen,'| date portfolios',len(b))"""),
        intro("## 0–1 · Eligibility and the residual projection\nThe decision date carries tomorrow's total return. Cap eligibility and signal construction use information at the decision."),
        cell("""c=read('coverage')
show(c.groupby(c.date//10000).agg(days=('date','size'),rows=('rows','sum'),eligible=('eligible','sum'),min_rank=('rank','min'),max_projection_error=('orth','max')).reset_index())
assert c.core_pairs.eq(2145).all() and c.orth.max()<1e-10"""),
        intro("## 2 · Equal-date validation and frozen prediction\nThe purge ensures strict maturity. The two fits share evaluation dates in 2006."),
        cell("""show(read('folds'))
cv=select(read('validation'))
show(cv.drop_duplicates('family')[['family','settings','gain','ic','defined']])
assert cv.query('model!=0').iloc[0].family==chosen
winners = cv.drop_duplicates('family').set_index('family')
print('Spline gain less Elastic Net gain (validation, percentage points)',winners.loc['Spline','gain']-winners.loc['Elastic','gain'])
print('Elastic Net has lower evaluation MSE on both overlapping windows.')
quality=read('forecast_summary')
show(quality[quality.period.isin(PERIODS[:3])][['period','family','mse','gain','ic','defined']])"""),
        intro("## 3 · Checking the optimizer with correlated factor risk\nCompare the production solver with a small dense solution, then inspect the actual timed systems."),
        cell("""x=np.array([[1.,0.],[0.,1.],[1.,1.]])
v=np.array([1.,2.,3.])*1e-4
F=np.array([[1.,.5],[.5,4.]])*1e-4
a=np.array([.00022,-.00022,.00006])[:,None]
h,err,_=optimal(x,v,F,a)
np.testing.assert_allclose(h,np.linalg.solve(np.diag(v)+x@F@x.T,a)/KAPPA)
print(h.ravel(),err)
show(read('benchmarks').query('date==20040102 and n==1280')[['risk','method','q1','ms','q3','batch_error']])"""),
        intro("## 4 · Payoff and risk\nCompare clipped dollars with raw payoffs. The Additional slice continues the extended fit."),
        cell("""for p in PERIODS[:3]:
    g=segment(b[b.run=='Main'],p)
    np.testing.assert_allclose(g['clip'],g.style_pnl+g.industry_pnl+g.residual_pnl,atol=1e-5)
    np.testing.assert_allclose(g.risk**2,g.specific_var+g.factor_var)
    print(p,len(g),'days | capped, drawdown, raw (USD)',*[f'{v:,.2f}' for v in (g['clip'].sum(),drawdown(g['clip']),g.raw.sum())])
show(s[s.period.isin(PERIODS[:3]) & s.run.isin(['A','Main','DF1','DF252','GF1','GF252'])][['period','run','gross','clip','raw','rms','clip_ratio','break_even','net5']])"""),
        intro("## Research · Paired inference, anomaly and costs\nUncertainty is conditional on the fitted models. The flat fee is assessed once per dollar of the signed order's absolute value."),
        cell("""ci=read('intervals')
show(ci[(ci.block==10)&(((ci.run==chosen)&ci.metric.isin(['gain_delta','dic']))|((ci.run=='Main')&ci.metric.str.startswith('mean_delta')))][['period','metric','estimate','low','high']])
show(read('tail_summary').query("run=='A' and period=='Extended'"))
show(read('delay').iloc[:3])"""),
        intro("## Retrospective fee comparison\nMain minus A. A positive difference favors the spline. One common fee per traded dollar, using raw drift, initial entry, no liquidation and no borrow. The tie between books differs from either book's own break-even fee. Negative intersections fall outside the nonnegative fee range. The intervals concern the mean daily difference at 5 bp, conditional on both fits."),
        cell("""from src.decision import comparisons
period,year,fees,event = comparisons(b)
for frame,name in zip((period,year,fees,event),('fee_comparison','fee_years','fee_grid','event_bridge')):
    pd.testing.assert_frame_equal(frame,read(name).astype(frame.dtypes),check_exact=False,rtol=1e-11,atol=1e-7)
show(period[['period','days','delta_pre_usd','saved_traded_usd','saved_fee5_usd','cross_bp','A_be_bp','Main_be_bp']])
show(period[['period','delta2_usd','delta5_usd','mean5_usd_day','low10_usd_day','high10_usd_day']])
print('Spline less Elastic Net in USD by fee')
show(fees.pivot(index='fee_bp',columns='period',values='delta_usd').reset_index())"""),
        intro("In Primary the spline leads throughout the nonnegative fee range and still loses money at 5 bp. In Extended, lower trading offsets lower capped profit only above the crossover. The extended ten-session interval includes zero. Additional inherits the December 2006 holdings."),
        cell("""show(year[['period','A_net5_usd','Main_net5_usd','delta5_usd','share_delta5_pct']])
np.testing.assert_allclose(year.delta5_usd.iloc[1:].sum(),period.delta5_usd.iloc[2])
print('Spline total in 2009 and 2010 at 5 bp (USD)',year.Main_net5_usd.iloc[-2:].sum())
print('Difference versus Elastic Net in those years (USD)',year.delta5_usd.iloc[-2:].sum())"""),
        intro("## One payoff and three separate implementation questions\nEvent share divides the change from capping one observation by the change from capping all returns. UF1 changes covariance. GF1 then requires strictly positive finite prior-session volume. GF252 also rescales factor covariance. M rows match A's daily gross. A screen cannot guarantee execution. Stale and missing marks leave the inventory scenarios incomplete."),
        cell("""show(event)
v=s.query("period=='Extended'").set_index('run').loc[['A','Main','UF1','GF1','GF252','MMain','MGF1']]
show(v[['gross','clip','net5']].reset_index())
x=v.loc['Main']
print('Extended spline at 5 bp, separate scenarios in USD')
print('Borrow at 200 annual bp, no exit', format(x.net5-x.borrow200,',.2f'))
print('Final exit, no borrow', format(x.net5-.0005*x.terminal,',.2f'))
print('Positive same-date quotes, percent of traded dollars',x.quote_pct)""")])
    # Keep transient kernels, connection files and history outside the distribution.
    with tempfile.TemporaryDirectory(dir=work) as d:
        temp=Path(d).resolve()
        folder=temp/'kernels'/'project'
        folder.mkdir(parents=True)
        (folder/'kernel.json').write_text(json.dumps(dict(argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],
                display_name='Python',language='python',metadata={'supported_encryption':['curve']})))
        for key in ['JUPYTER_PATH','JUPYTER_RUNTIME_DIR','IPYTHONDIR','JUPYTER_CONFIG_DIR']:
            os.environ[key]=str(temp)
        NotebookClient(doc,config=cfg,kernel_name='project',timeout=120,record_timing=False,
                       resources={'metadata':{'path':str(ROOT)}}).execute()
    doc.metadata.kernelspec=dict(display_name='Python 3',language='python',name='python3')
    for c in doc.cells:
        if c.cell_type=='code':
            assert c.execution_count and all(o.output_type!='error' for o in c.outputs)
    nb.validate(doc)
    nb.write(doc,target(ROOT/'Ritter_Final_Project_V2_1.ipynb'))
