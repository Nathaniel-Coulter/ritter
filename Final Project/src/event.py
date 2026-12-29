"""Verify unmodified observations and adjacent sessions through the supplied loader."""
from .prep import *
def probe(data):
    path=data/'load_parquet_data.py'
    assert sha(path)==load(ROOT/'inputs.json')[path.name] and not linked(path)
    spec=importlib.util.spec_from_file_location('course',path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.DATA_DIRECTORY==data and Path(m.__file__)==path
    daily=m.load_stock_frames([2007])
    pf=pq.ParquetFile(data/'pandas-frames.2007.parquet')
    dates=sorted(daily)
    day='20070619'
    for t in [dates[0],dates[35],day,'20070620',dates[-1]]:
        pd.testing.assert_frame_equal(daily[t],pf.read_row_group(dates.index(t)).to_pandas(),check_exact=True)
    f=universe(daily[day])
    key=f.Ret.idxmax()
    neighbor=pd.concat([daily[t].loc[daily[t].ID==key] for t in dates])
    assert not neighbor.DataDate.duplicated().any()
    neighbor.to_csv(target(WORK/'event_history.csv'),index=False)
    chosen=neighbor.loc[neighbor.DataDate.between(20070612,20070627)]
    print(chosen[['DataDate','Ret','DailyVolume','CompositeVolume','BidAskSpread','IssuerMarketCap']].to_string(index=False))
    save(AUDIT/'event_source.json',dict(unique=len(neighbor),first=neighbor.DataDate.min(),last=neighbor.DataDate.max(),
             max_ret=f.Ret.max(),zero_returns=(neighbor.Ret==0).sum(),fields=list(f),lag_zero=chosen.loc[chosen.DataDate==20070618,'DailyVolume'].item()==0))
    check=load(AUDIT/'event_source.json')
    save(RES/'event_diagnostic.json',{k:check[k] for k in ['unique','zero_returns','max_ret','lag_zero']})
    return chosen
