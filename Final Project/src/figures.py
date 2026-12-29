"""Vector figures from ledger rows, without restricted security observations."""
from .statistics import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as md
from matplotlib.ticker import MaxNLocator,FormatStrFormatter
ink='#142f4b';teal='#007a75';rust='#b14825';grey='#687787'
colors=[ink,rust,teal,grey]
def defaults():
    plt.rcParams.update({'font.size':9,'axes.titlesize':9.4,'axes.titleweight':'bold','axes.titlelocation':'left',
        'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#afb8bd','axes.linewidth':.65,
        'axes.labelcolor':ink,'text.color':ink,'xtick.color':ink,'ytick.color':ink,'legend.frameon':False,
        'legend.fontsize':8,'axes.grid':True,'grid.color':'#dce4e7','grid.linewidth':.48,'axes.axisbelow':True,
        'pdf.fonttype':42,'axes.formatter.useoffset':False,'lines.linewidth':1.1,'savefig.pad_inches':.03})
def finish(fig,name,folder=PAPER):
    fig.savefig(target(folder/(name+'.pdf')),bbox_inches='tight',metadata={'CreationDate':None})
    plt.close(fig)
def dates(g):return pd.to_datetime(g.date.astype(str))
def timeline(ax,short=False):
    ax.xaxis.set_major_locator(md.MonthLocator(bymonth=[1,3,5,7,9,11]) if short else md.YearLocator())
    ax.xaxis.set_major_formatter(md.DateFormatter('%b' if short else '%Y'))
    ax.margins(x=.015)
    dates_in_view=md.num2date(ax.dataLim.intervalx)
    ax.set_xlim(pd.Timestamp(dates_in_view[0].year,1,1),pd.Timestamp(dates_in_view[1].year,12,31))
def plots(b):
    defaults()
    for j,p in enumerate(PERIODS[:2]):
        g=segment(b[b.run=='Main'],p)
        t=dates(g)
        fig,axes=plt.subplots(4,2,figsize=(7.15,6.45),sharex=True,layout='constrained')
        for ax,(k,title,scale) in zip(axes.flat,[
            ('long','Long value  /  $m',1e6),('short','Signed short value  /  $m',1e6),
            ('cumulative_clip','Cumulative capped profit  /  $m',1e6),('cumulative_raw','Cumulative raw profit  /  $m',1e6),
            ('risk','Daily forecast risk  /  $k',1e3),('share','Specific variance  /  %',1),
            ('drawdown_clip','Capped drawdown  /  $m',1e6),('rolling_clip','63-session dispersion  /  risk',1)]):
            ax.set_title(title)
            if k=='drawdown_clip':ax.fill_between(t,g[k]/scale,0,color='#f4ddd2')
            if k=='rolling_clip':ax.axhline(1,color=grey,ls='--')
            ax.plot(t,g[k]/scale,color=rust if k in ['cumulative_raw','drawdown_clip'] else teal if k=='cumulative_clip' else ink,lw=.95)
            ax.yaxis.set_major_locator(MaxNLocator(4))
            if k=='share':ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
            timeline(ax,j==0)
        finish(fig,p)
    fig,axs=plt.subplots(1,3,figsize=(7.1,1.95),layout='constrained',sharey=True)
    e=read('effects').query("window=='primary'")
    rank=read('importance').query("family=='Spline'").set_index('signal').loss_increase_pp.nlargest(3)
    slopes=load(RES/'primary_Elastic.json')['coefficients']
    for ax,sig in zip(axs,rank.index):
        ax.set_title(f'{sig}  ({slopes[sig]*1e4:+.2f} bp)')
        for key,col,ls in [('Spline',teal,'-'),('Elastic',ink,'--'),('Boost',rust,':')]:
            v=e[(e.family==key)&(e.signal==sig)]
            ax.plot(v.q*100,v.effect_bp,color=col,ls=ls,label=key,lw=1.6)
        ax.set_xticks([5,25,50,75,95])
    axs[0].set_ylabel('Forecast (bp)')
    axs[-1].legend(loc='best',fontsize=7)
    finish(fig,'effects')
    fig,axs=plt.subplots(1,2,figsize=(7.15,2.22),layout='constrained')
    u=read('units')
    for i,ax in enumerate(axs):
        for k,c,ls in [('D',ink,'-'),('F',rust,'--')]:
            name=k+('252' if i else '1')
            g=u[u.risk==name]
            ax.plot(dates(g),g.ratio,color=c,ls=ls,label=name,lw=.94)
        timeline(ax)
        if i:ax.axhline(1,color=grey,ls=':')
        ax.set_title(['Handout scale','Divided by 252'][i])
        ax.tick_params(axis='x',labelsize=7.8)
        ax.legend(ncol=2)
    finish(fig,'units')
    fig,axs=plt.subplots(1,2,figsize=(7.1,2.38),layout='constrained')
    fac=read('factor_summary')
    for ax,key in zip(axs,['Main','DF252']):
        g=fac[(fac.period=='Extended')&(fac.run==key)].nlargest(6,'abs_mean').iloc[::-1]
        ax.barh(g.factor,g.abs_mean,color=ink if key=='Main' else teal,height=.57)
        ax.set_title(key+'   /   absolute exposure per $1m')
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.tick_params(axis='y',labelsize=8)
    finish(fig,'factor')
    # This retrospective figure uses the same paired comparisons as the tables.
    fig,(left,right)=plt.subplots(1,2,figsize=(7.15,1.85),layout='constrained')
    row=read('fee_comparison').set_index('period').loc['Extended']
    fees=np.linspace(0,6,181)
    delta=(row.delta_pre_usd+fees*row.saved_traded_usd/10000)/1e6
    left.axhline(0,color=grey,lw=.85)
    left.plot(fees,delta,color=teal,lw=1.8)
    left.set(xlim=(0,6),ylim=(-3.8,4),xticks=range(7),yticks=[-3,0,3])
    for x in [2,row.cross_bp,5]:
        y=(row.delta_pre_usd+x*row.saved_traded_usd/10000)/1e6
        left.scatter(x,y,color=ink if y<0 else rust if x==row.cross_bp else teal,s=15,zorder=4)
    left.annotate(f'Tie at {row.cross_bp:.3f} bp',(row.cross_bp,0),xytext=(.15,2.25),
                  arrowprops=dict(arrowstyle='->',color=grey),fontsize=8)
    left.text(3.15,-2.6,'Common fee (bp)',fontsize=8,color=grey)
    left.set_title('Extended   /   spline less Elastic Net ($m)')
    for key,label,c,ls in [('Main','Spline',teal,'-'),('A','Elastic Net',ink,'--')]:
        g=segment(b[b.run==key],'Extended')
        right.plot(dates(g),g.cumulative_net5/1e6,color=c,ls=ls,lw=1.1,label=label)
    right.axhline(0,color=grey,lw=.75)
    right.set_title('Cumulative profit at 5 bp ($m)')
    right.legend(loc='upper left',fontsize=7)
    timeline(right)
    right.set_xlim(pd.Timestamp('2006-01-01'),pd.Timestamp('2010-12-31'))
    finish(fig,'costs')
    fig,axs=plt.subplots(1,2,figsize=(7.15,2.24),layout='constrained')
    v=read('benchmarks')
    for i,ax in enumerate(axs):
        for key,c,ls in [('dense',rust,':'),('single',ink,'-'),('plain',teal,'--')] if not i else [('four_repeated',rust,'--'),('four_batch',ink,'-'),('four_cached',teal,':')]:
            z=v[(v.method==key)&(~v.full)&(v.risk==('F1' if i else 'D1'))].groupby('n').ms.median()
            ax.plot(z.index,z.values,ls=ls,color=c,label=key.replace('_',' '),marker='o',ms=3.5)
        ax.set_yscale('log');ax.set_xticks([256,768,1280]);ax.legend(loc='best')
        ax.set_title(['One forecast, D1  /  ms','Four forecasts, F1  /  ms'][i])
    finish(fig,'solves')
