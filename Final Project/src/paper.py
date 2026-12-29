"""Generate an editable article and vector figures from the computed results."""
from .figures import *
from .typeset import *
def article(redraw=True):
    b=pd.read_parquet(RES/'daily.parquet')
    from .decision import comparisons
    fee,years,grid,event_table=comparisons(b)
    exfee=fee.set_index('period').loc['Extended']
    events=event_table.set_index('run')
    if redraw:plots(b)
    paper=[]
    def add(body,**values):
        for key,value in values.items():body=body.replace('@'+key+'@',str(value))
        assert not re.search('@[a-zA-Z]+@',body)
        paper.append(body)
    s=read('scorecard').set_index(['period','run'])
    first=PERIODS[:2];periods=PERIODS[:3]
    def g(p,k='Main'):return s.loc[p,k]
    P,E=[g(p) for p in first]
    c=read('coverage')
    opts=load(RES/'selection.json')
    main,base=opts['selected'],opts['baseline']
    cv=read('grid')
    best=cv[cv.model!=0].drop_duplicates('family')
    f=read('forecast_summary').set_index(['period','family'])
    idx=read('intervals').set_index(['period','run','metric','block'])
    def ci(p,k,metric,q=5,scale=1,L=10,point=True):
        x=idx.loc[p,k,metric,L]
        return (n(x.estimate*scale,q)+' ' if point else '')+'['+n(x.low*scale,q)+', '+n(x.high*scale,q)+']'
    def mainrow(p,k):
        r=g(p,k)
        return [p,'Elastic Net (A)' if k=='A' else 'Cubic spline (Main)',n(r.days,0),
                m(r.gross,1),m(r['clip']),m(r.raw),m(r.net5),n(r.break_even,3)]
    add(r"""\begin{document}
{\sffamily\bfseries\color{navy}\fontsize{23}{26}\selectfont
Forecasting residual returns in\\daily equity portfolios\par}
{\large Nathaniel Coulter}\par
\smallskip
\textbf{Abstract.} The additive cubic spline (Main) narrowly beat Elastic Net (A)
in validation. Elastic Net had lower evaluation error in both windows.
In 2006--10 the spline earned \$@loss@m less before costs but traded
\$@less@bn less. It led by \$@lead@m at 5 bp per traded dollar.
Most of this lead came from 2006 under the extended fit. Both books
lost money at that fee in the separate primary 2006 study. A single observation dominates
uncapped profit, and realized dispersion exceeds predicted risk. The V2 study
was retrospective. These evaluation dates had already been examined.

@score@
\note{Primary covers 2006, Extended 2006--10. MV is market value. Capped and raw
profits precede fees. Net profit uses capped payoffs and entry from cash, with
no borrow or final sale. Break-even sets each book's profit to zero. Daily paths
appear on pages 4--5.}

\sub{Problem 0 \quad Which securities enter the panel?}
The course data and loader \cite{course,loader} give @dates@ equity sessions
from January 2003 through December 2010. Each day starts from all supplied
rows. I keep distinct security IDs with \texttt{IssuerMarketCap} strictly above
\$1 billion, then align every quantity by date and ID. This leaves @eligible@
of @rows@ stock-days. Names may enter and exit. The rule uses no future membership.
The 2 January 2004 check gives 12,435 rows and 93 fields before filtering.

\sub{Problem 1 \quad What remains after projection?}
On each decision row I clip the decimal forward return $r^o$ at $\pm0.25$ to obtain
$r$, following cell 9. I use the density example's $\pm20\%$ cap only as a separate payoff sensitivity.
With the exact six styles and 59 industries in cells 5 and 8, including
\texttt{LIQUIDTY} and fractional loadings, I fit unweighted daily least squares
without an intercept and append the residual to each eligible frame,
\begin{equation}
 \widehat g=X^+r,\qquad Y=r-X\widehat g . \label{eq:y}
\end{equation}
I solve $\min_g\|r-Xg\|_2^2$ with \texttt{numpy.linalg.lstsq} on each date.
The residual stays on the decision row. The fitted vector and residual sum
to the capped return. A relative singular-value cutoff of $10^{-12}$ gives rank @rank@ every day.
The ordered example matches Patsy. Maximum $\|X^\top Y\|/(\|X\|_F\|r\|)$
is @orth@ and the largest fitted-vector discrepancy against an explicit
pseudoinverse on @checks@ checks is @pinv@.
""",loss=m(-exfee.delta_pre_usd,3),less=n(exfee.saved_traded_usd/1e9,3),lead=m(exfee.delta5_usd,3),dates=n(len(c),0),rows=n(c.rows.sum(),0),
        eligible=n(c.eligible.sum(),0),rank=c['rank'].min(),orth=exp(c.orth.max()),checks=c.pinv.count(),pinv=exp(c.pinv.max()),
        score=table('Portfolio results under the prescribed diagonal risk model.',
        r'Sample|Forecast|Days|\shortstack[r]{Mean gross\\MV (\$m)}|\shortstack[r]{Capped\\P\&L (\$m)}|\shortstack[r]{Raw\\P\&L (\$m)}|\shortstack[r]{P\&L at\\5 bp (\$m)}|\shortstack[r]{Break-even\\(bp)}',
        [mainrow(p,k) for p in first for k in ['A','Main']],'llrrrrrr',3,'footnotesize'))
    folds=read('folds')
    results=read('validation_folds')
    tab=[]
    for x in cv.drop_duplicates('family').itertuples():
        hours=results[results.model==x.model].sort_values('fold')
        tab.append([x.family,(cv.family==x.family).sum(),n(x.mse*1e6,6),n(x.gain,5),n(x.ic,5),*[n(t,4) for t in hours.gain]])
    fit=read('fits')
    model=fit[(fit.family==main)&(fit.window=='primary')].iloc[0]
    def dt(v):return f'{str(v)[:4]}-{str(v)[4:6]}-{str(v)[6:8]}'
    add(r"""\topic{Problem 2 \quad Forecast selection in chronological order}
For the nine-signal vector $s_i$, I regress $Y$ on \texttt{STREVRSL, LTREVRSL, INDMOM, EARNQLTY, EARNYILD,}
\texttt{MGMTQLTY, PROFIT, SEASON} and \texttt{SENTMT}. Equation~\eqref{eq:y} supplies
the label. The predictors exclude returns, IDs, ex-post coefficients and future
eligibility. I assume the nine measurements are available at the decision.
Vendor release times are unavailable.

@fold@
The return at $t$ pays at the next supplied session. Each training label must
mature strictly before the first decision of the next block. All stocks on a day
stay together. I purge 30 December 2005, whose label crosses the test boundary.
Primary refitting starts on 2 January 2004 (@np@ rows). Extended refitting
starts on 2 January 2003 (@ne@ rows). Both end on 29 December 2005 with a final
label on 30 December. Primary evaluates 2006. Extended evaluates 2006--10.
The two fits overlap in 2006. Additional continues Extended in 2007--10 without resetting.

\sub{Training weights and the selection criterion}
Each training stock-day has equal weight. I estimate any median replacements,
basis functions and scales inside the training block. Each validation date has
equal weight regardless of its breadth. For forecasts $a_i=\hat f(s_i)$ and date loss
$L_t=n_t^{-1}\sum_i(Y_{it}-a_{it})^2$, the winner minimizes mean $L_t$ among
fitted candidates. Gain is $100(1-\sum L_t/\sum L^0_t)$ relative to zero.
IC is the mean daily Spearman correlation with $Y$.

@validation@
\note{MSE multiplied by $10^6$. Gain and Q1--Q4 are percentages. The fitted
winners have 251 defined ICs. A constant has none. Exact ties favor linear,
quadratic, spline, then trees and finally grid order.}

\sub{Why this fit won}
The additive cubic spline with six knots and ridge multiplier $c=1$ won
by @elasticgap@ percentage points of gain over Elastic Net. The eight-knot
runner-up trailed by @gap@ points. The pooled mean weights each quarter
by its session count. Elastic Net had lower evaluation MSE in both windows.
I keep the rule chosen in 2005 and freeze each refit before evaluation.

For the primary fit the intercept is @inter@ bp. Across evaluation dates
the mean forecast is @avg@ bp and the mean cross-sectional standard deviation
is @sd@ bp. Portfolio sizing uses these predictions in decimals. Page 6
reports the paired evidence. Page 15 describes the grids and fitted associations.
""",fold=table('Expanding fits from 2 January 2004. Dates denote decisions.','Fold|Last fit|Purge|Validation start|End|Days|Fit rows',
        [[x.fold,*map(dt,[x.end,x.purge,x.first,x.last]),x.n_valid,n(x.fit_rows,0)] for x in folds.itertuples()]),
        np=n(model.rows,0),ne=n(fit.query("window=='extended'").rows.iloc[0],0),validation=table('Family winners on the same 2005 dates.',
        'Fit|Grid|MSE|Gain|IC|Q1|Q2|Q3|Q4',tab,space=3),elasticgap=n(best.iloc[0].gain-best.loc[best.family==base,'gain'].iloc[0],6),
        gap=n(best.iloc[0].gain-cv.iloc[1].gain,6),inter=n(model.intercept*1e4,4),
        avg=n(f.loc['Primary',main].prediction_mean*1e4,3),sd=n(f.loc['Primary',main].prediction_sd*1e4,2))
    add(r"""\topic{Problem 3 \quad Solve in factor space}
Stack the stock forecasts $a_i=\hat f(s_i)$ into $a$. Align both axes of the
same-date factor covariance $C$ by label. 
The handout diagonal, daily specific variances and stock covariance are
\begin{equation}
 F=10^{-4}\operatorname{diag}(C_{11},\ldots,C_{65,65}),\quad
 d_i=\left(\frac{\mathrm{SpecRisk}_i}{100\sqrt{252}}\right)^2,\quad
 \Sigma=D+XFX^\top ,
\end{equation}
where $D=\operatorname{diag}(d)$. For invertible $F$, the Woodbury identity
\cite{wood} gives
\[
 \Sigma^{-1}=D^{-1}-D^{-1}X(F^{-1}+X^\top D^{-1}X)^{-1}X^\top D^{-1}.
\]
I avoid inverting $F$. Write $F=LL^\top$ and set $U=XL$, $W=D^{-1}U$,
$q=D^{-1}a$. The actual computation solves
\begin{equation}
 K=I+U^\top W,\qquad Kz=U^\top q,\qquad \Sigma^{-1}a=q-Wz .\label{eq:wood}
\end{equation}
Since $Dq=a$ and $DW=U$, multiplication gives
\[
 (D+UU^\top)(q-Wz)=a+U(U^\top q-Kz)=a .
\]
For nonzero $v$,
$v^\top Kv=\|v\|^2+\|D^{-1/2}Uv\|^2>0$, even with dependent exposures.
Cholesky factors the small system. For singular $F$, I keep eigenvalues above
$10^{-11}$ times the spectral radius and reject negatives beyond that tolerance.
The identity has the retained rank.

For $p$ factors and $n$ names, forming $XL$ and $U^\top W$ takes $O(np^2)$
work and factorization takes $O(p^3)$. Storage is $O(np+p^2)$, versus
$O(n^2)$ and $O(n^3)$ work for a dense solve. Another forecast needs
$O(np+p^2)$ work. I reuse factors only inside a single date with identical
ordered names, design and covariance. Timings are on page 14.

\sub{Problem 4 \quad Optimal dollar positions and profit}
For $\kappa=10^{-5}$ the objective is strictly concave since $D$ is positive
and $F$ is positive semidefinite. The first-order condition $a-\kappa\Sigma h=0$ yields
\begin{equation}
 \max_h\left\{a^\top h-\tfrac{\kappa}{2}h^\top\Sigma h\right\},
 \qquad h^*=(q-Wz)/\kappa .\label{eq:opt}
\end{equation}
Across unrestricted solves, the worst relative first-order error is @err@.
The maximum absolute gap in $a^\top h=\kappa h^\top\Sigma h$ is @bal@ dollars.
No leverage or neutrality constraint enters the solution.

The same holdings earn $P_t=h_t^\top r_t$ or $P^o_t=h_t^\top r^o_t$.
These are total forward returns on the decision row, applied once. I sum
dollars arithmetically. For $e=X^\top h$, variance is
$V_s+V_f=\sum_i d_i h_i^2+e^\top Fe$. Daily dollar risk is
$\sigma=\sqrt{V_s+V_f}$. I report the additive share $100V_s/\sigma^2$
and distinguish $100\sqrt{V_s}/\sigma$, the standalone volatility ratio.
Both are undefined at zero risk.
""",err=exp(b.solve_error.max()),bal=exp(b.balance.max()))
    for p in first:
        v=g(p)
        term='The final decision pays on 3 January 2007.' if p=='Primary' else 'The last realization date lies beyond the supplied calendar and remains unknown.'
        discussion=('Profit rises unevenly. Even in this shorter window the dispersion ratio is well above unity.' if p=='Primary'
            else 'The uncapped step in June 2007 is examined on page 10. The longer fit changes 2006 holdings, so the first year cannot be spliced to the primary book.')
        add(r"""\topic{Problem 4 \quad @title@}
@dates@. There are @days@ decisions and @rows@ stock-days.
@term@ Long value sums positive holdings and short value sums negative holdings.
Gross subtracts signed short from long. Net MV adds the two legs.

@table@
\fig{@p@}{.92}{@model@ under diagonal risk. Horizontal axes use decision dates.
Separate dollar axes preserve the uncapped payoff. Drawdown measures the decline
from a running high including starting cash. The last panel divides trailing sample
standard deviation of capped profit by RMS model risk. The dashed line marks one.}

@discussion@ Daily capped profit averages \$@avg@ with sample standard deviation
\$@sd@, against RMS forecast risk of \$@rms@. The mean standalone specific
ratio is @ratio@\%.
""",title='Primary study, 2006' if p=='Primary' else 'Extended study, 2006--2010',
        dates='3 January 2006 through '+('29 December 2006' if p=='Primary' else '31 December 2010'),
        days=n(v.days,0),rows=n(v.observations,0),term=term,p=p,model=main,discussion=discussion,avg=n(v.clip_mean,0),
        sd=n(v.clip_sd,0),rms=n(v.rms,0),ratio=n(v.vol_ratio,5),
        table=table(r'Mean exposures and cumulative pre-cost profits (\$m). Share in \%.',
        'Long|Short|Gross|Net MV|Capped|Raw|Worst capped DD|Share',
        [[*[m(v[k]) for k in ['long','short','gross','net','clip','raw','clip_dd']],n(v.share,5)]]))
    forecast=[];paired=[]
    for p in periods:
        for k in [base,main,'Quadratic','Boost']:
            x=f.loc[p,k]
            forecast.append([p,k,n(x.defined,0),ci(p,k,'gain'),ci(p,k,'ic'),m(g(p,'B'+k)['clip'])])
        if p!='Additional':forecast.append(None)
        paired.append([p,ci(p,main,'gain_delta'),ci(p,main,'dic'),ci(p,'Main','mean_delta_clip',1,.001),ci(p,'Main','mean_delta_net5',1,.001)])
    hacs=read('hac').query('primary').iloc[0]
    add(r"""\topic{Does the validation advantage persist?}
The historical test sample was examined in earlier work. It plays no role in
choosing hyperparameters here. The preselected contrast is Main versus A in
2006. All other contrasts are exploratory. Additional covers 2007--10 within the
extended fit. Its 1,008 dates form a subset, and both fits include 2006 decisions.

@forecast@
\note{Each model uses every eligible stock on every common date. Counts are days with
defined rank correlation. Brackets show conditional 95\% intervals. The final column
is cumulative capped pre-cost profit in \$m under the original risk convention.}

@paired@
\note{Positive differences favor Main. Gain changes are in percentage points.
IC is unitless. Dollar changes are daily means in thousands, before and after
a 5 bp fee on each portfolio's own trades.}

\sub{Uncertainty is measured across sessions}
I draw 20,000 paired circular block samples \cite{block} using NumPy's
\texttt{default\_rng(2026)}, restarting per sample and block length. Each block
starts uniformly with replacement and wraps after the final date. I concatenate
ten-session blocks, trim to the original length and recompute the ratio of
summed losses. Percentiles 2.5 and 97.5 give the limits. Undefined correlations
drop only from the relevant IC statistic. At lengths 5 and 20 the primary
gain-difference intervals are @bshort@ and @blong@.

For the mean daily loss difference, Main less A, the estimate is @hac@
with Bartlett HAC standard error @se@ at ten lags \cite{hac}. Here a negative
sign favors Main. The primary loss difference is consistent with zero.
The extended paired gain favors the linear model. Boosting's strong 2006
score does not justify a retrospective change of winner.

These intervals condition on fitted parameters and exclude refitting,
model search and reuse of the historical period. Circular sampling treats the
last and first days as neighbors, a poor approximation across regime changes.
""",forecast=table('Forecast quality and its portfolio consequence.',
        r'Sample|Family|Days|Gain (\%)|Rank IC|Profit',forecast,'llrrrr',5,'footnotesize'),
        paired=table('Paired changes from the linear reference.',r'Sample|$\Delta$ gain|$\Delta$ IC|$\Delta$ pre|$\Delta$ net',paired,space=4,size='footnotesize'),
        bshort=ci('Primary',main,'gain_delta',L=5,point=False),blong=ci('Primary',main,'gain_delta',L=20,point=False),
        hac=exp(hacs.mean_loss_delta),se=exp(hacs.se))
    units=read('units')
    sysvar=read('systematic')
    u=units[units.risk=='D1'].ratio
    keys=['D1','D252','F1','F252']
    rows=[]
    for k in keys:
        x=units[units.risk==k].median(numeric_only=True)
        rows.append([k,*[n(x[i],3) for i in ['ratio','individual','p05','p95','mad','log_rmse']]])
    sy=[]
    for (d,i),x in sysvar.groupby(['design','multiplier']):
        sy.append([d,i,n(x.ratio.median(),3),n(x.median_abs.median()),n(x.p95_abs.median()),n(x.negative.sum(),0),n(x.excluded.sum(),0)])
    add(r"""\topic{Risk measurement \quad What units fit the stock data?}
Each date has one value per unordered pair. @small@ sessions have 81 labels
and 3,321 pairs, @large@ have 82 and 3,403. Both lexical orientations occur.
I check the keys, copy each off-diagonal into its transpose and write each
diagonal once. The ordered 65-factor matrix has 2,145 pairs and reproduces
the handout diagonal exactly. The smallest eigenvalue in file units is @ev@,
and the largest condition number is @cond@. No repair was needed.

D1 retains the diagonal and F1 includes correlations, both at $10^{-4}C$
scale. D252 and F252 divide the respective matrices by 252, treating entries
as annual percent squared. The supplied loader does not establish the horizon.
To test these possibilities I compare $A_i=100\sqrt{252(d_i+x_i^\top Fx_i)}$
with positive finite $B_i=\mathrm{TotalRisk}_i$.

@tab@
\note{R divides the two cross-sectional medians. Q50, Q05 and Q95 summarize individual
$A_i/B_i$. MAD is median $|A_i-B_i|$ in annual percentage points. Log error
is the RMS of $\log(A_i/B_i)$. Entries are medians across dates.}

\fig{units}{.89}{Daily R over 2003--10. D1 ranges from @lo@ to @hi@.
Annual medians are in \texttt{annual\_units.csv}.}

\sub{Can omitted factors account for the discrepancy?}
On development days I compare $B_i^2-\mathrm{SpecRisk}_i^2$ with
$m x_i^\top Cx_i$ in annual percent squared. Here $m=1$ tests annual
units and $m=252$ daily units. All factors map to supplied exposures. Only the
core design enters portfolio formation.

@sy@
\note{Daily median predicted/proxy ratios and absolute errors in squared percent units.
Counts include negative proxies and exclusions for denominators $\le10^{-6}$.}

Dividing by 252 improves agreement with reported volatility. It cannot establish
the units. Unobserved components may also contribute. D1 remains the assignment model.
""",small=(c.factors==81).sum(),large=(c.factors==82).sum(),ev=n(c.min_eig.min(),4),cond=n(c.cond.max(),1),
        tab=table('Stock volatility diagnostics.','Risk|R|Q50|Q05|Q95|MAD|Log error',rows,space=9),
        lo=n(u.min(),5),hi=n(u.max(),5),sy=table('Systematic variance diagnostic before the evaluation period.',
        r'Design|$m$|Ratio|Med. error|95th error|Negative|Excluded',sy,space=6))
    sens=[]
    for p in first:
        for k in keys:
            same=g(p,'A' if k=='D1' else 'C'+k)
            opt=g(p,'A' if k=='D1' else 'D'+k)
            match=g(p,'A' if k=='D1' else 'M'+k)
            sens.append([p,k,n(same.risk_cut,5),m(opt.gross,1),n(opt.rms/1000,1),n(opt.clip_ratio),m(opt['clip']),m(match['clip']),m(opt.net5)])
        if p=='Primary':sens.append(None)
    cal=[]
    for p in first:
        for key in ['A','Main','DF1','DF252','GF1']:
            x=g(p,key)
            cal.append([p,key,n(x.clip_ratio),n(x.clip_zmean),n(x.clip_zsd,3),n(x.clip_gt2*100,1),n(x.clip_gt3*100,1),n(x.raw_ratio),n(x.raw_zsd)])
    add(r"""\topic{Repricing risk and changing the portfolio}
First I hold the linear forecast and its original holdings fixed. These rows
have identical profits and gross values. Next I retain the forecast and solve
equation~\eqref{eq:opt} again at the same $\kappa$. For a scale control I multiply
each new book by $G_{A,t}/G_{\mathrm{new},t}$ at formation. No future volatility
enters this diagnostic. All matched books have positive gross throughout.

@table@
\note{Cut is the average percentage risk decrease for fixed holdings. Other columns
use new targets. Gross is average \$m, RMS is daily \$k, R is capped dispersion
divided by RMS, and profits are \$m. Matched uses A's gross each day. Net is the
unscaled portfolio after 5 bp per traded dollar.}

Under A, the primary average specific variance share is @share@\%. Reducing
the already small factor component thus barely moves fixed risk.
A lower penalty on exposures changes the optimizer itself. In the extended fit,
F252 increases profit even at matched gross, while the dispersion ratio worsens.
With the selected forecast, moving from D1 to unscreened F252 instead changes
extended capped profit from \$@main@m to \$@uf@m. The effect depends on the forecast.

\sub{How well does the model describe daily surprises?}
DF1 and DF252 re-optimize Elastic Net with full covariance at the two scales.
For $z_t=(P_t-a_t^\top h_t)/\sigma_t$ I use sample standard deviations and
count absolute exceedances only where risk is positive. Raw statistics use
the same positions and replace the payoff. GF1 combines the selected forecast,
full handout scale and the lagged daily-volume filter defined on page 11.

@cal@
\note{R uses uncentered model risk in the denominator and sample payoff dispersion
in the numerator. The two exceedance columns are percentages.}

Large single-stock model risk can coexist with low portfolio risk. The portfolio
offsets systematic exposures and the diagonal specific model diversifies rapidly.
Omitted residual dependence or time variation could weaken this effect in practice.
The capped mismatch predates the large raw payoff.
""",table=table('Fixed repricing and re-optimization for the linear forecast.',
        r'Sample|Risk|Cut (\%)|Gross|RMS|R|Capped|Matched|Net',sens,'llrrrrrrr',4),
        share=n(g('Primary','A').share,5),main=m(E['clip']),uf=m(g('Extended','UF252')['clip']),
        cal=table('Daily calibration of original and research portfolios.',
        r'Sample|Book|R|Mean $z$|SD $z$|$>2$|$>3$|Raw R|Raw SD $z$',cal,'llrrrrrrr',4))
    fac=read('factor_summary')
    focus=fac[(fac.period=='Extended')&(fac.run=='Main')].set_index('factor')
    parts=[]
    for p in ['Primary','Extended','2008']:
        for k in ['A','Main','DF252']:
            x=g(p,k)
            parts.append([p,k,n(x.style_pnl/1e3,2),n(x.industry_pnl/1e3,2),m(x.residual_pnl),m(x['clip']),n(x.share,4),n(x.effective_n,0),n(x.concentration*100)])
    u=focus.dollars
    linear=read('linear').query("run=='A' and window=='extended'").drop(columns=['window','date','run']).mean()
    add(r"""\topic{Attribution \quad Where do risk and profit originate?}
The signed exposure $e_j$ measures dollars times the original loading.
The contribution $e_j(Fe)_j$ can be negative under correlation. These terms
sum to factor variance. Specific contributions are $d_i h_i^2$. Division by
$\sigma$ gives additive volatility contributions and division by $\sigma^2$
gives shares for positive risk. The daily record preserves all 65 factor terms
for the principal alternatives.

For attribution only, the ex-post coefficients in equation~\eqref{eq:y} give
\[
 P=e^\top\widehat g+h^\top Y,\qquad P^o=P+h^\top(r^o-r).
\]
The decomposition uses the original eligible rows with zeros for exclusions.
A rank loss would invoke the minimum-norm coefficients under the stated cutoff.

@parts@
\note{A and Main use diagonal risk. DF252 re-optimizes Elastic Net with full
covariance divided by 252. Specific and top-ten gross shares are percentages. Effective count
is $1/\sum_i(|h_i|/G)^2$. Dispersion and concentration use daily portfolios.}

\fig{factor}{.98}{Mean absolute exposures by factor, extended study. Each axis
uses loading dollars per million gross. DF252 retains the linear forecast.}

Main's extended mean signed exposures per million are @expo@.
The largest positive and negative fitted factor payoffs are @hi@ and @lo@.
Its largest absolute single position reaches \$@max@m. In 2008 even the
considerably larger factor exposures of DF252 leave most capped profit in
the residual component.

Separately, the linear forecast decomposes $h^\top a$ into its intercept
times net holdings and nine slope terms. In extended A the intercept averages
@inter@ dollars per day and the @strong@ term averages \$@value@. These
are predictions. No ex-post factor payoff enters a trade.
""",parts=table('Ex-post attribution and average concentration.',
        r'Sample|Book|Style (\$k)|Industry (\$k)|Residual (\$m)|Total (\$m)|Specific|Eff. N|Top 10',parts,'llrrrrrrr',3,'footnotesize'),
        expo=', '.join(k+' '+n(focus.loc[k].mean_per_million) for k in ['BETA','SIZE','MOMENTUM','BANKS']),
        hi=u.idxmax()+' '+n(u.max())+' dollars',lo=u.idxmin()+' '+n(u.min())+' dollars',max=m(E.emax),
        inter=n(linear.intercept),strong=linear.abs().idxmax(),value=n(linear[linear.abs().idxmax()],0))
    tail=read('tail_summary')
    ref=g('Extended','A')
    t=tail.query("period=='Extended' and run=='A'")
    evt=b.query("window=='extended' and run=='A'").set_index('date')
    diag=load(RES/'event_diagnostic.json')
    obs=evt.loc[20070619]
    event=ref.raw-ref.eventcap
    outside=read('anomaly_flags').query("window=='extended' and run=='A' and flag=='outside'").set_index('year')
    rawcounts=[]
    for year,y in c.groupby(c.date//10000):
        rawcounts.append([year,*[n(y['eligible_'+i].sum(),0) for i in ['outside','jump','loss100','daily_zero','daily_missing','composite_missing','missing_spread','conflict']],
            m(outside.loc[year,'tail']) if year in outside.index else '---'])
    add(r"""\topic{One observation changes the raw result}
On 19 June 2007, for the return realized 20 June, extended Elastic Net (A)
held $+$\$@holding@ against a reported decimal return of @ret@.
A gained \$@increment@ over the 25\% cap, @pct@\% of raw profit.
Its entire capped day earned @day@ dollars. This single observation accounts
for @share@\% of A's raw-minus-capped gap and @mshare@\% of Main's.
For Main, capping just this payoff reduces \$@mraw@m to \$@msingle@m.
Capping all returns leaves \$@mclip@m.

The record shows \textbf{zero reported daily volume and a missing bid--ask spread}.
Composite volume is missing. The same ID has zero returns on 18 and 20 June,
then a negative return and positive volume on 21 June. Across @totalobs@ unique
2007 observations it reports @flat@ zero returns. These patterns warrant a stale-mark
check. The loader and direct Parquet agree on the event, next session and
three ordinary dates. No duplicate key or consistent panel-wide unit change
explains this observation. Issuer capitalization alone cannot identify a
share-class price. Without trade prints, corporate actions and security history
I cannot establish a split, delisting, reporting error or attainable fill.

@tail@
\note{Fixed holdings, \$m. Edaily and GF1 use prior volume (page 11).
Event cap changes one payoff. Omit ID drops only that
security's event payoff. Omit day removes the entire day's profit. No diagnostic
changes that day's order or any other position.}

@con@
\note{Rank by absolute security-day increment. Signed percentages divide signed
sums by the net difference. Absolute shares use total absolute increments.
Rows overlap and must never be added.}

@counts@
\note{Eligible stock-days. Tail exceeds 25\% in magnitude, jump exceeds $+100\%$,
loss is at or below $-100\%$. D0 and D? are zero and missing daily volume.
C? and S? indicate missing composite volume and spread. Disagreement requires
two finite volumes with conflicting positive status. Impact is the entire
extended A tail in \$m. Development has no traded book.}

The largest negative tail day in extended A is 7 March 2007.
The complete two-sided rankings, annual count and dollar flags are in
\texttt{extremes.csv}, \texttt{coverage.csv} and \texttt{anomaly\_flags.csv}.
""",holding=n(obs.event_holding),ret=n(diag['max_ret'],5),totalobs=diag['unique'],flat=diag['zero_returns'],increment=n(event),day=n(obs['clip']),pct=n(event/ref.raw*100),share=n(events.loc['A'].event_pct),
        mshare=n(events.loc['Main'].event_pct),mraw=m(events.loc['Main'].raw_usd),
        msingle=m(events.loc['Main'].eventcap_usd),mclip=m(events.loc['Main'].capped_usd),
        tail=table('Payoff bridge for the extended fit.','Book|20\\% cap|25\\% cap|Tail|Raw|Event cap|Omit ID|Omit day',
        [[k,*[m(g('Extended',k)[x]) for x in ['clip20','clip','tail','raw','eventcap','leave_event','leave_day']]] for k in ['A','Main','Edaily','GF1']]),
        con=table('Concentration of the extended A tail.','Top|Signed (\\$m)|Net (\\%)|Absolute (\\$m)|Abs. (\\%)|Raw after caps',
        [[r.top,m(r.signed),n(100*r.share_net),m(r.absolute),n(100*r.share_abs),m(r.otherwise_raw)] for r in t.itertuples()]),
        counts=table('Annual data diagnostics.','Year|Tail|Jump|Loss|D0|D?|C?|S?|Disagree|Impact',rawcounts,space=3,size='footnotesize'))
    screen=[];stress=[]
    for p in first:
        for k in ['A','Edaily','Ecomposite','Equoted','GF1','GF252']:
            x=g(p,k)
            screen.append([p,k,n(x.mean_names,0),m(x.excluded_notional,1),n(x.coverage*100,1),n(x.cash_days,0),m(x.gross,1),m(x['clip']),m(x.net5)])
        for k in ['Delay','Blocked','Dual']:
            x=g(p,k)
            stress.append([p,k,n(x.blocked_entries,0),n(x.late_exits,0),m(x.freeze_peak),m(x.pending_peak),n(x.missing_marks,0),m(x.stale_peak),m(x['clip'])])
    lag=read('delay')
    add(r"""\topic{Liquidity \quad Eligibility and execution differ}
Edaily requires positive finite \texttt{DailyVolume} for the ID last session,
starting 30 December 2005. Missing history fails. Ecomposite substitutes
\texttt{CompositeVolume}. Equoted also requires a positive finite spread alongside
daily volume. I re-optimize A on eligible names and set other targets to zero.
GF1 and GF252 use the spline, full covariance and the daily rule.

@screen@
\note{Mean names, excluded A gross (\$m), retained signal (\%), cash days, mean gross and
capped profits (\$m) before and after 5 bp. Zero prior volume excludes the June event.}

In Extended at 5 bp, changing only the spline covariance from diagonal (Main)
to full (UF1) moves profit from \$@mainnet@m to \$@ufnet@m. Adding the volume
screen (GF1) gives a \$@gfloss@m loss. GF252 also divides factor covariance
by 252. The screen explains most of the decline along this sequence.

Lagged volume cannot guarantee a fill. Quotes mostly select cash. A zero
target presumes an exit. Main trades \$@unseen@m on disappearing IDs at
the prior matured mark, with fees and no observed exit price.

\sub{Inventory under delayed or blocked orders}
Delay trades yesterday's A targets. Capped profit falls from \$@a@m to \$@b@m
on @n@ common primary dates and from \$@c@m to \$@d@m on @ne@ extended dates.

@stress@
\note{Blocks count failed entry attempts and Late counts delayed exits. Frozen,
pending and unpriced amounts are peak \$m. Stale counts days with missing marks.
Payout is cumulative capped \$m using last available marks.}

Blocked freezes Edaily without a current row or valid lagged volume and
spread. Dual requires both lagged volumes. Orders net against the next
target. Stale and unpriced paths remain incomplete. Exits at last marks
are hypothetical.
""",screen=table('Target eligibility under alternative lagged screens.',
        'Sample|Book|Names|Excl.|Signal|Cash|Gross|Pre|Net',screen,'llrrrrrrr',4,'footnotesize'),
        mainnet=m(E.net5),ufnet=m(g('Extended','UF1').net5),gfloss=m(-g('Extended','GF1').net5),
        unseen=m(E.unseen_exit),n=int(lag.n[0]),ne=n(lag.n[1],0),a=m(lag.original[0]),b=m(lag.delayed[0]),c=m(lag.original[1]),d=m(lag.delayed[1]),
        stress=table('Execution stress tests, including stale inventory.','Sample|Book|Blocks|Late|Frozen|Pending|Stale|Unpriced|Payout',stress,'llrrrrrrr',4,'footnotesize'))
    turns=[]
    for t in fee.itertuples():
        turns.append([t.period,sign(t.delta_pre_usd/1e6,3),n(t.saved_traded_usd/1e9,3),
                      n(t.cross_bp,3),n(t.A_be_bp,3),n(t.Main_be_bp,3),
                      sign(t.delta2_usd/1e6,3),m(t.saved_fee5_usd,3),sign(t.delta5_usd/1e6,3)])
    add(r"""\topic{Trading costs \quad When does the ranking change?}
I align the union of consecutive IDs, start each book from cash and reinvest
the previous raw total return. That label has matured at the rebalance.
Each traded dollar counts once. Reversals include both sides. With capped
profit $P_j$ summed over dates for book $j$ and a fee $c$ in basis points,
\[
 Q_j=\sum_{t,i}|h_{jit}-h_{ji,t-1}(1+r^o_{i,t-1})|,\qquad
 N_j(c)=P_j-10^{-4}cQ_j .
\]
There is no final exit or borrow here. Each book breaks even at $10^4P_j/Q_j$
for $Q_j>0$. At zero volume this rate is undefined. A tie compares two books.
Write $M$ for Main and $S=Q_A-Q_M$ for dollars saved.
\[
 \Delta(c)=N_M(c)-N_A(c)=P_M-P_A+10^{-4}cS,\qquad
 c_{\rm cross}=10^4(P_A-P_M)/S .
\]
If $S=0$, profits coincide at all fees or follow parallel lines. When $S<0$,
higher fees favor A. A negative intersection lies outside the feasible range.

@tab@
\note{Retrospective, Main less A. Profits and 5 bp fee savings in \$m, $S$ in
\$bn. Cross and individual break-even rates in bp. Additional carries forward
the extended holdings. Direct daily sums verify the formula at 0, 1, 2, 5, 10 and 20 bp.}

\fig{costs}{.97}{Extended study. Left, the profit difference changes sign at
the common fee where the strategies tie. Right, cumulative capped profit by decision date.}

\sub{A fee advantage can offset a weaker forecast}
In Primary the spline earns more before costs and trades less. It leads at
every nonnegative fee, yet both lose at 5 bp. In Extended, Elastic Net leads
by \$@deficit@m at 2 bp. At 5 bp the spline saves \$@saved@m in fees,
overcoming its \$@gap@m deficit. Excluding 2006 raises the crossover to
@new@ bp and leaves a lead of just \$@late@m at 5 bp.

At 5 bp the paired extended difference averages $+\$@mean@$ per session.
The ten-day block 95\% interval is $[-\$@lo@,+\$@hi@]$. It includes zero
and measures uncertainty at a fixed fee. It gives no interval for the crossover.
Five- and twenty-day blocks also include zero (see \texttt{fee\_comparison.csv}).

\note{On 20 June 2007 raw drift adds \$@delta@m to A's trades versus capped drift.
Changing the payoff alone leaves orders unchanged. Full turnover is traded dollars
over gross. Alternative drift, turnover and drawdowns appear in \texttt{scorecard.csv}.}
""",tab=table('Fee crossover and standalone break-even rates.',
        r'Sample|$\Delta(0)$|Saved (\$bn)|Cross|A BE|Main BE|$\Delta(2)$|Saved at 5|$\Delta(5)$',turns,space=4,size='footnotesize'),
        deficit=m(-exfee.delta2_usd,3),saved=m(exfee.saved_fee5_usd,3),gap=m(-exfee.delta_pre_usd,3),
        new=n(fee.iloc[2].cross_bp,3),late=m(fee.iloc[2].delta5_usd,3),mean=n(exfee.mean5_usd_day,0),
        lo=n(-exfee.low10_usd_day,0),hi=n(exfee.high10_usd_day,0),delta=m(evt.loc[20070620].cap_drift_delta))
    annual=[];bridge=[]
    for t in years.itertuples():
        annual.append([t.period,m(t.A_pre_usd),m(t.Main_pre_usd),m(t.A_net5_usd,3),m(t.Main_net5_usd,3),
                       sign(t.delta5_usd/1e6,3),m(g(t.period).net5_dd),n(g(t.period).clip_ratio),m(g(t.period,'GF1').net5)])
    for p in periods:
        a,j,u,y,d=[g(p,k)['clip'] for k in ['A','Main','UF1','GF1','DF1']]
        bridge.append([p,m(a),m(j-a,3),m(u-j,3),m(y-u,3),m(-.0005*g(p,'GF1').Q,3),m(g(p,'GF1').net5),m((u-d)-(j-a),3)])
    add(r"""\topic{Which changes survive implementation?}
@annual@
\note{Retrospective, \$m. Net deducts 5 bp. $\Delta$ is Main less A after fees.
DD is Main's worst within-year net drawdown. R is capped dispersion over RMS risk.
GF1 adds full covariance and a volume screen.}

Extended 2006 contributes @share@\% of the total lead because Main loses less.
Primary uses a different fit. After outperforming in 2007, Main trails each
year from 2008 to 2010. In 2009--10 Main earns \$@late@m in absolute terms
but Elastic Net earns \$@elastic@m.

@bridge@
\note{Cumulative capped \$m. Start at A. Substitute the selected forecast (Main),
then full covariance (UF1), positive lagged daily volume (GF1), then charge
5 bp. Interaction is $(\mathrm{UF1}-\mathrm{DF1})-(\mathrm{Main}-\mathrm{A})$
before costs. It explains why the order of the bridge matters.}

Matching A's daily gross gives extended 5 bp profits of \$@match@m for
the spline (MMain) and a loss of \$@gf@m for its screened full-covariance
version (MGF1). Equalizing scale leaves the composition effect.

\sub{Opening, liquidation and financing}
@fin@
\note{All amounts in \$m. Entry, recurring orders and a hypothetical final
liquidation after the last payoff are traded notional. The last three columns
give capped 5 bp net with final exit only, or without exit and with 50 or 200
annual bp on absolute short value at 1/252 per session.}

At 200 annual bp, borrow reduces extended 5 bp profit to $-\$@borrow@$m.
Positive quotes cover @q@\% of extended Main trades and @qp@\% of primary
trades by value. I charge the same fee on unquoted orders. Spread units are
unverified and adding a half spread could double count costs. Volume alone
cannot establish capacity.

\sub{Conclusion}
Both forecasts improve on zero. The spline's fee advantage is sensitive to
turnover, and both screened spline books lose at 5 bp. Risk remains understated.
A fresh period with verified units, signal timestamps, trade prices, borrow
and corporate actions would provide a stronger test.
""",annual=table('Extended portfolios by decision year, without a January restart.',
        r'Year|A pre|Main pre|A net|Main net|$\Delta$|DD|R|GF1 net',annual,space=4),
        share=n(years.iloc[0].share_delta5_pct,1),late=m(years.Main_net5_usd.iloc[-2:].sum()),
        elastic=m(years.A_net5_usd.iloc[-2:].sum()),borrow=m(E.borrow200-E.net5),
        bridge=table('Sequential change in profit from A to the combined study.',
        'Sample|A|Forecast|Risk|Screen|Fee|Net|Interaction',bridge,space=4),
        match=m(g('Extended','MMain').net5),gf=m(-g('Extended','MGF1').net5),
        fin=table('Independent implementation sensitivities for Main.',
        'Sample|Entry|Recurring|Exit|With exit|Borrow 50|Borrow 200',
        [[p,m(x.opening),m(x.recurring),m(x.terminal),m(x.net5-.0005*x.terminal),m(x.net5-x.borrow50),m(x.net5-x.borrow200)] for p,x in zip(first,[P,E])]),
        q=n(E.quote_pct),qp=n(P.quote_pct))
    z=read('benchmarks')
    host=load(RES/'machine.json')
    times=[]
    for code in ['D1','F1']:
        for label in [256,768,1280,'Full']:
            w=z[(z.risk==code)&(z.full if label=='Full' else z.n==label)]
            row=w.groupby('method').ms.median()
            times.append([code,label,*[n(row.get(t,np.nan),3) for t in ['dense','plain','setup','single','one_cached','four_repeated','four_batch','four_cached']]])
    ex=z[(z.date==20040102)&(z.n==1280)&(z.risk=='D1')].set_index('method')
    machine=host['cpu'].replace('(R)','').replace('(TM)','')
    add(r"""\topic{Appendix A \quad Numerical performance}
I benchmark seven dates with the same leading stock subsets, double precision,
four seeded right-hand sides and one numerical thread. Each path gets a warm-up
and nine timed calls per size and date. The samples start on 2 January 2003,
2 January 2004, 3 January 2005 and 3 January 2006. They also cover 19 June
2007, 16 September 2008 and 31 December 2010.

@tab@
\note{Dense includes building the stock matrix. Plain uses separate square-root
Woodbury solves. Setup forms $U,W,K$ and factors $K$. One includes setup.
Hot uses an existing factorization. Repeat rebuilds four times, Batch once.
Hot 4 uses the saved factorization. Full dates omit dense allocation.}

\fig{solves}{.97}{Median latency by number of securities, log scale.
The left panel compares single solves. The right isolates reuse for four forecasts.}

For 1,280 names on 2 January 2004, D1 takes @med@ ms (interquartile range
@qone@--@qthree@), a @ratio@-fold ratio of dense to fast time.
Four independent setups take @batch@ times the grouped call.
The plain solver beats the new single path in @slower@ of @count@ D1 cases.
Factor reuse offers a clearer benefit than a single-call speed claim.

The maximum relative discrepancy of batched holdings against the corresponding
dense subset or full-date repeated reference is @error@. The largest plain
single discrepancy is @plain@. Timers exclude file reads, alpha estimation
and reporting. The separate benchmark process, including loading and checks,
took @seconds@ seconds inside the measurement routine and recorded @peak@ MiB
@memory@.

\sub{Reproduction environment}
@machine@, @platform@, Python @python@, OpenBLAS @blas@.
Thread counts are limited to one per worker. Annual inputs and model jobs run
in separate processes. \texttt{benchmarks.csv} retains quartiles for every
case. The runner separately records elapsed times for ingestion, fitting,
formation, accounting, inference and rendering along with sampled process-tree
memory.
""",tab=table('Median of date medians, milliseconds.',
        'Risk|Names|Dense|Plain|Setup|One|Hot|Repeat|Batch|Hot 4',times,space=3,size='footnotesize'),
        med=n(ex.loc['single'].ms,3),qone=n(ex.loc['single'].q1,3),qthree=n(ex.loc['single'].q3,3),
        ratio=n(ex.loc['dense'].ms/ex.loc['single'].ms,1),batch=n(ex.loc['four_repeated'].ms/ex.loc['four_batch'].ms),
        slower=(z.query("risk=='D1' and method=='plain'").ms.to_numpy()<z.query("risk=='D1' and method=='single'").ms.to_numpy()).sum(),
        count=len(z.query("risk=='D1' and method=='plain'")),error=exp(z.batch_error.max()),plain=exp(z.plain_error.max()),
        seconds=n(host['benchmark_seconds'],1),peak=n(host['MiB'],1),memory='peak working set' if host['peak'] else 'resident memory at completion',
        machine=machine,platform=host['platform'].replace('_',r'\_'),python=host['interpreter'],
        blas=' and '.join(dict.fromkeys(v for k,v,_ in host['blas'] if k=='openblas')))
    add(r"""\topic{Appendix B \quad Model design and interpretation}
\textbf{Elastic Net.} For $m$ training rows I minimize half mean squared error
plus $\lambda[\rho\|\beta\|_1+(1-\rho)\|\beta\|^2/2]$ on standardized inputs.
I use $\rho\in\{0.2,0.6,1\}$ and fractions $1,0.3,0.1,0.03,0.01,0.003,0.001$
of $\|Z^\top(Y-\bar Y)\|_\infty/(m\rho)$, recalculated at every fit. The
intercept is unpenalized. The winning share and fraction are @enet@.
Maximum iterations used in validation were @iters@ of 5,000.

\textbf{Quadratic ridge and splines.} The 54 nonconstant linear, squared and
pairwise columns are standardized after expansion. Ridge adds $mc\|\beta\|^2$
to squared error, for $c=10^j$ with $j=-4,\ldots,2$. The quadratic winner
uses $c=@ridge@$. Additive cubic B-splines use that same penalty grid, with
4, 6 or 8 equally spaced training quantiles per signal. Duplicate knots merge,
constant inputs drop and extrapolation is constant. I standardize the basis
before fitting.

\textbf{Histogram boosting.} Squared-error trees allow interactions with 7 or
15 leaves, learning rates 0.03 or 0.08, 80 or 160 rounds and leaf penalties
0.1 or 1. At least 1,000 observations per leaf discourage fitting small groups of
unusual stocks. The first 80 rounds are scored on a fixed path through 160.
Internal early stopping is disabled. The selected tuple in that order is
@boost@.

\fig{effects}{.98}{Primary development refit. Vary one input from its 5th to
95th training percentile with the rest fixed at medians. Panels rank the three largest validation loss increases for the spline. Parentheses report
linear slopes per training standard deviation. These associations imply neither
causality nor additive realized-dollar attribution.}

I replace one validation signal at a time with its training median, holding
the four fold-specific fits fixed. For the spline the largest loss increases,
in percentage points relative to zero-forecast loss, are @effects@. Correlated inputs
can substitute for one another. The full results, including improvements
after removing a signal, are in \texttt{importance.csv}.

\input{references.tex}
""",effects=', '.join(row.signal+' '+n(row.loss_increase_pp,5) for row in read('importance').query("family=='Spline'").nlargest(3,'loss_increase_pp').itertuples()),enet=', '.join(opts['settings']['Elastic'][1:-1].split(', ')[1:]),iters=int(read('validation').query("family=='Elastic'").iterations.max()),
        ridge=opts['settings']['Quadratic'].split(', ')[-1][:-1],boost=', '.join(opts['settings']['Boost'][1:-1].split(', ')[1:]))
    content=header+'\n\\hypersetup{pdftitle={Forecasting residual returns in daily equity portfolios}}\n'+'\n\\newpage\n'.join(paper)+'\n\\end{document}\n'
    target(PAPER/'article.tex').write_text(content,encoding='utf8')
    compile_tex(PAPER,'article',ROOT/'Ritter_Final_Project_V2_1.pdf')