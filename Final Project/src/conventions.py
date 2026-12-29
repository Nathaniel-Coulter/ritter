# Universe and field conventions retained from the earlier solution.
"""Daily calculations. Arrays use the common ID order of one eligible frame."""
import numpy as np
import pandas as pd

STYLE = 'BETA SIZE MOMENTUM VALUE LEVERAGE LIQUIDTY'.split()
INDUSTRY = """AERODEF AIRLINES ALUMSTEL APPAREL AUTO BANKS BEVTOB BIOLIFE BLDGPROD CHEM CNSTENG
CNSTMACH CNSTMATL COMMEQP COMPELEC COMSVCS CONGLOM CONTAINR DISTRIB DIVFIN ELECEQP ELECUTIL
FOODPROD FOODRET GASUTIL HLTHEQP HLTHSVCS HOMEBLDG HOUSEDUR INDMACH INSURNCE INTERNET
LEISPROD LEISSVCS LIFEINS MEDIA MGDHLTH MULTUTIL OILGSCON OILGSDRL OILGSEQP OILGSEXP PAPER
PHARMA PRECMTLS PSNLPROD REALEST RESTAUR ROADRAIL SEMICOND SEMIEQP SOFTWARE SPLTYRET SPTYCHEM
SPTYSTOR TELECOM TRADECO TRANSPRT WIRELESS""".split()
RISK = STYLE + INDUSTRY
ALPHA = 'STREVRSL LTREVRSL INDMOM EARNQLTY EARNYILD MGMTQLTY PROFIT SEASON SENTMT'.split()
assert len(set(RISK))==len(RISK)==65 and len(set(ALPHA))==9 and set(RISK).isdisjoint(ALPHA)
KAPPA = 1e-5
KNOWN = ['ID','DataDate','IssuerMarketCap','SpecRisk']+RISK+ALPHA

def universe(day):
    if day.ID.isna().any() or day.ID.duplicated().any() or day.DataDate.nunique(dropna=False)!=1:
        raise ValueError('Invalid day or ID')
    return day.loc[day.IssuerMarketCap > 1e9].copy(deep=True).set_index('ID',drop=False)

def specific(risk):
    v = np.asarray(risk, float)
    if np.any(v<=0) or not np.isfinite(v).all():
        raise ValueError('Invalid specific volatility')
    return (v/(100*np.sqrt(252)))**2

def diagonal(cv,t,names=RISK):
    if not (cv.DataDate==int(t)).all():
        raise ValueError('Wrong date')
    diag = cv.loc[cv.Factor1==cv.Factor2].set_index('Factor1')
    if not diag.index.is_unique:
        raise ValueError('Duplicate variance key')
    f = diag.VarCovar.reindex(names).to_numpy(float)*.01**2
    if not np.isfinite(f).all() or np.any(f<0):
        raise ValueError('Missing or invalid factor variance')
    return f
