"""Where the calibrated per-row engine fails — a decomposition."""
import sys, os, json
import numpy as np
import pandas as pd
from simulate_removal import OmniMembraneSimulator

COL = {'smiles':'SMILES','mw':'Compound Mw (g/mol)','charge':'Compound charge',
       'rp':'MB pore radius rp (nm)','zeta':'MB zeta potential (mV)',
       'press':'Pressure (kPa)','conc':'Initial concentration of compound (mg/L)',
       'logp':'Compound log K ow','tpsa':None,'target':'Removal rate (%)'}

def _num(v,d=None):
    try:
        f=float(v); return d if np.isnan(f) else f
    except: return d

df=pd.read_excel('Nature paper.xlsx',header=1)
df=df.dropna(subset=[COL['smiles'],COL['target']]).copy()
sim=OmniMembraneSimulator(feed_pressure_bar=10.0,pore_radius_nm=0.4)  # auto-loads calibrated
print("loaded params (reject_gain=%.3f) -> calibrated=%s"%(sim.p['reject_gain'], sim.p['reject_gain']!=1.0))

rows=[]
old=sys.stdout; sys.stdout=open(os.devnull,'w')
for _,r in df.iterrows():
    actual=_num(r[COL['target']]);
    if actual is None: continue
    smi=str(r[COL['smiles']]); mw=_num(r.get(COL['mw']),200) or 200
    conc=_num(r.get(COL['conc']),10) or 10; press=_num(r.get(COL['press']))
    try:
        pred=sim.simulate_mode_RO(smi,C_feed=max(conc/mw,1e-3),
            pore_radius_nm=_num(r.get(COL['rp'])),
            pressure_bar=(press/100 if press else None),
            membrane_zeta_mv=_num(r.get(COL['zeta'])),
            solute_charge=_num(r.get(COL['charge'])),verbose=False)
    except Exception:
        pred=100.0
    try: mwt,r_s,zz,logp,asph,hbd,hba,tpsa,ecc,narom=sim.estimate_molecule(smi)
    except: continue
    rows.append(dict(smiles=smi,actual=actual,pred=pred,mw=mwt,r_s_nm=r_s*1e9,
        charge=_num(r.get(COL['charge']),0) or 0,logp=logp,tpsa=tpsa,
        rp=_num(r.get(COL['rp'])),zeta=_num(r.get(COL['zeta'])),
        press=(press/100 if press else None)))
sys.stdout=old
d=pd.DataFrame(rows); d['err']=d.pred-d.actual; d['ae']=d.err.abs()
a=d.actual.values; p=d.pred.values
print("\nN=%d  MAE=%.2f  RMSE=%.2f  bias=%+.2f  R2=%.3f  Pearson=%.3f"%(
    len(d),d.ae.mean(),np.sqrt((d.err**2).mean()),d.err.mean(),
    1-((a-p)**2).sum()/((a-a.mean())**2).sum(),np.corrcoef(a,p)[0,1]))

print("\n=== FAIL MODE 1: error by measured-rejection band ===")
for lo,hi in [(0,20),(20,40),(40,60),(60,80),(80,101)]:
    m=(d.actual>=lo)&(d.actual<hi)
    if m.sum(): print("  %3d-%3d%%  n=%4d  MAE=%5.1f  bias=%+6.1f  over=%3.0f%%"%(
        lo,hi,m.sum(),d.ae[m].mean(),d.err[m].mean(),100*(d.err[m]>0).mean()))

print("\n=== FAIL MODE 2: error by solute charge ===")
for c in sorted(d.charge.unique()):
    m=d.charge==c
    if m.sum()>5: print("  z=%+d  n=%4d  MAE=%5.1f  bias=%+6.1f"%(c,m.sum(),d.ae[m].mean(),d.err[m].mean()))

print("\n=== FAIL MODE 3: error by solute size (Stokes radius) ===")
for lo,hi in [(0,.25),(.25,.30),(.30,.35),(.35,.45),(.45,2)]:
    m=(d.r_s_nm>=lo)&(d.r_s_nm<hi)
    if m.sum()>5: print("  r_s %.2f-%.2f nm  n=%4d  MAE=%5.1f  bias=%+6.1f"%(lo,hi,m.sum(),d.ae[m].mean(),d.err[m].mean()))

print("\n=== FAIL MODE 4: error by membrane pore radius ===")
for lo,hi in [(0,.25),(.25,.30),(.30,.40),(.40,.6)]:
    m=(d.rp>=lo)&(d.rp<hi)
    if m.sum()>5: print("  rp %.2f-%.2f nm  n=%4d  MAE=%5.1f  bias=%+6.1f"%(lo,hi,m.sum(),d.ae[m].mean(),d.err[m].mean()))

print("\n=== FAIL MODE 5: the data-ambiguity ceiling ===")
# For each molecule: does the per-row prediction TRACK within-molecule variation?
g=d.groupby('smiles')
multi=g.filter(lambda x:len(x)>=8)
print("  molecules with >=8 rows: %d  (%d rows)"%(multi.smiles.nunique(),len(multi)))
# within-molecule Pearson of pred vs actual (does membrane response track?)
corrs=[]; spreads=[]; predspreads=[]
for s,x in multi.groupby('smiles'):
    if x.actual.std()>1 and x.pred.std()>1e-6:
        corrs.append(np.corrcoef(x.actual,x.pred)[0,1])
    spreads.append(x.actual.max()-x.actual.min())
    predspreads.append(x.pred.max()-x.pred.min())
corrs=np.array(corrs)
print("  mean actual spread within a molecule: %.1f pts"%np.mean(spreads))
print("  mean PRED spread within a molecule:   %.1f pts  (how much membrane inputs move it)"%np.mean(predspreads))
print("  within-molecule corr(actual,pred): mean=%.2f  median=%.2f  frac>0.3=%.0f%%"%(
    np.nanmean(corrs),np.nanmedian(corrs),100*np.mean(corrs>0.3)))
# irreducible floor: best per-molecule constant vs actual
floor=g['actual'].transform(lambda x:x.median())
print("  MAE of a perfect per-molecule CONSTANT vs actual: %.1f  (floor for SMILES-only)"%(d.actual-floor).abs().mean())

print("\n=== FAIL MODE 6: worst 8 individual rows ===")
for _,r in d.sort_values('ae',ascending=False).head(8).iterrows():
    print("  %-32s act=%5.1f pred=%5.1f  rp=%.2f z=%+d"%(r.smiles[:32],r.actual,r.pred,r.rp or 0,int(r.charge)))

d.to_csv('failure_rows.csv',index=False)
print("\nsaved failure_rows.csv")
