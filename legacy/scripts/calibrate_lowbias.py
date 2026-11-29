"""Failure-detection recalibration.

The balanced model minimises overall MAE, which is dominated by the many
high-rejection rows, so it MISSES ~half of the low-removal (failing-membrane)
cases. Here we re-fit the passage-controlling parameters with a loss that
(a) weights low-removal rows heavily and (b) penalises over-prediction (saying
"membrane works" when it is failing) more than under-prediction. Saved to a
separate file so the balanced model is preserved.
"""
import os, sys, json, time
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize
from simulate_removal import OmniMembraneSimulator

COL = {'smiles':'SMILES','mw':'Compound Mw (g/mol)','charge':'Compound charge',
       'rp':'MB pore radius rp (nm)','zeta':'MB zeta potential (mV)',
       'press':'Pressure (kPa)','conc':'Initial concentration of compound (mg/L)',
       'angle':'MB contact angle (°)','target':'Removal rate (%)'}
FIT = ["pore_scale","steric_exp","hydro_gain","hydro_size","reject_gain"]
BOUNDS = [(0.7,2.6),(1.0,3.0),(-4.0,-0.3),(0.30,0.80),(0.30,1.20)]   # 3rd=log10

def _vp(v):
    return {"pore_scale":v[0],"steric_exp":v[1],"hydro_gain":10.0**v[2],
            "hydro_size":v[3],"reject_gain":v[4]}

def _num(v,d=None):
    try:
        f=float(v); return d if np.isnan(f) else f
    except: return d

def main():
    t0=time.time()
    base=json.load(open('calibrated_params.json'))['params']
    df=pd.read_excel('Nature paper.xlsx',header=1).dropna(subset=[COL['smiles'],COL['target']])
    rows=[]
    for _,r in df.iterrows():
        a=_num(r[COL['target']]);
        if a is None: continue
        mw=_num(r.get(COL['mw']),200) or 200; conc=_num(r.get(COL['conc']),10) or 10
        press=_num(r.get(COL['press']))
        rows.append(dict(smiles=str(r[COL['smiles']]),actual=a,c_feed=max(conc/mw,1e-3),
            rp=_num(r.get(COL['rp'])),press_bar=(press/100 if press else None),
            zeta=_num(r.get(COL['zeta'])),charge=_num(r.get(COL['charge'])),
            angle=_num(r.get(COL['angle']))))
    sim=OmniMembraneSimulator(feed_pressure_bar=10.0,pore_radius_nm=0.4,learnable_params=base,n_quad=12)
    uniq=sorted({r['smiles'] for r in rows}); good=set()
    for s in uniq:
        try: sim.estimate_molecule(s); good.add(s)
        except: pass
    rows=[r for r in rows if r['smiles'] in good]
    rng=np.random.default_rng(42); mols=np.array(sorted(good)); rng.shuffle(mols)
    val_mols=set(mols[:int(0.25*len(mols))].tolist())
    train=[r for r in rows if r['smiles'] not in val_mols]
    val=[r for r in rows if r['smiles'] in val_mols]
    a_tr=np.array([r['actual'] for r in train]); a_va=np.array([r['actual'] for r in val])
    # failure-emphasis weights: low removal -> high weight
    w_tr=1.0+6.0*(1.0-np.clip(a_tr,0,100)/100.0)**1.5
    print(f"{len(train)} train / {len(val)} val rows  ({time.time()-t0:.0f}s)")

    def predict(sub):
        o=np.empty(len(sub))
        for i,r in enumerate(sub):
            try: o[i]=sim.simulate_mode_RO(r['smiles'],C_feed=r['c_feed'],pore_radius_nm=r['rp'],
                pressure_bar=r['press_bar'],membrane_zeta_mv=r['zeta'],solute_charge=r['charge'],
                contact_angle_deg=r['angle'],verbose=False)
            except: o[i]=100.0
        return o
    def report(tag,sub,a):
        p=predict(sub); e=np.abs(p-a); fail=a<50
        rec=100*(p[fail]<50).mean() if fail.sum() else float('nan')
        low=e[a<50].mean() if (a<50).sum() else float('nan')
        print("  %-8s MAE=%5.2f  bias=%+5.2f  low<50 MAE=%5.1f  FAIL-RECALL=%3.0f%%"%(tag,e.mean(),(p-a).mean(),low,rec))
        return e.mean(),rec
    def obj(v):
        sim.set_params(_vp(v)); p=predict(train); d=p-a_tr; e=np.abs(d)
        over=np.where(d>0,1.6,1.0)                 # penalise over-prediction (missed failures)
        loss=w_tr*over*np.where(e<25,e,25+0.3*(e-25))
        return float(loss.mean())

    print("\nBEFORE (balanced model):"); sim.n_quad=32
    report("train",train,a_tr); report("val",val,a_va)

    sim.n_quad=12
    de=differential_evolution(obj,BOUNDS,seed=1,maxiter=22,popsize=12,tol=1e-3,polish=False,disp=True)
    nm=minimize(obj,de.x,method='Nelder-Mead',options={'maxiter':300,'xatol':1e-3,'fatol':1e-3})
    best=nm.x if nm.fun<de.fun else de.x; fit=_vp(best)

    print("\nAFTER (failure-tuned model):"); sim.n_quad=32; sim.set_params(fit)
    report("train",train,a_tr); report("val",val,a_va)
    print("  params:", {k:round(v,4) for k,v in fit.items()})

    merged=dict(base); merged.update(fit)
    json.dump({"params":merged,"note":"failure-detection tuned (low-removal weighted)"},
              open("calibrated_params_failuredetect.json","w"), indent=2)
    print(f"\nSaved calibrated_params_failuredetect.json ({time.time()-t0:.0f}s)")

if __name__=="__main__": main()
