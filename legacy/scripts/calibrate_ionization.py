"""Recalibrate the charge-coupled parameters with Henderson-Hasselbalch active.

Adding pH-dependent speciation turns the integer solute charge into a fractional
one, which shifts the Donnan / dielectric balance. This refits the parameters that
couple to charge (plus reject_gain) so the new equation is properly integrated,
using each row's pKa1 and pH. Molecule-disjoint split; balanced MAE objective.
"""
import os, sys, json, time
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize
from simulate_removal import OmniMembraneSimulator

COL = {'smiles':'SMILES','mw':'Compound Mw (g/mol)','charge':'Compound charge',
       'rp':'MB pore radius rp (nm)','zeta':'MB zeta potential (mV)',
       'press':'Pressure (kPa)','conc':'Initial concentration of compound (mg/L)',
       'angle':'MB contact angle (°)','pka':'pKa1 ','ph':'pH','target':'Removal rate (%)'}
FIT = ["ion_hydration","donnan_scale","zeta_charge_scale","eps_pore","dipole_amp","reject_gain"]
BOUNDS = [(0.0,0.6),(0.1,3.0),(0.05,2.0),(10.0,80.0),(0.0,2.0),(0.30,1.20)]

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
            angle=_num(r.get(COL['angle'])),pka=_num(r.get(COL['pka'])),ph=_num(r.get(COL['ph']))))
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
    ch_tr=np.array([abs(r['charge'] or 0)>0 for r in train])
    ch_va=np.array([abs(r['charge'] or 0)>0 for r in val])
    print(f"{len(train)} train / {len(val)} val rows | charged: {ch_tr.sum()}/{ch_va.sum()} ({time.time()-t0:.0f}s)")

    def predict(sub):
        o=np.empty(len(sub))
        for i,r in enumerate(sub):
            try: o[i]=sim.simulate_mode_RO(r['smiles'],C_feed=r['c_feed'],pore_radius_nm=r['rp'],
                pressure_bar=r['press_bar'],membrane_zeta_mv=r['zeta'],solute_charge=r['charge'],
                contact_angle_deg=r['angle'],pka=r['pka'],pH=r['ph'],verbose=False)
            except: o[i]=100.0
        return o
    def report(tag,sub,a,chmask):
        p=predict(sub); e=np.abs(p-a)
        cm=e[chmask].mean() if chmask.sum() else float('nan')
        print("  %-6s MAE=%5.2f  bias=%+5.2f  charged-MAE=%5.2f"%(tag,e.mean(),(p-a).mean(),cm))
        return e.mean()
    def obj(v):
        sim.set_params(dict(zip(FIT,v))); p=predict(train); e=np.abs(p-a_tr)
        return float(np.mean(np.where(e<25,e,25+0.3*(e-25))))

    print("\nBEFORE (HH active, un-refit charge params):"); sim.n_quad=32
    report("train",train,a_tr,ch_tr); report("val",val,a_va,ch_va)

    sim.n_quad=12
    de=differential_evolution(obj,BOUNDS,seed=1,maxiter=22,popsize=12,tol=1e-3,polish=False,disp=True)
    nm=minimize(obj,de.x,method='Nelder-Mead',options={'maxiter':300,'xatol':1e-3,'fatol':1e-3})
    best=nm.x if nm.fun<de.fun else de.x; fit=dict(zip(FIT,[float(x) for x in best]))

    print("\nAFTER (charge params refit with HH):"); sim.n_quad=32; sim.set_params(fit)
    report("train",train,a_tr,ch_tr); report("val",val,a_va,ch_va)
    print("  params:", {k:round(v,4) for k,v in fit.items()})

    merged=dict(base); merged.update(fit)
    json.dump({"params":merged,"note":"charge params refit with Henderson-Hasselbalch ionization"},
              open("calibrated_params.json","w"), indent=2)
    print(f"\nSaved calibrated_params.json ({len(merged)} params, {time.time()-t0:.0f}s)")

if __name__=="__main__": main()
