"""Fast focused fit of the hydrophobic-bypass parameters.

Starts from the existing 14-param calibration and fits only the 4 coefficients the
bypass touches (hydro_gain, hydro_logp, hydro_size, and reject_gain, which re-balances
now that the bypass adds its own leakage).  Cheap because everything else is frozen.
"""
import os, sys, json, time
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize
from simulate_removal import OmniMembraneSimulator

COL = {'smiles':'SMILES','mw':'Compound Mw (g/mol)','charge':'Compound charge',
       'rp':'MB pore radius rp (nm)','zeta':'MB zeta potential (mV)',
       'press':'Pressure (kPa)','conc':'Initial concentration of compound (mg/L)',
       'target':'Removal rate (%)'}
COL['angle']='MB contact angle (°)'
# hydro_gain spans several decades of sensitivity, so it is fitted in log10 space.
# hydro_wet couples the bypass to membrane hydrophobicity (contact angle) -- the
# per-row membrane signal that molecular features alone could not provide.
FIT = ["hydro_gain","hydro_logp","hydro_size","hydro_wet","reject_gain"]
BOUNDS = [(-4.0,-0.3),(0.3,3.0),(0.30,0.80),(-2.0,2.0),(0.30,1.50)]  # 1st = log10(hydro_gain)

def _vec_to_params(v):
    return {"hydro_gain":10.0**v[0], "hydro_logp":v[1], "hydro_size":v[2],
            "hydro_wet":v[3], "reject_gain":v[4]}

def _num(v,d=None):
    try:
        f=float(v); return d if np.isnan(f) else f
    except: return d

def main():
    t0=time.time()
    base=json.load(open('calibrated_params_21.json'))['params']  # second-wave fit as base
    df=pd.read_excel('Nature paper.xlsx',header=1).dropna(subset=[COL['smiles'],COL['target']])
    rows=[]
    for _,r in df.iterrows():
        actual=_num(r[COL['target']]);
        if actual is None: continue
        mw=_num(r.get(COL['mw']),200) or 200; conc=_num(r.get(COL['conc']),10) or 10
        press=_num(r.get(COL['press']))
        rows.append(dict(smiles=str(r[COL['smiles']]),actual=actual,c_feed=max(conc/mw,1e-3),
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
    print(f"{len(train)} train / {len(val)} val rows  ({time.time()-t0:.0f}s)")

    def predict(sub):
        o=np.empty(len(sub))
        for i,r in enumerate(sub):
            try: o[i]=sim.simulate_mode_RO(r['smiles'],C_feed=r['c_feed'],pore_radius_nm=r['rp'],
                pressure_bar=r['press_bar'],membrane_zeta_mv=r['zeta'],solute_charge=r['charge'],
                contact_angle_deg=r['angle'],verbose=False)
            except: o[i]=100.0
        return o
    def mets(sub,a):
        p=predict(sub); e=np.abs(p-a)
        return e.mean(),np.sqrt((e**2).mean()),(p-a).mean(),1-((a-p)**2).sum()/((a-a.mean())**2).sum()
    def obj(v):
        sim.set_params(_vec_to_params(v)); p=predict(train); e=np.abs(p-a_tr)
        return float(np.mean(np.where(e<25,e,25+0.3*(e-25))))

    sim.n_quad=32; sim.set_params(base)  # base = bypass off (hydro_gain=0)
    b_tr,b_va=mets(train,a_tr),mets(val,a_va)
    print("BEFORE (bypass off): train MAE=%.2f val MAE=%.2f val bias=%+.2f"%(b_tr[0],b_va[0],b_va[2]))

    sim.n_quad=12
    de=differential_evolution(obj,BOUNDS,seed=1,maxiter=25,popsize=12,tol=1e-3,polish=False,disp=True)
    nm=minimize(obj,de.x,method='Nelder-Mead',options={'maxiter':300,'xatol':1e-3,'fatol':1e-3})
    best=nm.x if nm.fun<de.fun else de.x
    fit={k:float(x) for k,x in _vec_to_params(best).items()}

    sim.n_quad=32; sim.set_params(fit)
    f_tr,f_va=mets(train,a_tr),mets(val,a_va)
    print("\nAFTER  (bypass fit): train MAE=%.2f val MAE=%.2f val bias=%+.2f"%(f_tr[0],f_va[0],f_va[2]))
    for k in FIT: print("  %-12s %s -> %.4g"%(k,base.get(k,'(new)'),fit[k]))

    merged=dict(base); merged.update(fit)
    json.dump({"params":merged,"metrics":{"before":{"train":b_tr,"val":b_va},
        "after":{"train":f_tr,"val":f_va}},"note":"14-param base + focused bypass fit",
        "seconds":round(time.time()-t0,1)}, open("calibrated_params.json","w"), indent=2)
    print(f"\nSaved calibrated_params.json ({len(merged)} params, {time.time()-t0:.0f}s)")

if __name__=="__main__": main()
