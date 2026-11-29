"""Chemical identity repair, RDKit descriptors, PFAS detection, and SI diffusivity harmonization."""

from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

from heatdraft.constants import BOLTZMANN, CM2_S_TO_M2_S, MU_WATER_25, T_REF_K

# Verified canonical SMILES repairs for the corrupted entries in Nature paper.xlsx
# (Audit DG-4: Bromoform, 14 missing-F PFOS, 7 bad Hydrocortisone, Phenylalanine,
# Chlortoluron, Diuron, Heptafluorobutyric acid, Diatrizoate, 1 Benzylalcohol,
# 1 Trichloroacetic acid, 1 Urea).
VERIFIED_SMILES_REPAIRS: dict[str, str] = {
    "bromoform": "BrC(Br)Br",
    "perfluorooctane sulfonate": "O=S(=O)(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
    "pfos": "O=S(=O)(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
    "hydrocortisone": "C[C@]12C[C@H](O)[C@H]3[C@@H](CCC4=CC(=O)CC[C@@]43C)[C@@H]1CC[C@]2(O)C(=O)CO",
    "phenylalanine": "N[C@@H](Cc1ccccc1)C(=O)O",
    "chlortoluron": "Cc1cc(NC(=O)N(C)C)ccc1Cl",
    "diuron": "CN(C)C(=O)Nc1ccc(Cl)c(Cl)c1",
    "heptafluorobutyric acid": "O=C(O)C(F)(F)C(F)(F)C(F)(F)F",
    "diatrizoate": "CC(=O)Nc1c(I)c(NC(C)=O)c(I)c(C(=O)O)c1I",
    "benzylalcohol": "OCc1ccccc1",
    "benzyl alcohol": "OCc1ccccc1",
    "trichloroacetic acid": "O=C(O)C(Cl)(Cl)Cl",
    "urea": "NC(N)=O",
}

# Known synonym normalization (Audit C.4)
COMPOUND_SYNONYMS: dict[str, str] = {
    "phenazone": "Antipyrine",
    "isopropylantipyrine": "Propyphenazone",
    "benzylalcohol": "Benzyl alcohol",
}

# Approximate LeBas / McGowan atomic volume increments (cm^3/mol) for Hayduk-Laudie V_b
_LEBAS_ATOMIC_VOL: dict[int, float] = {
    1: 3.7,    # H
    6: 14.8,   # C
    7: 15.6,   # N
    8: 7.4,    # O
    9: 8.7,    # F
    15: 27.0,  # P
    16: 25.6,  # S
    17: 24.6,  # Cl
    35: 27.0,  # Br
    53: 37.0,  # I
}


def normalize_compound_name(name: str) -> str:
    """Fix unicode ligatures (e.g. 'per\ufb02uorooctane' -> 'perfluorooctane') and whitespace."""
    norm = unicodedata.normalize("NFKC", str(name)).strip()
    low = norm.lower()
    return COMPOUND_SYNONYMS.get(low, norm)


def _strip_salts_hydrates(mol: Chem.Mol) -> Chem.Mol:
    """Keep the largest organic/heavy-atom fragment (removes .O hydrates, .Cl, .[Na+])."""
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if len(frags) == 1:
        return frags[0]
    return max(frags, key=lambda m: (m.GetNumHeavyAtoms(), Descriptors.MolWt(m)))


def _largest_cf2_chain(mol: Chem.Mol) -> int:
    """Count the largest contiguous chain of CF2/CF3 carbons (Audit N29)."""
    cf_atoms: set[int] = set()
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 6:
            continue
        n_f = sum(1 for nb in atom.GetNeighbors() if nb.GetAtomicNum() == 9)
        if n_f >= 2:
            cf_atoms.add(atom.GetIdx())
    if not cf_atoms:
        return 0
    best = 0
    seen: set[int] = set()
    for start in cf_atoms:
        if start in seen:
            continue
        stack = [start]
        comp = 0
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            comp += 1
            for nb in mol.GetAtomWithIdx(cur).GetNeighbors():
                idx = nb.GetIdx()
                if idx in cf_atoms and idx not in seen:
                    stack.append(idx)
        best = max(best, comp)
    return best


def _pfas_headgroup(mol: Chem.Mol, is_pfas: bool) -> str:
    if not is_pfas:
        return "none"
    if mol.HasSubstructMatch(Chem.MolFromSmarts("S(=O)(=O)[O,O-]")):
        return "sulfonate"
    if mol.HasSubstructMatch(Chem.MolFromSmarts("S(=O)(=O)N")):
        return "sulfonamide"
    if mol.HasSubstructMatch(Chem.MolFromSmarts("C(=O)[O,O-]")):
        return "carboxylate"
    if mol.HasSubstructMatch(Chem.MolFromSmarts("[#6]-O-[#6]")):
        return "ether"
    return "other_pfas"


def estimate_lebas_molar_volume_cm3_mol(mol: Chem.Mol) -> float:
    """Estimate normal boiling-point molar volume V_b [cm^3/mol] via LeBas increments."""
    mol_h = Chem.AddHs(mol)
    vol = 0.0
    for atom in mol_h.GetAtoms():
        vol += _LEBAS_ATOMIC_VOL.get(atom.GetAtomicNum(), 15.0)
    # Ring corrections (LeBas: -6 cm^3/mol per 6-ring, -11.5 per 5-ring)
    for ring in mol.GetRingInfo().AtomRings():
        vol -= 6.0 if len(ring) >= 6 else 11.5
    return max(vol, 18.0)


@dataclass(frozen=True)
class ChemRecord:
    canonical_smiles: str
    inchikey: str
    mw_g_mol: float
    molar_volume_cm3_mol: float
    crippen_logp: float
    tpsa_a2: float
    is_pfas: bool
    pfas_n_cf2: int
    pfas_headgroup: str
    smiles_repaired: bool
    identity_valid: bool


def resolve_chemistry(
    compound_name: str,
    raw_smiles: str | None,
    reported_mw: float | None = None,
    *,
    allow_repair: bool = True,
) -> ChemRecord:
    """Validate, optionally repair known corruptions, strip hydrates, and compute RDKit descriptors."""
    norm_name = normalize_compound_name(compound_name)
    name_key = norm_name.lower()

    smi_str = str(raw_smiles).strip() if raw_smiles is not None and raw_smiles == raw_smiles else ""
    mol = Chem.MolFromSmiles(smi_str) if smi_str else None
    repaired = False

    if mol is not None:
        mol = _strip_salts_hydrates(mol)

    # Check whether this row matches a known corrupted compound in Nature paper.xlsx
    needs_repair = False
    if allow_repair and name_key in VERIFIED_SMILES_REPAIRS:
        target_mol = Chem.MolFromSmiles(VERIFIED_SMILES_REPAIRS[name_key])
        target_ik = Chem.MolToInchiKey(target_mol)[:14]  # connectivity layer
        if mol is None or Chem.MolToInchiKey(mol)[:14] != target_ik:
            needs_repair = True
            mol = target_mol
            repaired = True

    if mol is None:
        return ChemRecord(
            canonical_smiles="",
            inchikey="",
            mw_g_mol=float(reported_mw) if reported_mw and reported_mw == reported_mw else float("nan"),
            molar_volume_cm3_mol=float("nan"),
            crippen_logp=float("nan"),
            tpsa_a2=float("nan"),
            is_pfas=False,
            pfas_n_cf2=0,
            pfas_headgroup="none",
            smiles_repaired=False,
            identity_valid=False,
        )

    mw_smi = float(Descriptors.MolWt(mol))
    identity_valid = True
    if reported_mw is not None and math.isfinite(float(reported_mw)) and float(reported_mw) > 0:
        rep = float(reported_mw)
        # Allow minor hydrate/salt discrepancy on non-repaired rows if within 10% or 20 Da
        if not repaired and abs(mw_smi - rep) > max(20.0, 0.10 * rep):
            identity_valid = False

    can_smi = Chem.MolToSmiles(mol, canonical=True)
    ik = Chem.MolToInchiKey(mol)
    v_b = estimate_lebas_molar_volume_cm3_mol(mol)
    n_cf2 = _largest_cf2_chain(mol)
    is_pfas = n_cf2 >= 3

    return ChemRecord(
        canonical_smiles=can_smi,
        inchikey=ik,
        mw_g_mol=mw_smi,
        molar_volume_cm3_mol=v_b,
        crippen_logp=float(Descriptors.MolLogP(mol)),
        tpsa_a2=float(rdMolDescriptors.CalcTPSA(mol)),
        is_pfas=is_pfas,
        pfas_n_cf2=n_cf2,
        pfas_headgroup=_pfas_headgroup(mol, is_pfas),
        smiles_repaired=repaired,
        identity_valid=identity_valid,
    )


def hayduk_laudie_d25_m2_s(molar_volume_cm3_mol: float, mu_pa_s: float = MU_WATER_25) -> float:
    """Hayduk-Laudie bulk aqueous diffusivity at 25 C in SI [m^2/s] (Audit N25).

    D [cm^2/s] = 13.26e-5 / (mu_cP^1.14 * V_b^0.589), then * 1e-4 -> m^2/s.
    """
    mu_cp = mu_pa_s * 1.0e3  # 1 Pa s = 1000 cP
    d_cm2_s = 13.26e-5 / ((mu_cp ** 1.14) * (max(molar_volume_cm3_mol, 10.0) ** 0.589))
    return d_cm2_s * CM2_S_TO_M2_S


def harmonize_diffusivity_si(
    reported_d_raw: float | None,
    molar_volume_cm3_mol: float,
) -> tuple[float, str]:
    """Harmonize Nature paper.xlsx diffusivity into SI [m^2/s] (Audit DG-5, N34).

    Detects the two unit populations stored under 'Diffusion coefficient (cm2·s-1)':
      - Population A (~1e-10 .. 1e-8): already in m^2/s (mislabeled cm^2/s)
      - Population B (~1e-6 .. 1e-4): actually in cm^2/s (multiply by 1e-4 -> m^2/s)
    Cross-checks against Hayduk-Laudie; rejects values > 3x off and falls back to HL.
    """
    d_hl = hayduk_laudie_d25_m2_s(molar_volume_cm3_mol)
    if reported_d_raw is None or not math.isfinite(float(reported_d_raw)) or float(reported_d_raw) <= 0:
        return d_hl, "hayduk_laudie"

    val = float(reported_d_raw)
    # Candidate 1: val was truly cm^2/s -> convert to m^2/s
    cand_cm2 = val * CM2_S_TO_M2_S
    # Candidate 2: val was already m^2/s
    cand_m2 = val

    ratio_cm2 = max(cand_cm2 / d_hl, d_hl / cand_cm2)
    ratio_m2 = max(cand_m2 / d_hl, d_hl / cand_m2)

    if ratio_cm2 <= ratio_m2 and ratio_cm2 <= 3.0:
        return cand_cm2, "measured_cm2_s"
    if ratio_m2 < ratio_cm2 and ratio_m2 <= 3.0:
        return cand_m2, "measured_m2_s_fixed"
    return d_hl, "hayduk_laudie_override"


def stokes_einstein_radius_m(d_m2_s: float, temp_k: float = T_REF_K, mu_pa_s: float = MU_WATER_25) -> float:
    """Stokes-Einstein hydrated radius r_s = k_B T / (6 pi mu D) [m]."""
    return (BOLTZMANN * temp_k) / (6.0 * math.pi * mu_pa_s * d_m2_s)
