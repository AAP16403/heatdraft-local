"""Chemical identity repair, RDKit descriptors, PFAS detection, and SI diffusivity harmonization."""

from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

_UNCHARGER = rdMolStandardize.Uncharger()


def _parse_smiles_quiet(smi: str) -> Chem.Mol | None:
    """Parse SMILES without RDKit's spurious detached-[H+] stderr warnings (P-080)."""
    RDLogger.DisableLog("rdApp.warning")
    try:
        return Chem.MolFromSmiles(smi)
    finally:
        RDLogger.EnableLog("rdApp.warning")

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
    "benzyl alcohol": "OCc1ccccc1",
    "trichloroacetic acid": "O=C(O)C(Cl)(Cl)Cl",
    "urea": "NC(N)=O",
    # Wang et al. (2024) compilation: perfluorinated acids written without fluorine (molar mass column has the same error)
    "pfoa": "O=C(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
    "perfluorohexanoate": "O=C(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
    "perfluorononanoate": "O=C(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
    "perfluorodecanoate": "O=C(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
    "perfluorobutane sulfonate": "O=S(=O)(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
    "perfluorohexane sulfonate": "O=S(=O)(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
    "antipyrine": "Cc1cc(=O)n(-c2ccccc2)n1C",
    "diphenylaminosulfonic acid": "O=S(=O)(O)c1ccc(Nc2ccccc2)cc1",
    "n-nitrosomethylethylamine": "CCN(C)N=O",
}

# Known synonym normalization (P-079: covers active cross-corpus spelling/synonym collisions)
COMPOUND_SYNONYMS: dict[str, str] = {
    "phenazone": "Antipyrine",
    "isopropylantipyrine": "Propyphenazone",
    "benzylalcohol": "Benzyl alcohol",
    "propanolol": "Propranolol",
    "perfluorooctane sulfonate": "PFOS",
    "perfluorooctanesulfonic acid": "PFOS",
    "perfluorooctanoic acid": "PFOA",
    "perfluorooctanoate": "PFOA",
}

# LeBas (1915) / Poling-Prausnitz-O'Connell (Table 11-3) atomic volume increments [cm^3/mol]
_LEBAS_ATOMIC_VOL: dict[int, float] = {
    1: 3.7,    # H
    5: 18.0,   # B
    6: 14.8,   # C
    7: 15.6,   # N (double-bonded / aromatic / tertiary default; primary=10.5, secondary=12.0 handled below)
    8: 7.4,    # O (carbonyl / alcohol default; ether/ester=9.9, acid-OH=12.0 handled below)
    9: 8.7,    # F
    14: 32.0,  # Si
    15: 27.0,  # P
    16: 25.6,  # S
    17: 24.6,  # Cl
    35: 27.0,  # Br
    53: 37.0,  # I
}
_LEBAS_RING_DECREMENT: dict[int, float] = {
    3: 6.0,    # 3-membered ring
    4: 8.5,    # 4-membered ring (e.g. beta-lactam)
    5: 11.5,   # 5-membered ring
    6: 15.0,   # 6-membered ring (benzene=-15, naphthalene=-30, anthracene=-45)
}


def normalize_compound_name(name: str | None) -> str:
    """Fix unicode ligatures (e.g. 'per\ufb02uorooctane' -> 'perfluorooctane'), collapse spaces, and map synonyms (P-079)."""
    if name is None or (isinstance(name, float) and not math.isfinite(name)):
        return ""
    raw = str(name)
    if raw.strip().lower() in {"", "nan", "none"}:
        return ""
    norm = " ".join(unicodedata.normalize("NFKC", raw).split())
    low = norm.lower()
    return COMPOUND_SYNONYMS.get(low, norm)


def _strip_salts_hydrates(mol: Chem.Mol) -> Chem.Mol:
    """Strip counterions/hydrates, prefer organic analyte over inorganic counterions, and neutralize (P-073)."""
    raw_frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    valid_frags: list[Chem.Mol] = []
    for frag in raw_frags:
        try:
            Chem.SanitizeMol(frag)
            valid_frags.append(frag)
        except Exception:
            continue
    if not valid_frags:
        chosen = mol
    elif len(valid_frags) == 1:
        chosen = valid_frags[0]
    else:
        # Prefer carbon-containing organic fragments over inorganic counterions (e.g. PF6-, SO4^2-, I-)
        organic = [
            m for m in valid_frags if any(a.GetAtomicNum() == 6 for a in m.GetAtoms())
        ]
        pool = organic if organic else valid_frags
        chosen = max(pool, key=lambda m: (m.GetNumHeavyAtoms(), Descriptors.MolWt(m)))

    try:
        uncharged = _UNCHARGER.uncharge(chosen)
        Chem.SanitizeMol(uncharged)
        return uncharged
    except Exception:
        return chosen


_SMARTS_ULTRASHORT_PFAS = Chem.MolFromSmarts("[CX4](F)(F)(F)[$(C(=O)[OX2H1,OX1-]),$(S(=O)(=O)[OX2H1,OX1-])]")


def _largest_cf2_chain(mol: Chem.Mol) -> int:
    """Longest fluorinated carbon chain length, supporting branched -CF- and ether -O- PFAS (P-072).

    Includes:
      - All -CF2- / -CF3 carbons (n_F >= 2)
      - Tertiary / vinylic -CF- carbons (n_F == 1) bonded (directly or via ether -O-) to another
        fluorinated carbon (excludes isolated aromatic C-F in fluoroquinolones like Ofloxacin).
    Bridges across non-aromatic ether -O- atoms linking two fluorinated carbons (HFPO-DA, DONA,
    PFMOPrA, PFMOBA) and computes the exact longest simple path of fluorinated carbons.
    """
    f_count: dict[int, int] = {
        atom.GetIdx(): sum(1 for nb in atom.GetNeighbors() if nb.GetAtomicNum() == 9)
        for atom in mol.GetAtoms()
        if atom.GetAtomicNum() == 6
    }
    cand: set[int] = {idx for idx, nf in f_count.items() if nf >= 2}
    changed = True
    while changed:
        changed = False
        for idx, nf in f_count.items():
            if idx in cand or nf != 1:
                continue
            atom = mol.GetAtomWithIdx(idx)
            for nb in atom.GetNeighbors():
                if nb.GetIdx() in cand:
                    cand.add(idx)
                    changed = True
                    break
                if nb.GetAtomicNum() == 8 and nb.GetDegree() == 2 and not nb.GetIsAromatic():
                    if any(o2.GetIdx() in cand for o2 in nb.GetNeighbors() if o2.GetIdx() != idx):
                        cand.add(idx)
                        changed = True
                        break
    if not cand:
        return 0

    adj: dict[int, set[int]] = {i: set() for i in cand}
    for i in cand:
        atom = mol.GetAtomWithIdx(i)
        for nb in atom.GetNeighbors():
            j = nb.GetIdx()
            if j in cand:
                adj[i].add(j)
            elif nb.GetAtomicNum() == 8 and nb.GetDegree() == 2 and not nb.GetIsAromatic():
                for o2 in nb.GetNeighbors():
                    k = o2.GetIdx()
                    if k != i and k in cand:
                        adj[i].add(k)

    # Exact longest simple path for typical PFAS (<=20 F-carbons); BFS diameter fallback for polymers
    if len(cand) > 20:
        best = 1
        for start in cand:
            dist = {start: 1}
            queue = [start]
            for u in queue:
                for v in adj[u]:
                    if v not in dist:
                        dist[v] = dist[u] + 1
                        queue.append(v)
            best = max(best, max(dist.values()))
        return best

    best = 0

    def _dfs(u: int, visited: set[int]) -> None:
        nonlocal best
        if len(visited) > best:
            best = len(visited)
        for v in adj[u]:
            if v not in visited:
                visited.add(v)
                _dfs(v, visited)
                visited.remove(v)

    for start in cand:
        _dfs(start, {start})
    return best


def _is_pfas_mol(mol: Chem.Mol, n_cf2: int) -> bool:
    """Detect PFAS: >= 2 fluorinated carbons in chain, or ultrashort C1 CF3-COOH / CF3-SO3H (P-072)."""
    if n_cf2 >= 2:
        return True
    if n_cf2 == 1 and _SMARTS_ULTRASHORT_PFAS is not None and mol.HasSubstructMatch(_SMARTS_ULTRASHORT_PFAS):
        return True
    return False


_SMARTS_PFAS_SULFONATE = Chem.MolFromSmarts("[#6][SX4](=O)(=O)[OX2H1,OX1-]")
_SMARTS_PFAS_SULFONAMIDE = Chem.MolFromSmarts("[#6][SX4](=O)(=O)[#7]")
_SMARTS_PFAS_PHOSPHONATE = Chem.MolFromSmarts("[#6][PX4](=O)([OX2H1,OX1-])[OX2H1,OX1-]")
_SMARTS_PFAS_PERFLUOROETHER = Chem.MolFromSmarts("[$([C](F))]-[OX2;H0;R0]-[$([C](F))]")
_SMARTS_PFAS_CARBOXYLATE = Chem.MolFromSmarts("[#6][CX3](=O)[OX2H1,OX1-]")


def _pfas_headgroup(mol: Chem.Mol, is_pfas: bool) -> str:
    """Classify PFAS headgroup via precompiled, chemically exact SMARTS (P-074)."""
    if not is_pfas:
        return "none"
    if _SMARTS_PFAS_SULFONATE is not None and mol.HasSubstructMatch(_SMARTS_PFAS_SULFONATE):
        return "sulfonate"
    if _SMARTS_PFAS_SULFONAMIDE is not None and mol.HasSubstructMatch(_SMARTS_PFAS_SULFONAMIDE):
        return "sulfonamide"
    if _SMARTS_PFAS_PHOSPHONATE is not None and mol.HasSubstructMatch(_SMARTS_PFAS_PHOSPHONATE):
        return "phosphonate"
    if _SMARTS_PFAS_PERFLUOROETHER is not None and mol.HasSubstructMatch(_SMARTS_PFAS_PERFLUOROETHER):
        return "ether"
    if _SMARTS_PFAS_CARBOXYLATE is not None and mol.HasSubstructMatch(_SMARTS_PFAS_CARBOXYLATE):
        return "carboxylate"
    return "other_pfas"


def _lebas_atom_increment(atom: Chem.Atom) -> float:
    """Exact LeBas (1915) / Poling-Prausnitz-O'Connell atomic increment [cm^3/mol] (P-071)."""
    z = atom.GetAtomicNum()
    if z == 8:
        # Distinguish =O / alcohol -OH (7.4), carboxylic acid -OH (12.0), ether/ester -O- (9.9)
        if atom.GetDegree() == 2:
            n_h = sum(1 for nb in atom.GetNeighbors() if nb.GetAtomicNum() == 1)
            if n_h == 0:
                return 9.9  # ether / ester -O-
            # Check if hydroxyl is attached to carbonyl C(=O)OH (carboxylic acid = 12.0)
            for nb in atom.GetNeighbors():
                if nb.GetAtomicNum() == 6:
                    for b in nb.GetBonds():
                        other = b.GetOtherAtom(nb)
                        if (
                            other.GetIdx() != atom.GetIdx()
                            and other.GetAtomicNum() == 8
                            and b.GetBondTypeAsDouble() >= 1.9
                        ):
                            return 12.0
        return 7.4
    if z == 7:
        # Distinguish primary amine -NH2 (10.5), secondary amine -NH- (12.0), aromatic/double/tertiary (15.6)
        if not atom.GetIsAromatic() and all(b.GetBondTypeAsDouble() < 1.5 for b in atom.GetBonds()):
            n_h = sum(1 for nb in atom.GetNeighbors() if nb.GetAtomicNum() == 1)
            if n_h >= 2:
                return 10.5
            if n_h == 1:
                return 12.0
        return 15.6
    return _LEBAS_ATOMIC_VOL.get(z, 15.0)


def estimate_lebas_molar_volume_cm3_mol(mol: Chem.Mol) -> float:
    """Estimate normal boiling-point molar volume V_b [cm^3/mol] via exact LeBas increments (P-071)."""
    mol_h = Chem.AddHs(mol)
    vol = 0.0
    for atom in mol_h.GetAtoms():
        vol += _lebas_atom_increment(atom)
    # Exact LeBas ring decrements (3-ring: -6.0, 4-ring: -8.5, 5-ring: -11.5, 6-ring: -15.0)
    for ring in mol.GetRingInfo().AtomRings():
        vol -= _LEBAS_RING_DECREMENT.get(len(ring), 0.0)
    return max(vol, 18.0)


# Precompiled RDKit SMARTS for deterministic acid/base functional-group classification (fixes P-013)
_ACID_SITE_SMARTS: tuple[Chem.Mol, ...] = tuple(
    p
    for p in (
        Chem.MolFromSmarts("[CX3](=O)[OX2H1]"),          # carboxylic acid
        Chem.MolFromSmarts("[SX4](=O)(=O)[OX2H1]"),      # sulfonic acid
        Chem.MolFromSmarts("[PX4](=O)[OX2H1]"),          # phosphonic / phosphoric -OH
        Chem.MolFromSmarts("[SX4](=O)(=O)[NX3;H1,H2]"),  # acidic sulfonamide
        Chem.MolFromSmarts("[OX2H1]c"),                  # phenol
        Chem.MolFromSmarts("c1nnn[nH]1"),                # tetrazole
        Chem.MolFromSmarts("[nH]1nn[c,n][c,n]1"),        # benzotriazole / triazole N-H
        Chem.MolFromSmarts("[CX3](=O)[NX3H1][CX3](=O)"), # imide / barbiturate
        Chem.MolFromSmarts("[SX2H1]"),                   # thiol
    )
    if p is not None
)
_BASE_SITE_SMARTS: tuple[Chem.Mol, ...] = tuple(
    p
    for p in (
        # Aliphatic & aniline amines (exclude amides, sulfonamides, ureas, hydrazines, aminal-sulfonamide rings)
        Chem.MolFromSmarts(
            "[NX3;H2,H1,H0;+0;!$(NC=O);!$(NS(=O)=O);!$(NC=S);!$(N=C);!$(N[N,O]);!$([n]);!$(NCNS(=O)=O)]"
        ),
        # Basic sp2 ring N (pyridine, imidazole, triazine) excluding N-N/N-O/N-S heterocycles & xanthines (caffeine)
        Chem.MolFromSmarts("[nX2;H0;+0;!$(n[n,o,s]);!$(n1cnc2c1[#7]c(=O)[#7]c2=O)]"),
        # Amidine / guanidine
        Chem.MolFromSmarts("[NX2]=C([NX3])"),
    )
    if p is not None
)
_ALIPHATIC_AMINE_SMARTS = Chem.MolFromSmarts(
    "[NX3;H2,H1,H0;+0;!$(NC=O);!$(NS(=O)=O);!$(NC=S);!$(N=C);!$(N[N,O]);!$([n]);!$(Nc);!$(NCNS(=O)=O)]"
)


# An ampholyte is a zwitterion between its two pKa values only if the acid is stronger than the conjugate acid of the base.
# That holds for a carboxylic, sulfonic or phosphonic acid with an aliphatic amine, amidine or guanidine (amino acids,
# fluoroquinolones, beta-lactams). It does not hold for sulfonamides, whose lower pKa belongs to the aniline.
_STRONG_ACID_SMARTS = tuple(Chem.MolFromSmarts(q) for q in ("[CX3](=O)[OX2H1,OX1-]", "[SX4](=O)(=O)[OX2H1,OX1-]", "[PX4](=O)[OX2H1,OX1-]", "[CX4](F)[SX4](=O)(=O)[NX3;H1,H2]"))
_STRONG_BASE_SMARTS = (_ALIPHATIC_AMINE_SMARTS, Chem.MolFromSmarts("[NX3][CX3]=[NX2;!$(N[#7,#8]);!$(NS)]"), Chem.MolFromSmarts("[CX4][NX4+]"))


def forms_zwitterion(mol: Chem.Mol) -> bool:
    return any(mol.HasSubstructMatch(p) for p in _STRONG_ACID_SMARTS) and any(mol.HasSubstructMatch(p) for p in _STRONG_BASE_SMARTS)


def classify_acid_base_type(mol: Chem.Mol | None) -> str:
    """Classify an RDKit molecule into its deterministic aqueous ionizable class (fixes P-013).

    Returns one of: 'neutral', 'acid', 'base', 'amphoteric' (zwitterion between its pKa values), 'ampholyte_neutral'
    (uncharged between them, e.g. sulfonamides), 'diacid', 'dibasic', 'unknown'.
    """
    if mol is None:
        return "unknown"
    acid_atoms: set[int] = set()
    for pat in _ACID_SITE_SMARTS:
        for match in mol.GetSubstructMatches(pat):
            acid_atoms.add(match[-1])
    base_atoms: set[int] = set()
    for pat in _BASE_SITE_SMARTS:
        for match in mol.GetSubstructMatches(pat):
            base_atoms.add(match[0])
    na, nb = len(acid_atoms), len(base_atoms)
    if na == 0 and nb == 0:
        return "neutral"
    if na >= 2 and nb == 0:
        return "diacid"
    if na >= 2 and nb >= 1:
        has_strong_base = _ALIPHATIC_AMINE_SMARTS is not None and mol.HasSubstructMatch(_ALIPHATIC_AMINE_SMARTS)
        return ("amphoteric" if forms_zwitterion(mol) else "ampholyte_neutral") if has_strong_base else "diacid"
    if na == 1 and nb >= 1:
        return "amphoteric" if forms_zwitterion(mol) else "ampholyte_neutral"
    if na == 1 and nb == 0:
        return "acid"
    if na == 0 and nb >= 2:
        return "dibasic"
    return "base"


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
    inchikey_14: str = ""
    acid_base_type: str = "unknown"


def _safe_finite_float(val: object) -> float:
    if val is None:
        return float("nan")
    try:
        x = float(val)  # type: ignore[arg-type]
        return x if math.isfinite(x) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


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
    rep_mw = _safe_finite_float(reported_mw)

    smi_str = str(raw_smiles).strip() if raw_smiles is not None and raw_smiles == raw_smiles else ""
    mol = _parse_smiles_quiet(smi_str) if smi_str else None
    mw_pre_strip: float | None = None
    repaired = False

    if mol is not None:
        mw_pre_strip = float(Descriptors.MolWt(mol))
        mol = _strip_salts_hydrates(mol)

    # Check whether this row matches a known corrupted compound in Nature paper.xlsx (P-081)
    if allow_repair and name_key in VERIFIED_SMILES_REPAIRS:
        target_mol = _parse_smiles_quiet(VERIFIED_SMILES_REPAIRS[name_key])
        if target_mol is not None:
            target_ik = Chem.MolToInchiKey(target_mol)[:14]  # connectivity layer
            if mol is None or Chem.MolToInchiKey(mol)[:14] != target_ik:
                mol = target_mol
                repaired = True

    if mol is None:
        return ChemRecord(
            canonical_smiles="",
            inchikey="",
            mw_g_mol=rep_mw,
            molar_volume_cm3_mol=float("nan"),
            crippen_logp=float("nan"),
            tpsa_a2=float("nan"),
            is_pfas=False,
            pfas_n_cf2=0,
            pfas_headgroup="none",
            smiles_repaired=False,
            identity_valid=False,
            inchikey_14="",
        )

    mw_smi = float(Descriptors.MolWt(mol))
    identity_valid = True
    # When repaired=True via hand-verified VERIFIED_SMILES_REPAIRS, the source SMILES (and
    # SMILES-derived reported_mw, e.g. es3c08523 PFOS MW=212.286 Da) is known to be corrupted;
    # the repaired RDKit structure is authoritative.
    if not repaired and math.isfinite(rep_mw) and rep_mw > 0.0:
        # Compare reported_mw against post-strip parent MW, pre-strip salt/hydrate MW,
        # and exact named counterion adducts when SMILES stores only the parent acid/base (P-069, P-075).
        tol = max(5.0, 0.10 * rep_mw)
        mw_diff = abs(mw_smi - rep_mw)
        if mw_pre_strip is not None:
            mw_diff = min(mw_diff, abs(mw_pre_strip - rep_mw))
        if mw_diff > tol:
            salt_deltas: list[float] = []
            if name_key.endswith("_k") or "potassium" in name_key:
                salt_deltas.append(38.090)   # K+ replacing H+ (39.098 - 1.008)
            if name_key.endswith("_na") or "sodium" in name_key:
                salt_deltas.append(21.982)   # Na+ replacing H+ (22.990 - 1.008)
            if name_key.endswith("_hcl") or "hydrochloride" in name_key:
                salt_deltas.append(36.461)   # + HCl
            if any(abs((mw_smi + d) - rep_mw) <= 5.0 for d in salt_deltas):
                mw_diff = 0.0
        if mw_diff > tol:
            identity_valid = False

    can_smi = Chem.MolToSmiles(mol, canonical=True)
    ik = Chem.MolToInchiKey(mol)
    v_b = estimate_lebas_molar_volume_cm3_mol(mol)
    n_cf2 = _largest_cf2_chain(mol)
    is_pfas = _is_pfas_mol(mol, n_cf2)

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
        inchikey_14=ik[:14],
        acid_base_type=classify_acid_base_type(mol),
    )


def hayduk_laudie_d25_m2_s(molar_volume_cm3_mol: float, mu_pa_s: float = MU_WATER_25) -> float:
    """Hayduk-Laudie bulk aqueous diffusivity at 25 C in SI [m^2/s] (Audit N25, P-077).

    D [cm^2/s] = 13.26e-5 / (mu_cP^1.14 * V_b^0.589), then * 1e-4 -> m^2/s.
    """
    if not math.isfinite(molar_volume_cm3_mol) or not math.isfinite(mu_pa_s) or mu_pa_s <= 0.0:
        return float("nan")
    mu_cp = mu_pa_s * 1.0e3  # 1 Pa s = 1000 cP
    v_safe = max(float(molar_volume_cm3_mol), 10.0)
    d_cm2_s = 13.26e-5 / ((mu_cp ** 1.14) * (v_safe ** 0.589))
    return d_cm2_s * CM2_S_TO_M2_S


def harmonize_diffusivity_si(
    reported_d_raw: float | None,
    molar_volume_cm3_mol: float,
) -> tuple[float, str]:
    """Harmonize Nature paper.xlsx diffusivity into SI [m^2/s] (Audit DG-5, N34).

    Detects the two unit populations stored under 'Diffusion coefficient (cm2·s-1)':
      - Population A (~1e-10 .. 1e-8): already in m^2/s (mislabeled cm^2/s)
      - Population B (~1e-6 .. 1e-4): actually in cm^2/s (multiply by 1e-4 -> m^2/s)
    Cross-checks against Hayduk-Laudie; rejects values > 1.75x off or exceeding the
    25 C liquid-water organic diffusion ceiling (2.2e-9 m^2/s, below water self-diffusion
    2.3e-9 m^2/s) and falls back to Hayduk-Laudie (P-070).
    """
    d_hl = hayduk_laudie_d25_m2_s(molar_volume_cm3_mol)
    val = _safe_finite_float(reported_d_raw)
    if not math.isfinite(d_hl) or not math.isfinite(val) or val <= 0.0:
        return d_hl, "hayduk_laudie"

    # Candidate 1: val was truly cm^2/s -> convert to m^2/s
    cand_cm2 = val * CM2_S_TO_M2_S
    # Candidate 2: val was already m^2/s
    cand_m2 = val

    max_ratio = 1.75
    max_organic_d_si = 2.2e-9  # m^2/s at 25 C (below water self-diffusion 2.3e-9)

    ratio_cm2 = max(cand_cm2 / d_hl, d_hl / cand_cm2)
    ratio_m2 = max(cand_m2 / d_hl, d_hl / cand_m2)

    if ratio_cm2 <= ratio_m2 and ratio_cm2 <= max_ratio and cand_cm2 <= max_organic_d_si:
        return cand_cm2, "measured_cm2_s"
    if ratio_m2 < ratio_cm2 and ratio_m2 <= max_ratio and cand_m2 <= max_organic_d_si:
        return cand_m2, "measured_m2_s_fixed"
    return d_hl, "hayduk_laudie_override"


def stokes_einstein_radius_m(d_m2_s: float, temp_k: float = T_REF_K, mu_pa_s: float = MU_WATER_25) -> float:
    """Stokes-Einstein hydrated radius r_s = k_B T / (6 pi mu D) [m] (P-078 guarded)."""
    if (
        not math.isfinite(d_m2_s)
        or not math.isfinite(temp_k)
        or not math.isfinite(mu_pa_s)
        or d_m2_s <= 0.0
        or temp_k <= 0.0
        or mu_pa_s <= 0.0
    ):
        return float("nan")
    return (BOLTZMANN * temp_k) / (6.0 * math.pi * mu_pa_s * d_m2_s)
