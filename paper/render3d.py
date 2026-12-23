"""Small signed-distance-field renderer used for the 3D geometry figures.

A scene is a list of parts. Each part is a dict with
  sdf(p)   -> distance from points p [N, 3]
  color    -> (3,) tuple, or a callable color(p) -> [N, 3]
  alpha    -> 1.0 for opaque parts; < 1 for glass-like parts, composited by depth
Lengths are whatever the caller uses (the paper uses nm), so relative sizes are true to scale.
"""

from __future__ import annotations

import math
import os

import numpy as np
import torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DRAFT = os.environ.get("R3D_DRAFT") == "1"  # quarter-resolution layout check


def T(x):
    return torch.as_tensor(np.asarray(x, dtype=np.float32), device=DEV)


def hexrgb(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple((int(h[i:i + 2], 16) / 255.0) ** 2.2 for i in (0, 2, 4))  # linear light


# ------------------------------------------------------------------ distance functions
def spheres(centers, radii, smooth: float = 0.0):
    c, r = T(centers).reshape(-1, 3), T(radii).reshape(-1)

    def f(p):
        d = torch.cdist(p, c) - r
        if smooth > 0:
            return -smooth * torch.logsumexp(-d / smooth, dim=1)
        return d.min(dim=1).values
    return f


def sphere_colors(centers, radii, colors):
    c, r, col = T(centers).reshape(-1, 3), T(radii).reshape(-1), T(colors).reshape(-1, 3)
    return lambda p: col[(torch.cdist(p, c) - r).argmin(dim=1)]


def box(center, half, rnd=0.0):
    c, h = T(center), T(half) - rnd

    def f(p):
        q = (p - c).abs() - h
        return q.clamp(min=0).norm(dim=1) + q.max(dim=1).values.clamp(max=0) - rnd
    return f


def capsule(a, b, r):
    a, b = T(a), T(b)

    def f(p):
        pa, ba = p - a, b - a
        t = ((pa @ ba) / (ba @ ba)).clamp(0, 1)
        return (pa - t[:, None] * ba).norm(dim=1) - r
    return f


def cone(a, b, r):
    """Cone with base radius r at a and tip at b (approximate distance)."""
    a, b = T(a), T(b)
    L = (b - a).norm()
    u = (b - a) / L

    def f(p):
        t = (p - a) @ u
        rad = (p - a - t[:, None] * u).norm(dim=1)
        side = (rad - r * (1 - t / L)) * float(L / torch.sqrt(L * L + r * r))
        return torch.maximum(side, torch.maximum(-t, t - L))
    return f


def zcyl(xy, r, z0=-1e3, z1=1e3):
    c = T(xy)

    def f(p):
        rad = (p[:, :2] - c).norm(dim=1) - r
        return torch.maximum(rad, torch.maximum(z0 - p[:, 2], p[:, 2] - z1))
    return f


def halfspace(n, d):
    """Points with n.p > d are outside."""
    n = T(n)
    n = n / n.norm()
    return lambda p: p @ n - d


def union(*fs):
    return lambda p: torch.stack([f(p) for f in fs]).min(dim=0).values


def inter(*fs):
    return lambda p: torch.stack([f(p) for f in fs]).max(dim=0).values


def minus(f, *gs):
    return lambda p: torch.maximum(f(p), -union(*gs)(p))


def gyroid(scale, thick):
    k = 2 * math.pi / scale

    def f(p):
        s, c = torch.sin(k * p), torch.cos(k * p)
        g = s[:, 0] * c[:, 1] + s[:, 1] * c[:, 2] + s[:, 2] * c[:, 0]
        return (g.abs() - thick) / (1.8 * k)
    return f


def arrow(a, b, r=0.03, head=2.6, frac=0.28):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = b - (b - a) * frac
    return union(capsule(a, m, r), cone(m, b, r * head))


# ------------------------------------------------------------------ camera and shading
class Camera:
    def __init__(self, target, az, el, dist, fov=26.0, size=(1500, 1000)):
        self.w, self.h = size
        az, el = math.radians(az), math.radians(el)
        self.t = np.asarray(target, float)
        self.fwd = -np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        self.eye = self.t - dist * self.fwd
        self.right = np.cross(self.fwd, [0, 0, 1.0])
        self.right /= np.linalg.norm(self.right)
        self.up = np.cross(self.right, self.fwd)
        self.f = 1.0 / math.tan(math.radians(fov) / 2)

    def rays(self, ss):
        w, h = self.w * ss, self.h * ss
        y, x = torch.meshgrid(torch.arange(h, device=DEV), torch.arange(w, device=DEV), indexing="ij")
        u = (2 * (x.reshape(-1) + 0.5) / w - 1) * self.w / self.h
        v = 1 - 2 * (y.reshape(-1) + 0.5) / h
        d = u[:, None] * T(self.right) + v[:, None] * T(self.up) + self.f * T(self.fwd)
        return d / d.norm(dim=1, keepdim=True)

    def project(self, p):
        """World point -> pixel (x, y) in the final image."""
        q = np.asarray(p, float) - self.eye
        z = q @ self.fwd
        return (self.w / 2 + self.f * (q @ self.right) / z * self.h / 2,
                self.h / 2 - self.f * (q @ self.up) / z * self.h / 2)


def _march(parts, eye, dirs, near, far, steps, eps):
    n = len(dirs)
    t = torch.full((n,), near, device=DEV)
    hit = torch.zeros(n, dtype=torch.bool, device=DEV)
    live = torch.arange(n, device=DEV)
    for _ in range(steps):
        d = torch.stack([q["sdf"](eye + t[live, None] * dirs[live]) for q in parts]).min(dim=0).values
        done = d < eps
        hit[live[done]] = True
        t[live[~done]] += 0.82 * d[~done]
        live = live[~done]
        live = live[t[live] < far]
        if len(live) == 0:
            break
    return t, hit


def _shade(parts, shadow_parts, p, dirs, light, eps, amb, spec):
    d = torch.stack([q["sdf"](p) for q in parts])
    which = d.argmin(dim=0)
    field = lambda x: torch.stack([q["sdf"](x) for q in parts]).min(dim=0).values
    e = torch.eye(3, device=DEV) * eps * 2.5
    nrm = torch.stack([field(p + e[i]) - field(p - e[i]) for i in range(3)], dim=1)
    nrm = nrm / nrm.norm(dim=1, keepdim=True).clamp(min=1e-9)
    col = torch.zeros_like(p)
    for i, q in enumerate(parts):
        m = which == i
        if m.any():
            c = q["color"]
            col[m] = c(p[m]) if callable(c) else T(c).expand(int(m.sum()), 3)
    scene = lambda x: torch.stack([q["sdf"](x) for q in shadow_parts]).min(dim=0).values
    L = T(light) / T(light).norm()
    # soft shadow
    sh = torch.ones(len(p), device=DEV)
    t = torch.full((len(p),), eps * 14, device=DEV)
    for _ in range(36):
        h = scene(p + nrm * eps * 4 + t[:, None] * L)
        sh = torch.minimum(sh, (9.0 * h / t).clamp(0, 1))
        t = t + h.clamp(min=eps * 6, max=0.5)
    # ambient occlusion
    ao = torch.ones(len(p), device=DEV)
    for k in range(1, 6):
        s = amb * k / 5
        ao = ao - (s - scene(p + nrm * s)).clamp(min=0) / amb * (0.55 / 2 ** (k - 1)) * 1.6
    ao = ao.clamp(0.15, 1)
    diff = (nrm @ L).clamp(min=0) * sh
    fill = (nrm @ (T([-0.6, 0.5, 0.25]) / 0.82)).clamp(min=0)
    sky = 0.5 + 0.5 * nrm[:, 2]
    H = L - dirs
    H = H / H.norm(dim=1, keepdim=True)
    sp = (nrm @ H.T if False else (nrm * H).sum(1)).clamp(min=0) ** 60 * sh
    lin = col * (0.95 * diff + 0.18 * fill + (0.30 + 0.26 * sky) * ao)[:, None] + spec * sp[:, None]
    facing = (nrm * -dirs).sum(1).clamp(0, 1)
    return lin, facing


def render(parts, cam, *, light=(0.5, -0.75, 1.0), ss=2, eps=8e-4, far=60.0, near=0.1,
           steps=220, amb=0.35, spec=0.22, bg=(1.0, 1.0, 1.0), chunk=350_000) -> np.ndarray:
    """Return an sRGB uint8 image. Glass parts are drawn over the opaque scene."""
    solid = [q for q in parts if q.get("alpha", 1.0) >= 1.0]
    glass = [q for q in parts if q.get("alpha", 1.0) < 1.0]
    if DRAFT:
        small = Camera.__new__(Camera)
        small.__dict__.update(cam.__dict__, w=cam.w // 2, h=cam.h // 2)
        full, cam, ss, steps = cam, small, 1, 120
    dirs, eye = cam.rays(ss), T(cam.eye)
    img = T(bg).expand(len(dirs), 3).clone()
    with torch.no_grad():
        for s in range(0, len(dirs), chunk):
            d = dirs[s:s + chunk]
            out = img[s:s + chunk]
            depth = torch.full((len(d),), 1e9, device=DEV)
            if solid:
                t, hit = _march(solid, eye, d, near, far, steps, eps)
                if hit.any():
                    p = eye + t[hit, None] * d[hit]
                    out[hit] = _shade(solid, solid, p, d[hit], light, eps, amb, spec)[0]
                    depth[hit] = t[hit]
            layers = []
            for q in glass:
                t, hit = _march([q], eye, d, near, far, steps, eps)
                layers.append((q, t, hit & (t < depth)))
            if layers:
                order = torch.stack([torch.where(h, t, torch.full_like(t, -1.0)) for _, t, h in layers])
                rank = order.argsort(dim=0, descending=True)
                for r in range(len(layers)):
                    for i, (q, t, h) in enumerate(layers):
                        m = h & (rank[r] == i)
                        if m.any():
                            p = eye + t[m, None] * d[m]
                            c, face = _shade([q], solid or [q], p, d[m], light, eps, amb, spec)
                            a = (q["alpha"] + (1 - q["alpha"]) * 0.55 * (1 - face) ** 2.2)[:, None]
                            out[m] = a * c + (1 - a) * out[m]
            img[s:s + chunk] = out
    img = img.reshape(cam.h * ss, cam.w * ss, 3).permute(2, 0, 1)[None]
    img = torch.nn.functional.avg_pool2d(img, ss)[0].permute(1, 2, 0)
    out = (img.clamp(0, 1) ** (1 / 2.2) * 255).round().byte().cpu().numpy()
    return out.repeat(2, 0).repeat(2, 1) if DRAFT else out


# ------------------------------------------------------------------ molecules
_VDW = {1: 0.110, 6: 0.170, 7: 0.155, 8: 0.152, 9: 0.147, 16: 0.180, 17: 0.175, 35: 0.185}  # nm
_CPK = {1: "#f2f2f2", 6: "#4a4f57", 7: "#3b6fd1", 8: "#d8392f", 9: "#54b85a", 16: "#e3b71c",
        17: "#3aa657", 35: "#9a3b26"}


def molecule(smiles: str, seed: int = 7):
    """Lowest-energy MMFF conformer in nm, principal axis along z, centred on its centroid."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    ids = AllChem.EmbedMultipleConfs(m, 24, randomSeed=seed)
    res = AllChem.MMFFOptimizeMoleculeConfs(m, maxIters=2000)
    best = min(ids, key=lambda i: res[i][1])
    xyz = m.GetConformer(best).GetPositions() / 10.0
    xyz = xyz - xyz.mean(0)
    _, _, vt = np.linalg.svd(xyz, full_matrices=False)
    xyz = xyz @ np.stack([vt[1], vt[2], vt[0]]).T
    z = [a.GetAtomicNum() for a in m.GetAtoms()]
    return xyz, np.array([_VDW[k] for k in z]), np.array([hexrgb(_CPK[k]) for k in z])


def mol_part(mol, shift=(0, 0, 0), R=None, scale=1.0, **kw):
    xyz, r, col = mol
    q = (xyz @ R.T if R is not None else xyz) + np.asarray(shift, float)
    return dict(sdf=spheres(q, r * scale), color=sphere_colors(q, r * scale, col), **kw)


def rot(axis, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
            "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]
