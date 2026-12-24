#!/usr/bin/env python3
"""Support-free head accessories for FDM (PLA) -> watertight STL, sizes in mm.

A companion to crown_generator.py: the same head measurements and the same smooth, "molten"
style, but every design is drawn to print in PLA with no supports:

  * one flat base on the build plate; nothing else starts in mid-air,
  * nothing with material above it is flatter than the slope limit (default 50 degrees),
  * every opening is closed at the top by a point (lancet, ogee, lozenge, teardrop),
  * nothing thinner than 0.8 mm, nothing load-bearing thinner than 2 mm.

Designs (--design):
  cathedral  closed gothic circlet standing on its own band
  masque     gothic half-mask, printed standing on its lower edge
  phantom    three-quarter lace mask over one side of the face, standing on its jaw edge
  eartip     leaf-veined elf ear tip, standing on its open rim
  antler     branching antler that slides onto a plain headband

  python supportfree_generator.py --design masque --out masque.stl --preview masque.png
  python supportfree_generator.py --design antler --help

Every build checks the finished mesh: overhang patches, loose local minima and wall thickness.
It ends with "printability: PASS" or "CHECK". See README_supportfree.md.
"""
import argparse
import math
import time
from dataclasses import dataclass, field, fields

import numpy as np

from crown_generator import Head, Sizes, build_field


def _f(default, help_):
    return field(default=default, metadata={"help": help_})


@dataclass
class Common:
    """Settings shared by all designs."""
    clearance: float = _f(1.5, "gap between the head and the inside of the piece (hair, comfort)")
    blend: float = _f(1.1, "smooth-union sharpness, 1/mm; lower = more webbed, molten look")
    min_slope: float = _f(50.0, "design limit: struts climb at least this steeply, degrees above horizontal")
    check_angle: float = _f(45.0, "overhang report: faces steeper than this past vertical count as overhangs")
    min_feature: float = _f(0.8, "nothing anywhere is thinner than this, mm (two 0.4 mm perimeters)")
    min_load: float = _f(2.0, "load-bearing parts are never thinner than this, mm")
    thin_margin: float = _f(0.3, "added to both minimums in the design, for smoothing and decimation")
    seed: int = _f(7, "random seed (designs with random growth)")
    voxel: float = _f(0.0, "mesh resolution (voxel size); 0 = automatic for the design")
    smooth: int = _f(6, "Taubin smoothing iterations")
    target_faces: int = _f(700000, "decimate to about this many triangles (0 = keep all)")


D = math.radians


# ----------------------------------------------------------------------------------------------
# 2D curve kit (x along the wall, z up). Every curve here climbs at least as steeply as asked.
def _arc(start, psi_a, psi_b, R, turn, n):
    """Arc from `start`, heading psi_a from vertical (+ = toward +x) to psi_b; turn=+1 bends toward +x."""
    pa, pb = D(psi_a), D(psi_b)
    ps = np.linspace(pa, pb, max(2, n))
    if turn > 0:
        C = start + R * np.array([math.cos(pa), -math.sin(pa)])
        return np.c_[C[0] - R * np.cos(ps), C[1] + R * np.sin(ps)]
    C = start - R * np.array([math.cos(pa), -math.sin(pa)])
    return np.c_[C[0] + R * np.cos(ps), C[1] - R * np.sin(ps)]


def half_arch(x0, z0, hw, psi1, R=None, psi0=0.0, n=30):
    """Left half of a pointed arch from (x0, z0) to the apex at x0 + hw. It leaves at psi0 from
    vertical, bends with radius R until psi1 from vertical, then runs straight to the apex, so the
    apex keeps a slope of 90 - psi1 degrees. R=None: one arc all the way (classic lancet)."""
    p0, p1 = D(psi0), D(psi1)
    Rmax = hw / (math.cos(p0) - math.cos(p1))
    R = Rmax if R is None else min(R, Rmax)
    A = _arc(np.array([x0, z0]), psi0, psi1, R, 1, n)
    ws = x0 + hw - A[-1, 0]
    if ws > 1e-6:
        A = np.vstack([A, A[-1] + [ws, ws / math.tan(p1)]])
    return A


def half_ogee(x0, z0, hw, psim, psie=4.0, R1=None, R2=None, psi0=0.0, n=40):
    """Left half of an ogee: a convex bend out to psim from vertical, a straight run, then a concave
    bend curling back up to psie, so two halves meet in an upward flame point. The slope never
    drops below 90 - psim. R1/R2 default to 0.5 hw and 0.35 hw."""
    R1 = 0.5 * hw if R1 is None else R1
    R2 = 0.35 * hw if R2 is None else R2
    pm = D(psim)
    w1 = R1 * (math.cos(D(psi0)) - math.cos(pm))
    w2 = R2 * (math.cos(D(psie)) - math.cos(pm))
    if w1 + w2 > hw:
        f = hw / (w1 + w2)
        R1, R2, w1, w2 = R1 * f, R2 * f, w1 * f, w2 * f
    A = _arc(np.array([x0, z0]), psi0, psim, R1, 1, n // 2)
    ws = hw - w1 - w2
    if ws > 1e-6:
        A = np.vstack([A, A[-1] + [ws, ws / math.tan(pm)]])
    B = _arc(A[-1], psim, psie, R2, -1, n // 2)
    return np.vstack([A, B[1:]])


def mirror(P, c):
    """Mirror a polyline about x = c and reverse it, so a left half continues into a right half."""
    Q = P[::-1].copy()
    Q[:, 0] = 2 * c - Q[:, 0]
    return Q


def seg(x0, z0, x1, z1, n=None):
    n = n or max(2, int(math.hypot(x1 - x0, z1 - z0) / 1.2) + 1)
    t = np.linspace(0, 1, n)[:, None]
    return np.array([x0, z0]) + t * np.array([x1 - x0, z1 - z0])


def resample(P, step=1.2):
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    n = max(2, int(math.ceil(s[-1] / step)) + 1)
    si = np.linspace(0, s[-1], n)
    return np.stack([np.interp(si, s, P[:, k]) for k in range(P.shape[1])], 1)


# ----------------------------------------------------------------------------------------------
class Wall:
    """A vertical (optionally flared) wall standing on the band ellipse of the head.

    2D coords: u = arc length along the band from the forehead centre (+ = wearer's left),
    z = height above the band / build plate. n = offset outward from the head."""

    def __init__(self, head: Head, cm: Common, flare=0.0):
        self.head, self.cm = head, cm
        self.tf = math.tan(D(flare))
        th = np.linspace(0, 2 * np.pi, 8001)
        x, y = head.a * np.cos(th), head.b * np.sin(th)
        self.th = th
        self.arc = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
        self.P = self.arc[-1]

    def base(self, u):
        th = np.interp(np.mod(u, self.P), self.arc, self.th)
        a, b = self.head.a, self.head.b
        p = np.stack([a * np.cos(th), b * np.sin(th)], -1)
        n = np.stack([b * np.cos(th), a * np.sin(th)], -1)
        return p, n / np.linalg.norm(n, axis=-1, keepdims=True)

    def map(self, u, z, off):
        p, n = self.base(u)
        o = self.cm.clearance + off + z * self.tf
        return np.c_[p + n * o[:, None], z]

    def offset(self, r):
        return r + math.log(2) / self.cm.blend

    def slope2d(self, slope, zmax, rmax=2.0):
        """2D slope that still gives `slope` in 3D: u is arc length on the band ellipse, but the
        struts sit further out (clearance, radius, flare), which stretches them sideways."""
        a, b = self.head.a, self.head.b
        kappa = max(a / b ** 2, b / a ** 2)
        stretch = 1 + (self.cm.clearance + self.offset(rmax) + max(zmax * self.tf, 0)) * kappa
        return math.degrees(math.atan(math.tan(D(slope)) * stretch * math.sqrt(1 + self.tf ** 2)))


def chain3d(wall: Wall, P2, r, closed=False, step=1.2):
    """2D polyline (u, z) + radius (scalar or per point) -> 3D chain on the wall."""
    P2 = np.asarray(P2, float)
    rr = np.broadcast_to(np.asarray(r, float), (len(P2),)).copy()
    if not closed:  # subdivide each segment, keeping every original vertex (pointed apexes stay sharp)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P2, axis=0), axis=1))])
        si = [s[:1]]
        for k in range(len(s) - 1):
            n = max(1, int(math.ceil((s[k + 1] - s[k]) / step)))
            si.append(np.linspace(s[k], s[k + 1], n + 1)[1:])
        si = np.concatenate(si)
        P2 = np.stack([np.interp(si, s, P2[:, 0]), np.interp(si, s, P2[:, 1])], 1)
        rr = np.interp(si, s, rr)
    return wall.map(P2[:, 0], P2[:, 1], wall.offset(rr)), rr, closed


# ----------------------------------------------------------------------------------------------
def mesh_from_field(F, lo, vox, smooth_iters, target_faces, z_cut=0.0):
    """Marching cubes below a flat cut at z_cut, Taubin smoothing that keeps the base flat, decimation."""
    import trimesh
    from skimage.measure import marching_cubes
    z = lo[2] + vox * np.arange(F.shape[2], dtype=np.float32)
    F = np.maximum(F, (z_cut - z - 0.013 * vox)[None, None, :])  # never exactly on a grid layer
    v, f, _, _ = marching_cubes(F, 0.0, spacing=(vox, vox, vox))
    m = trimesh.Trimesh(v + lo, f, process=True)
    parts = m.split(only_watertight=False)
    if len(parts) > 1:
        big = max(len(p.faces) for p in parts)
        m = trimesh.util.concatenate([p for p in parts if len(p.faces) > 0.01 * big])
    if m.volume < 0:
        m.invert()
    flat = m.vertices[:, 2] < z_cut + 1e-3
    m.vertices[flat, 2] = z_cut
    if smooth_iters:
        trimesh.smoothing.filter_taubin(m, lamb=0.5, nu=-0.53, iterations=smooth_iters)
        m.vertices[flat, 2] = z_cut
    if target_faces and len(m.faces) > target_faces:
        import fast_simplification
        v2, f2 = fast_simplification.simplify(m.vertices, m.faces, 1 - target_faces / len(m.faces))
        v2[v2[:, 2] < z_cut + 0.02, 2] = z_cut
        m2 = trimesh.Trimesh(v2, f2, process=True)
        if m2.is_watertight:
            m = m2
        else:
            print("  decimation broke watertightness, keeping full mesh")
    return m


def chain_slopes(chains, z_floor=0.6):
    """Design check: elevation (deg) of every strut segment that is not lying on the plate."""
    worst = []
    for P, R, closed, *rest in chains:
        grounded = rest[0] if rest else False
        if grounded:
            continue
        d = np.diff(P, axis=0)
        L = np.linalg.norm(d, axis=1)
        ok = L > 1e-6
        el = np.degrees(np.arcsin(np.clip(np.abs(d[ok, 2]) / L[ok], 0, 1)))
        low = (P[:-1][ok, 2] > z_floor)
        worst.append(el[low].min() if low.any() else 90.0)
    return min(worst) if worst else 90.0


def enforce_thickness(chains, cm):
    """Raise every strut radius to its floor: load-bearing parts min_load, decoration min_feature
    (diameters), each plus thin_margin. Chains are (P, R, closed, grounded, role)."""
    out = []
    for P, R, closed, grounded, role in chains:
        floor = ((cm.min_load if role == "load" else cm.min_feature) + cm.thin_margin) / 2
        out.append((P, np.maximum(R, floor), closed, grounded, role))
    return out


def _ray_kernel():
    import numba

    @numba.njit(cache=True)
    def cast(O, Dd, tmax, tri, cstart, citems, lo, cs, dims):
        out = np.full(O.shape[0], np.inf)
        for r in range(O.shape[0]):
            o0, o1, o2 = O[r, 0], O[r, 1], O[r, 2]
            d0, d1, d2 = Dd[r, 0], Dd[r, 1], Dd[r, 2]
            e0, e1_, e2_ = o0 + d0 * tmax, o1 + d1 * tmax, o2 + d2 * tmax
            i0 = max(int((min(o0, e0) - lo[0]) / cs), 0)
            i1 = min(int((max(o0, e0) - lo[0]) / cs), dims[0] - 1)
            j0 = max(int((min(o1, e1_) - lo[1]) / cs), 0)
            j1 = min(int((max(o1, e1_) - lo[1]) / cs), dims[1] - 1)
            k0 = max(int((min(o2, e2_) - lo[2]) / cs), 0)
            k1 = min(int((max(o2, e2_) - lo[2]) / cs), dims[2] - 1)
            best = np.inf
            for i in range(i0, i1 + 1):
                for j in range(j0, j1 + 1):
                    for k in range(k0, k1 + 1):
                        c = (i * dims[1] + j) * dims[2] + k
                        for q in range(cstart[c], cstart[c + 1]):
                            t = citems[q]
                            ax, ay, az = tri[t, 0, 0], tri[t, 0, 1], tri[t, 0, 2]
                            ux, uy, uz = tri[t, 1, 0] - ax, tri[t, 1, 1] - ay, tri[t, 1, 2] - az
                            vx, vy, vz = tri[t, 2, 0] - ax, tri[t, 2, 1] - ay, tri[t, 2, 2] - az
                            px, py, pz = d1 * vz - d2 * vy, d2 * vx - d0 * vz, d0 * vy - d1 * vx
                            det = ux * px + uy * py + uz * pz
                            if abs(det) < 1e-12:
                                continue
                            inv = 1.0 / det
                            sx, sy, sz = o0 - ax, o1 - ay, o2 - az
                            uu = (sx * px + sy * py + sz * pz) * inv
                            if uu < 0 or uu > 1:
                                continue
                            qx, qy, qz = sy * uz - sz * uy, sz * ux - sx * uz, sx * uy - sy * ux
                            vv = (d0 * qx + d1 * qy + d2 * qz) * inv
                            if vv < 0 or uu + vv > 1:
                                continue
                            tt = (vx * qx + vy * qy + vz * qz) * inv
                            if 1e-3 < tt < best:
                                best = tt
            out[r] = best
        return out
    return cast


_CAST = None


def thickness_report(m, F, lo, vox, chains, cm, nmax=60000, z_floor=0.6):
    """Mesh check: wall thickness at sampled surface points, measured exactly by casting a ray from
    each point straight inward (against its normal) to where it leaves the solid. A strut of
    radius r measures 2r. Points are labelled with the role of the nearest strut, so decoration
    is held to min_feature and everything else to min_load."""
    global _CAST
    from scipy.spatial import cKDTree
    if _CAST is None:
        _CAST = _ray_kernel()
    rng = np.random.default_rng(0)
    V, N = m.vertices, m.vertex_normals
    keep = np.nonzero(V[:, 2] > V[:, 2].min() + z_floor)[0]
    if len(keep) > nmax:
        keep = rng.choice(keep, nmax, replace=False)
    P, Nn = V[keep], N[keep]
    tri = m.triangles.astype(np.float64)
    cs = 2.0
    glo = tri.reshape(-1, 3).min(0) - 1
    dims = (np.ceil((tri.reshape(-1, 3).max(0) + 1 - glo) / cs).astype(np.int64) + 1)
    tl = np.floor((tri.min(1) - glo) / cs).astype(np.int64)
    th = np.floor((tri.max(1) - glo) / cs).astype(np.int64)
    cells, items = [], []
    for dx in range(int((th - tl)[:, 0].max()) + 1):
        for dy in range(int((th - tl)[:, 1].max()) + 1):
            for dz in range(int((th - tl)[:, 2].max()) + 1):
                ok = (tl[:, 0] + dx <= th[:, 0]) & (tl[:, 1] + dy <= th[:, 1]) & (tl[:, 2] + dz <= th[:, 2])
                idx = np.nonzero(ok)[0]
                c = ((tl[idx, 0] + dx) * dims[1] + tl[idx, 1] + dy) * dims[2] + tl[idx, 2] + dz
                cells.append(c)
                items.append(idx)
    cells, items = np.concatenate(cells), np.concatenate(items)
    order = np.argsort(cells, kind="stable")
    cells, items = cells[order], items[order].astype(np.int64)
    cstart = np.searchsorted(cells, np.arange(int(np.prod(dims)) + 1)).astype(np.int64)
    tmax = 2.5 * cm.min_load
    # shape-diameter style: median over a cone of rays, so one ray grazing out through a rounded
    # edge or a saddle cannot fake a thin spot; a genuinely thin strut is thin in every direction
    a = np.cross(Nn, np.where(np.abs(Nn[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]]))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.cross(Nn, a)
    rays = [-Nn]
    for k in range(8):
        ph = 2 * math.pi * k / 8
        d = -Nn * math.cos(D(25)) + (a * math.cos(ph) + b * math.sin(ph)) * math.sin(D(25))
        rays.append(d)
    zmin = V[:, 2].min()
    T = []
    for d in rays:
        tt = _CAST(P - Nn * 1e-4, d, tmax, tri, cstart, items, glo, cs, dims)
        ez = P[:, 2] + d[:, 2] * np.where(np.isfinite(tt), tt, 0)
        tt[np.isfinite(tt) & (ez < zmin + 0.05)] = np.inf  # left through the cut base: not a wall
        T.append(tt)
    T = np.stack(T, 1)
    T[:, 1:] *= math.cos(D(25))  # side rays: count only the depth along the normal
    thick = np.median(T, axis=1)
    if chains:
        pts = np.vstack([c[0] for c in chains])
        roles = np.concatenate([[c[4] == "load"] * len(c[0]) for c in chains])
        dist, nn = cKDTree(pts).query(P)
        load = roles[nn] | (dist > 6)  # far from every strut = part of a solid sheet
    else:
        load = np.ones(len(P), bool)
    # free upper ends of struts (spike tips): nothing hangs from them, so they bear no load
    tips = [c[0][-1] for c in chains if len(c[0]) > 2 and not c[2] and c[0][-1][2] > c[0][-2][2]]
    return dict(P=P, thick=thick, load=load, tips=np.array(tips) if tips else np.zeros((0, 3)))


def _thin_clusters(P, link=1.0, min_extent=1.5):
    """Group thin points; return (extended clusters, point-like clusters) as lists of index arrays.
    A real thin strut or web gives an extended cluster; a lone sharp hole-top corner does not."""
    from scipy.spatial import cKDTree
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse import coo_matrix
    if len(P) == 0:
        return [], []
    pairs = cKDTree(P).query_pairs(link, output_type="ndarray")
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(P), len(P))) if len(pairs) else coo_matrix((len(P), len(P)))
    n, lab = connected_components(g, directed=False)
    ext, pts = [], []
    for k in range(n):
        idx = np.nonzero(lab == k)[0]
        (ext if np.ptp(P[idx], axis=0).max() >= min_extent else pts).append(idx)
    return ext, pts


def print_thickness(rep, cm):
    t, load, P = rep["thick"], rep["load"], rep["P"]
    tl = t[load & np.isfinite(t)]
    td = t[~load & np.isfinite(t)]
    bad = (t < cm.min_feature) | (load & (t < cm.min_load))
    ext, pts = _thin_clusters(P[bad])
    tips = rep.get("tips", np.zeros((0, 3)))
    if len(tips) and ext:
        from scipy.spatial import cKDTree
        tt = cKDTree(tips)
        at_tip = [idx for idx in ext if tt.query(P[bad][idx])[0].max() < 3.5]
        ext = [idx for idx in ext if tt.query(P[bad][idx])[0].max() >= 3.5]
    else:
        at_tip = []
    print(f"  thickness check ({len(t)} surface points, median of a 9-ray cone): thinnest load-bearing "
          f"{tl.min() if len(tl) else 0:.2f} mm, thinnest decoration {td.min() if len(td) else 0:.2f} mm")
    print(f"    thin regions (under {cm.min_feature} mm, or load-bearing under {cm.min_load} mm): {len(ext)}"
          f"; spike tips (last 3.5 mm): {len(at_tip)}; isolated sharp hole-top corners (spots under 1.5 mm across): {len(pts)}")
    Q = P[bad]
    for idx in ext[:5]:
        c = Q[idx].mean(0)
        print(f"    thin region of {len(idx)} points, {np.ptp(Q[idx], axis=0).max():.1f} mm long, at ({c[0]:.0f}, {c[1]:.0f}, {c[2]:.0f})")
    rep["thin_regions"] = len(ext)


def overhang_report(m, angle=45.0, z_floor=0.3):
    """Mesh check: down-facing faces steeper than `angle` past vertical, grouped into patches,
    and local minima above the plate (would start printing in mid-air)."""
    import trimesh
    fn, fc, fa = m.face_normals, m.triangles_center, m.area_faces
    bad = (fn[:, 2] < -math.sin(D(angle))) & (fc[:, 2] > z_floor)
    down = (fn[:, 2] < -1e-3) & (fc[:, 2] > z_floor)
    rep = dict(bad=bad, overhang_area=float(fa[bad].sum()), down_area=float(fa[down].sum()))
    idx = np.nonzero(bad)[0]
    patches = []
    if len(idx):
        adj = m.face_adjacency
        sel = bad[adj[:, 0]] & bad[adj[:, 1]]
        comps = trimesh.graph.connected_components(adj[sel], nodes=idx, min_len=1)
        for c in comps:
            pts = fc[c]
            ext = float(np.ptp(pts, axis=0).max())
            patches.append((float(fa[c].sum()), ext, float(pts[:, 2].mean()), float(fa[c].sum()) / max(ext, 0.5)))
    patches.sort(reverse=True)
    rep["patches"] = patches
    # local minima: vertices lower than every neighbour, above the plate
    v = m.vertices
    nb = m.vertex_neighbors
    vn = m.vertex_normals  # a hole floor is a minimum too, but faces up; only down-facing ones start in air
    mins = [i for i in range(len(v)) if v[i, 2] > z_floor and vn[i, 2] < -0.5 and nb[i] and v[i, 2] < v[nb[i], 2].min() - 1e-4]
    rep["minima"] = v[mins] if mins else np.zeros((0, 3))
    return rep


def print_report(rep, angle):
    p = rep["patches"]
    big = [q for q in p if q[0] >= 2.0]
    print(f"  overhang check (> {angle:.0f} deg past vertical): {rep['overhang_area']:.1f} mm2 of "
          f"{rep['down_area']:.0f} mm2 down-facing surface ({100 * rep['overhang_area'] / max(rep['down_area'], 1):.2f}%), "
          f"{len(p)} patches, {len(big)} of 2 mm2 or more")
    for a, w, z, span in big[:8]:
        print(f"    patch {a:6.1f} mm2, {w:4.1f} mm long, about {span:.1f} mm wide (span to bridge), at z = {z:.0f}")
    print(f"  loose local minima above the plate: {len(rep['minima'])}"
          + ("" if not len(rep["minima"]) else "  e.g. " + ", ".join(f"z={q[2]:.1f}" for q in rep["minima"][:6])))


# ----------------------------------------------------------------------------------------------
# Software renderer: z-buffer rasteriser (numba) with a studio-lit metal shader.
def _raster_kernel():
    import numba

    @numba.njit(cache=True)
    def raster(V2, Z, N, F, mat, W, H, zbuf, nbuf, mbuf):
        for t in range(F.shape[0]):
            i0, i1, i2 = F[t, 0], F[t, 1], F[t, 2]
            x0, y0, x1, y1, x2, y2 = V2[i0, 0], V2[i0, 1], V2[i1, 0], V2[i1, 1], V2[i2, 0], V2[i2, 1]
            area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            if abs(area) < 1e-12:
                continue
            xmin = max(int(math.floor(min(x0, x1, x2))), 0)
            xmax = min(int(math.ceil(max(x0, x1, x2))), W - 1)
            ymin = max(int(math.floor(min(y0, y1, y2))), 0)
            ymax = min(int(math.ceil(max(y0, y1, y2))), H - 1)
            for py in range(ymin, ymax + 1):
                for px in range(xmin, xmax + 1):
                    fx, fy = px + 0.5, py + 0.5
                    w0 = ((x1 - fx) * (y2 - fy) - (x2 - fx) * (y1 - fy)) / area
                    w1 = ((x2 - fx) * (y0 - fy) - (x0 - fx) * (y2 - fy)) / area
                    w2 = 1.0 - w0 - w1
                    if w0 < 0 or w1 < 0 or w2 < 0:
                        continue
                    z = w0 * Z[i0] + w1 * Z[i1] + w2 * Z[i2]
                    if z < zbuf[py, px]:
                        zbuf[py, px] = z
                        for k in range(3):
                            nbuf[py, px, k] = w0 * N[i0, k] + w1 * N[i1, k] + w2 * N[i2, k]
                        mbuf[py, px] = mat[t]
    return raster


_RASTER = None
MATERIALS = {  # base colour, metalness
    0: (np.array([0.90, 0.90, 0.92]), 1.0),   # silver
    1: (np.array([0.60, 0.45, 0.38]), 0.0),   # head (matte clay)
    2: (np.array([0.85, 0.10, 0.08]), 0.0),   # overhang highlight
    3: (np.array([0.30, 0.31, 0.34]), 0.0),   # build plate
    4: (np.array([0.95, 0.75, 0.35]), 1.0),   # gold
}


def vertex_normals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    return vn / (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12)


def _env(r):
    """Studio environment seen along reflection directions r: soft sky, dark floor, two softboxes."""
    up = r[..., 2]
    upc = np.clip(up, 0, 1)[..., None]
    sky = np.where(up[..., None] > 0, (0.45 + 0.55 * upc ** 0.6) * np.array([0.95, 0.97, 1.0]),
                   (0.16 + 0.14 * (1 + up[..., None])) * np.array([0.9, 0.85, 0.8]))
    for d, s, c in (((0.5, 0.6, 0.62), 14, 2.4), ((-0.7, -0.5, 0.5), 8, 1.2), ((-0.2, 0.9, -0.1), 5, 0.7),
                    ((0.9, -0.3, 0.1), 6, 0.8)):
        d = np.array(d) / np.linalg.norm(d)
        sky = sky + c * np.maximum(r @ d, 0)[..., None] ** s
    return sky


def render_views(objects, views, size=700, ss=2, bg=(0.17, 0.17, 0.19), frame=None, zoom=1.02):
    """objects: list of (V, F, material id per face or scalar). views: list of (azimuth, elevation).
    Returns a list of RGB float images, all views framed alike."""
    global _RASTER
    if _RASTER is None:
        _RASTER = _raster_kernel()
    W = H = size * ss
    Vs, Fs, Ms, Ns, off = [], [], [], [], 0
    for V, F, mat in objects:
        Vs.append(V)
        Fs.append(F + off)
        Ns.append(vertex_normals(V, F))
        Ms.append(np.broadcast_to(np.asarray(mat, np.int32), (len(F),)))
        off += len(V)
    V, F, N, M = np.vstack(Vs), np.vstack(Fs).astype(np.int64), np.vstack(Ns), np.concatenate(Ms).astype(np.int32)
    fr = frame if frame is not None else objects[0][0]
    c = (fr.max(0) + fr.min(0)) / 2
    imgs = []
    for az, el in views:
        azr, elr = D(az), D(el)
        cam = np.array([math.cos(elr) * math.cos(azr), math.cos(elr) * math.sin(azr), math.sin(elr)])
        right = np.array([-math.sin(azr), math.cos(azr), 0.0])
        upv = np.cross(cam, right)
        P = V - c
        fp = fr - c  # frame the piece in screen space
        sx, sy = fp @ right, fp @ upv
        cx, cy = (sx.max() + sx.min()) / 2, (sy.max() + sy.min()) / 2
        sc = W / (max(np.ptp(sx), np.ptp(sy)) * 1.08 / zoom)
        V2 = np.c_[(P @ right - cx) * sc + W / 2, H / 2 - (P @ upv - cy) * sc]
        Z = -(P @ cam)
        zbuf = np.full((H, W), np.inf)
        nbuf = np.zeros((H, W, 3))
        mbuf = np.full((H, W), -1, np.int32)
        _RASTER(V2, Z, N, F, M, W, H, zbuf, nbuf, mbuf)
        hit = mbuf >= 0
        n = nbuf / (np.linalg.norm(nbuf, axis=-1, keepdims=True) + 1e-12)
        n = np.where((n @ cam)[..., None] < 0, -n, n)  # back faces seen through open shells
        view = cam
        rdir = 2 * (n @ view)[..., None] * n - view
        key = np.array([0.45, 0.55, 0.70])
        key /= np.linalg.norm(key)
        lam = np.clip(n @ key, 0, 1)
        img = np.zeros((H, W, 3))
        img[:] = bg
        # cheap screen-space ambient occlusion from the depth buffer
        zf = np.where(hit, zbuf, np.nanmax(np.where(hit, zbuf, -np.inf)) + 50)
        sc_ao = sc
        ao = np.zeros((H, W))
        for rad in (3, 7, 15):
            rr = int(rad * ss)
            for dx, dy in ((rr, 0), (-rr, 0), (0, rr), (0, -rr), (rr, rr), (-rr, -rr), (rr, -rr), (-rr, rr)):
                sh = np.roll(np.roll(zf, dy, 0), dx, 1)
                ao += np.clip((zf - sh) / (rad * 1.5 / sc_ao * 4), 0, 1)
        ao = 1 - 0.45 * np.clip(ao / 24, 0, 1)
        for mid, (base, metal) in MATERIALS.items():
            sel = hit & (mbuf == mid)
            if not sel.any():
                continue
            ns, rs = n[sel], rdir[sel]
            if mid == 2:  # unlit, so down-facing faces stay visible
                col = np.tile(base, (len(ns), 1)) * (0.75 + 0.25 * np.abs(ns @ view))[:, None]
            elif metal:
                fres = 0.6 + 0.4 * (1 - np.clip(ns @ view, 0, 1)) ** 3
                col = base * _env(rs) * fres[:, None] + 0.08 * base * lam[sel][:, None]
            else:
                hv = key + view
                hv /= np.linalg.norm(hv)
                spec = np.clip(ns @ hv, 0, 1) ** 30 * 0.15
                col = base * (0.30 + 0.75 * lam[sel][:, None]) + spec[:, None]
            img[sel] = col * ao[sel][:, None]
        # silhouette lines from depth jumps
        dz = np.maximum(np.abs(np.diff(zf, axis=0, prepend=zf[:1])), np.abs(np.diff(zf, axis=1, prepend=zf[:, :1])))
        edge = (dz > 6.0) & hit
        img[edge] *= 0.55
        img = np.clip(img, 0, 1) ** (1 / 1.15)
        img = img.reshape(size, ss, size, ss, 3).mean((1, 3))
        imgs.append(img)
    return imgs


def save_sheet(imgs, titles, path, cols=None, title=None, footer=None):
    """Tile square renders into one PNG with captions."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = cols or len(imgs)
    rows = math.ceil(len(imgs) / cols)
    S = imgs[0].shape[0]
    top = 46 if title else 0
    bot = 30 if footer else 0
    canvas = np.zeros((rows * S + top + bot, cols * S, 3))
    canvas[:] = (0.17, 0.17, 0.19)
    for k, im in enumerate(imgs):
        r, c = divmod(k, cols)
        canvas[top + r * S: top + (r + 1) * S, c * S:(c + 1) * S] = im
    Hpx, Wpx = canvas.shape[:2]
    fig = plt.figure(figsize=(Wpx / 100, Hpx / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(canvas, interpolation="none")
    ax.set_axis_off()
    for k, t in enumerate(titles):
        r, c = divmod(k, cols)
        ax.text(c * S + S / 2, top + r * S + 14, t, color="#d8d8d8", ha="center", va="top", fontsize=12)
    if title:
        ax.text(Wpx / 2, 12, title, color="w", ha="center", va="top", fontsize=16)
    if footer:
        ax.text(10, Hpx - 8, footer, color="#aaaaaa", ha="left", va="bottom", fontsize=10)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def head_mesh(head: Head, nu=160, nv=70, shrink=2.0, nose=None):
    """Mannequin head for previews: the same model the pieces are fitted to (band at z = 0).
    nose = (z_top, z_tip, height, width) adds the nose ridge the masks are shaped around."""
    th = np.linspace(-np.pi, np.pi, nu, endpoint=False)
    chin = head.chin
    z = np.concatenate([np.linspace(-chin, 0, nv)[:-1], head.H * np.sin(np.linspace(0, np.pi / 2, nv))])
    sc = np.where(z >= 0, np.sqrt(np.clip(1 - (z / head.H) ** 2, 0, 1)), head.below(z))
    X = (head.a - shrink) * np.cos(th)[None] * sc[:, None]
    Y = (head.b - shrink) * np.sin(th)[None] * sc[:, None]
    Z = np.repeat(z[:, None], nu, 1)
    if nose is not None:
        zt, zp, h, w = nose
        T = np.repeat(th[None], len(z), 0)
        f = np.clip((zt - Z) / (zt - zp), 0, 1) ** 1.3 * np.where(Z < zp, np.exp(-((Z - zp) / 7) ** 2), 1)
        bump = h * f * np.exp(-((head.b * T) / (w * 0.8)) ** 2) - 1.0 * f
        nx, ny = head.b * np.cos(T), head.a * np.sin(T)
        nl = np.hypot(nx, ny)
        X, Y = X + np.maximum(bump, 0) * nx / nl, Y + np.maximum(bump, 0) * ny / nl
    V = np.stack([X, Y, Z], -1).reshape(-1, 3)
    F = []
    for i in range(len(z) - 1):
        for j in range(nu):
            a, b = i * nu + j, i * nu + (j + 1) % nu
            c, d = (i + 1) * nu + (j + 1) % nu, (i + 1) * nu + j
            F += [(a, b, c), (a, c, d)]
    return V, np.array(F)


# ----------------------------------------------------------------------------------------------
# Design 1: cathedral - a closed gothic circlet that stands on its own band.
@dataclass
class Cathedral:
    """Gothic circlet: band, ogee arcade, paired lancets, lozenges, crocketed pinnacles."""
    bay_width: float = _f(36.0, "target bay width along the band (rounded to an even number of bays)")
    front_height: float = _f(104.0, "height of the front finial tip above the band bottom")
    back_height: float = _f(66.0, "height of the rear finial tips")
    band_height: float = _f(9.0, "height of the solid band (it is the print base)")
    band_radius: float = _f(1.6, "half-thickness of the band")
    flare: float = _f(4.0, "outward lean of the walls, degrees (negative leans in)")
    profile: float = _f(1.6, "how quickly the height falls from the front to the back (1 = cosine)")
    strut: float = _f(1.25, "tracery strut radius")
    arch: float = _f(1.6, "ogee arch strut radius")
    column: float = _f(1.9, "column / pinnacle radius at the base")
    tip: float = _f(1.15, "radius of the rounded tips of finials and pinnacles")
    crockets: bool = _f(True, "small upward leaves along pinnacles, finials and the ogee tops")
    crocket_length: float = _f(4.5, "crocket length")
    jewels: bool = _f(False, "spindle-shaped bosses on the band (their lower halves are 45 degree cones)")


def crockets2d(P, side, every, length, elev, start=0.15, stop=0.92):
    """Upward-pointing leaves along polyline P on one side (+1 = +u side)."""
    out = []
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
    a = D(elev)
    d = np.array([side * math.cos(a), math.sin(a)])
    for si in np.arange(s[-1] * start, s[-1] * stop, every):
        p = np.array([np.interp(si, s, P[:, 0]), np.interp(si, s, P[:, 1])])
        out.append(np.vstack([p, p + d * length]))
    return out


def cathedral_bay(c, w, z0, T, ds: Cathedral, slope):
    """One bay centred at u = c, between columns at c -/+ w/2 (draws the left column only).

    Window layout, as in a gothic two-light window: an ogee main arch springing at zs holds two
    lancets springing at the same height, a lozenge resting on the lancet tips and a dagger above
    it; a finial continues the ogee point, and the column above zs becomes a pinnacle.
    Returns [(pts2d, radius)]."""
    out = []
    L = c - w / 2
    psi = 90 - slope  # largest angle from vertical a strut may take
    t = math.tan(D(slope + 3))
    hw = w / 2
    og = half_ogee(0, 0, hw - ds.arch * 0.3, psi - 1, 4, R1=1.8 * hw, R2=0.9 * hw)
    rise = og[-1, 1]
    fin_len = float(np.clip(0.2 * (T - z0), 8, 22))
    zs = max(T - fin_len - rise, z0 + 4)
    og = og + [L + ds.arch * 0.3, zs]
    za = og[-1, 1]
    taper = lambda P, r0: (P, np.linspace(r0, ds.tip, len(P)))
    out.append((np.vstack([og, mirror(og, c)[1:]]), ds.arch))
    fin = seg(c, za - 1, c, T)
    out.append(taper(fin, ds.arch))
    zp = zs + 0.55 * rise
    out.append((seg(L, z0 - 2, L, zs), ds.column))
    out.append(taper(seg(L, zs, L, zp), ds.column))
    # lancets, springing with the main arch from the column and the central mullion
    lw = w / 4 - ds.strut * 0.2
    ha = half_arch(L + ds.strut * 0.2, zs, lw, psi - 1, R=2.0 * lw)
    za1 = ha[-1, 1]
    out.append((np.vstack([ha, mirror(ha, L + w / 4)[1:]]), ds.strut))
    hb = ha + [w / 2, 0]
    out.append((np.vstack([hb, mirror(hb, c + w / 4)[1:]]), ds.strut))
    out.append((seg(c, z0 - 2, c, zs), ds.strut))
    h = zs - z0
    zz = w / 4 * math.tan(D(slope + 6))
    if zz < h - 5:  # dog-tooth: a zigzag across both lights stiffens the ring
        xs = L + np.arange(5) * w / 4
        zs_ = z0 - 1 + np.array([0, zz, 0, zz, 0])
        out.append((np.c_[xs, zs_], ds.strut))
    # lozenge on the inner halves of the lancets, dagger above it up to the ogee point
    hl = 0.55 * w / 4
    xl = c + hl
    # height of the right lancet's inner half at x = xl
    inner = hb[:np.argmax(hb[:, 1]) + 1]
    zv = float(np.interp(xl, inner[:, 0], inner[:, 1])) + ds.strut * 1.2
    zb, zt = zv - hl * t, zv + hl * t
    out.append((np.array([[c, zb], [c + hl, zv], [c, zt], [c - hl, zv], [c, zb]]), ds.strut))
    out.append((seg(c, zs - 1, c, zb), ds.strut))
    room = za - zt
    if room > 10:
        hd = min(0.35 * w / 4, room / (2 * t) * 0.7)
        zd = zt + hd * t
        dag = np.array([[c, zt], [c + hd, zd], [c, za - 0.5], [c - hd, zd], [c, zt]])
        out.append((dag, ds.strut * 0.9))
    elif room > 0:
        out.append((seg(c, zt, c, za), ds.strut))
    if ds.crockets:
        cl, ce = ds.crocket_length, slope + 8
        k = int(len(og) * 0.45)
        leaves = crockets2d(og[k:], -1, 7.5, cl, ce, 0.0, 0.95) + crockets2d(mirror(og, c)[:len(og) - k], 1, 7.5, cl, ce, 0.05, 1.0)
        leaves += crockets2d(fin, 1, 9, cl * 0.85, ce, 0.12, 0.75) + crockets2d(fin, -1, 9, cl * 0.85, ce, 0.36, 0.75)
        pc = seg(L, zs + 4, L, zp)
        leaves += crockets2d(pc, 1, 8, cl * 0.75, ce, 0.05, 0.8) + crockets2d(pc, -1, 8, cl * 0.75, ce, 0.3, 0.8)
        out += [(lf, np.linspace(ds.tip * 1.1, ds.tip * 0.75, len(lf)), "deco") for lf in leaves]
    return [o if len(o) == 3 else (*o, "load") for o in out]


def plan_cathedral(path, P=580.0, ds=None, slope=50.0, xlim=None):
    """Flattened 2D drawing of the tracery, for design work."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ds = ds or Cathedral()
    N = max(4, 2 * round(P / ds.bay_width / 2))
    w = P / N
    xl = xlim or (-P / 2, P / 2)
    fig, ax = plt.subplots(figsize=(min(24, (xl[1] - xl[0]) / 12), 120 / 12))
    z0 = ds.band_height - ds.band_radius
    for i in range(-N // 2, N // 2 + 1):
        c = i * w
        T = ds.back_height + (ds.front_height - ds.back_height) * (0.5 + 0.5 * math.cos(2 * math.pi * c / P)) ** ds.profile
        for pts, r, _ in cathedral_bay(c, w, z0, T, ds, slope):
            ax.plot(pts[:, 0], pts[:, 1], lw=float(np.mean(r)) * 2.0, color="k", solid_capstyle="round")
    ax.fill_between([-P / 2, P / 2], 0, ds.band_height, color="k")
    ax.set_aspect("equal")
    ax.set_xlim(*(xlim or (-P / 2, P / 2)))
    fig.savefig(path, dpi=70, bbox_inches="tight")
    plt.close(fig)


def design_cathedral(head: Head, cm: Common, ds: Cathedral):
    wall = Wall(head, cm, ds.flare)
    P = wall.P
    N = max(4, 2 * round(P / ds.bay_width / 2))
    w = P / N
    chains = []
    # band: stacked closed rings, the lowest one cut in half by the plate -> flat, wide first layer
    rb = ds.band_radius
    zs = list(np.arange(0, ds.band_height - rb + 1e-6, 0.95 * rb))
    uu = np.arange(0, P, 1.2)
    for z in zs:
        chains.append((*chain3d(wall, np.c_[uu, np.full_like(uu, z)], rb, closed=True), True, "load"))
    z0 = zs[-1]
    if ds.jewels:  # spindles: radius grows no faster than height below the widest point
        hj = ds.band_height
        Rj = min(hj / 2 - 0.3, ds.band_radius + 1.4)
        zj = np.linspace(0.6, hj - 0.6, 9)
        rj = np.maximum(Rj * (1 - np.abs(zj - hj / 2) / (hj / 2)), 0.8)
        for i in range(2 * N):
            uj = (i + 0.5) * P / (2 * N)
            chains.append((*chain3d(wall, np.c_[np.full_like(zj, uj), zj], rj), True, "deco"))
    slope = wall.slope2d(cm.min_slope, ds.front_height, ds.column)
    for i in range(N):
        c = i * w
        T = ds.back_height + (ds.front_height - ds.back_height) * (0.5 + 0.5 * math.cos(2 * math.pi * c / P)) ** ds.profile
        for pts, r, role in cathedral_bay(c, w, z0, T, ds, slope):
            chains.append((*chain3d(wall, pts, r), False, role))
    return chains, dict(bays=N, bay_width=w, slope_2d=slope)


# ----------------------------------------------------------------------------------------------
# Design 2: masque - a lace half-mask printed standing up on its lower edge.
LAST_NOSE = [None]  # nose ridge of the last mask built, for the preview head
class FaceShell:
    """Surface in front of the face: the head model's horizontal sections (narrowing below the
    band, dome above it) offset outward, plus a ridge over the nose. Coords: theta, z, n (outward)."""

    def __init__(self, head: Head, off, nose=None):
        self.head, self.a, self.b, self.off = head, head.a, head.b, off
        self.nose = nose  # (z_top, z_tip, height, width): ridge grows from z_top down to z_tip

    def scale(self, z):
        z = np.asarray(z, float)
        dome = np.sqrt(np.clip(1 - (np.maximum(z, 0) / self.head.H) ** 2, 0.02, 1))
        return np.where(z >= 0, dome, self.head.below(np.minimum(z, 0)))

    def bump(self, th, z):
        if self.nose is None:
            return 0.0 * np.asarray(z, float)
        zt, zp, h, w = self.nose
        f = np.clip((zt - z) / (zt - zp), 0, 1)
        return h * f ** 1.3 * np.exp(-((self.b * th) / w) ** 2)

    def point(self, th, z, n=0.0):
        th, z = np.asarray(th, float), np.asarray(z, float)
        sc = self.scale(z)
        c, s_ = np.cos(th), np.sin(th)
        nv = np.stack([self.b * c, self.a * s_], -1)
        nv /= np.linalg.norm(nv, axis=-1, keepdims=True)
        o = self.off + self.bump(th, z) + n
        return np.stack([self.a * c * sc + nv[..., 0] * o, self.b * s_ * sc + nv[..., 1] * o, z], -1)

    def invert(self, X, Y, Z):
        """Grid points -> (theta, n): Newton on the angle, then the outward distance."""
        sc = self.scale(Z)
        th = np.arctan2(Y / self.b, X / self.a)
        for _ in range(4):
            c, s_ = np.cos(th), np.sin(th)
            nx, ny = self.b * c, self.a * s_
            nl = np.sqrt(nx * nx + ny * ny)
            nx, ny = nx / nl, ny / nl
            bx, by = self.a * c * sc, self.b * s_ * sc
            tx, ty = -self.a * s_ * sc, self.b * c * sc  # d(base)/dth (bump ignored: small)
            th = th + ((X - bx) * tx + (Y - by) * ty) / (tx * tx + ty * ty)
        c, s_ = np.cos(th), np.sin(th)
        nx, ny = self.b * c, self.a * s_
        nl = np.sqrt(nx * nx + ny * ny)
        n = (X - self.a * c * sc) * nx / nl + (Y - self.b * s_ * sc) * ny / nl
        return th, n - self.off - self.bump(th, Z)


@dataclass
class Masque:
    """Gothic half-mask to match the cathedral crown: lancet eyes, spires, tracery."""
    eye_spacing: float = _f(64.0, "distance between the pupils, mm")
    eye_width: float = _f(33.0, "width of each eye opening")
    eye_drop: float = _f(15.0, "eye centre this far below the eyebrows")
    thickness: float = _f(2.6, "sheet thickness (>= min_load)")
    edge_round: float = _f(1.0, "edge rounding radius")
    bottom: float = _f(43.0, "flat lower edge (print base) this far below the eyebrows")
    half_width: float = _f(64.0, "half width of the lower edge, along the face")
    spire_height: float = _f(30.0, "height of the central spire tip above the band line")
    wing_height: float = _f(46.0, "height of the wing spires above the band line")
    crockets: bool = _f(True, "small upward teeth along the spire flanks")
    web: float = _f(2.8, "minimum material between holes and edges (>= min_load)")
    nose_height: float = _f(16.0, "how far the nose ridge stands out at the bottom of the mask")
    hole: float = _f(4.5, "elastic hole diameter at the temples (teardrop shaped)")


def teardrop_poly(c, r, roof=56.0, n=24):
    """Round-bottomed hole with a pointed top whose flanks climb at `roof` degrees."""
    a = D(roof)
    t0, t1 = math.pi - (math.pi / 2 - a), 2 * math.pi + (math.pi / 2 - a)
    ang = np.linspace(t0, t1, n)
    arc = np.c_[c[0] + r * np.cos(ang), c[1] + r * np.sin(ang)]
    return np.vstack([arc, [c[0], c[1] + r / math.cos(a)]])


def lancet_poly(cx, z0, w, h, slope):
    """Window: vertical sides, pointed top (flanks at `slope`), flat sill."""
    hw = w / 2
    top = half_arch(cx - hw, z0 + h, hw, 90 - slope, R=1.6 * hw)
    right = mirror(top, cx)
    return np.vstack([[[cx - hw, z0]], top, right[1:], [[cx + hw, z0]]])


def lozenge_poly(c, hw, slope):
    t = math.tan(D(slope))
    return np.array([[c[0], c[1] - hw * t], [c[0] + hw, c[1]], [c[0], c[1] + hw * t], [c[0] - hw, c[1]]])


def dagger_poly(p0, p1, w):
    """Slim lozenge from p0 to p1, widest (2w) at 40% of its length."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    nrm = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    m = p0 + 0.4 * d
    return np.array([p0, m + w * nrm, p1, m - w * nrm])


def bezier(P, n=40):
    from math import comb
    P = np.asarray(P, float)
    t = np.linspace(0, 1, n)[:, None]
    k = len(P) - 1
    return sum(comb(k, i) * t ** i * (1 - t) ** (k - i) * P[i] for i in range(k + 1))


def spire_flank(p_low, p_tip, side, crockets, slope):
    """Concave flank of a spire from the valley up to the tip, with optional crocket teeth.
    side = +1 for a right-hand flank (traversed tip -> valley it faces up and out)."""
    d = p_tip - p_low
    mid = p_low + 0.5 * d + np.array([side * 0.06 * abs(d[0]) + side * 0.02 * abs(d[1]), 0.0])
    F = bezier([p_low, mid, p_tip], 40)
    if not crockets:
        return F
    s_ = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(F, axis=0), axis=1))])
    out, last = [F[0]], 0.0
    for i in range(1, len(F)):
        if s_[i] - last > 6.0 and 0.2 * s_[-1] < s_[i] < 0.8 * s_[-1]:
            a = D(slope + 12)
            tip = F[i] + 2.4 * np.array([side * math.cos(a), math.sin(a)])
            out += [tip]
            last = s_[i]
        out.append(F[i])
    return np.array(out)


def masque_plan(s: Sizes, ms: Masque, slope2):
    """2D outline and holes in (u, z): u = arc length from the face centre, z = height (band = 0)."""
    t = math.tan(D(slope2))
    bb = s.brow_to_band
    zb = -(bb + ms.bottom)
    ze = -(bb + ms.eye_drop)
    ue = ms.eye_spacing / 2 * 1.04
    W = ms.half_width
    ui, uo = ue - ms.eye_width / 2, ue + ms.eye_width / 2
    zi, zo = ze - 2.5, ze + 3.5
    ua = (zo - zi + (uo + ui) * t) / (2 * t)
    za = zi + (ua - ui) * t
    nose_w = 16.0
    zn = zb + nose_w * t
    # spires along the top: (u, tip height, half width at the valley line)
    zv = za + 9.0  # valleys stay well above the eye tips
    sp = [(0, ms.spire_height, 8.0), (14, zv + 15, 5.5), (ua - 5, zv + 24, 7.0), (ua + 10, zv + 14, 5.5),
          (W - 2, ms.wing_height, 10.0)]
    right = [np.array([[0.0, sp[0][1]]])]
    for (u0, h0, w0), (u1, h1, w1) in zip(sp[:-1], sp[1:]):
        vl = np.array([u0 + w0 if u0 > 0 else w0, zv + (3 if u0 > 0 else 6)])
        vr = np.array([u1 - w1, zv + 2])
        right.append(spire_flank(vl, np.array([u0, h0]), 1, ms.crockets, slope2)[::-1][1:])
        right.append(bezier([vl, (vl + vr) / 2 + [0, -3.5], vr], 12)[1:])  # rounded valley (faces up)
        right.append(spire_flank(vr, np.array([u1, h1]), -1, ms.crockets, slope2)[1:])
    tip = np.array([sp[-1][0], sp[-1][1]])
    right.append(bezier([tip, tip + [7, -16], [W + 15, -4], [W + 15, -14]], 30)[1:])  # wing back (faces up)
    right.append(seg(W + 15, -14, W, zb - 3, 40)[1:])  # side edge, faces down: steep
    right.append(seg(W, zb - 3, nose_w, zb - 3, 30)[1:])  # below the plate (cut flat)
    right.append(seg(nose_w, zb - 3, nose_w, zb, 3)[1:])
    right.append(seg(nose_w, zb, 0, zn, 30)[1:])  # nose arch flank, faces down: steep
    right = np.vstack(right)
    outline = np.vstack([right, mirror(right, 0)[1:]])
    lid = bezier([[ui, zi], [ui + 7, ze - 11], [uo - 13, ze - 12], [uo, zo]], 40)
    eye = np.vstack([lid, seg(uo, zo, ua, za, 25)[1:], seg(ua, za, ui, zi, 25)[1:-1]])
    holes = [("eye", eye * [sg_, 1]) for sg_ in (1, -1)]
    info = dict(zb=zb, ze=ze, ue=ue, zn=zn, eye_apex=za, ua=ua, zv=zv, spires=sp, lid=lid,
                temple=np.array([W + 15 - 15 * (-14 - (ze + 4)) / (-14 - (zb - 3)) - ms.hole / 2 - ms.web - 1.5, ze + 4]),
                eye=eye)
    return outline, holes, info


def masque_tracery(outline, holes, ms: Masque, info, slope2, keepout):
    """Gothic cut-outs placed by rule, each shrunk until it clears every edge by `web`."""
    from matplotlib.path import Path
    from scipy.spatial import cKDTree
    out = Path(outline)
    placed = []

    def clear(poly):
        P = resample(np.vstack([poly, poly[:1]]), 0.35)
        if not out.contains_points(P).all():
            return False
        others = [h for _, h in holes + placed]
        edges = np.vstack([resample(outline, 0.35)] + [resample(np.vstack([h, h[:1]]), 0.35) for h in others] + keepout)
        if cKDTree(edges).query(P)[0].min() < ms.web + 0.4:
            return False
        return not any(Path(h).contains_points(P).any() for h in others)

    def try_place(kind, makers):
        for mk in makers:
            poly = mk()
            if poly is not None and clear(poly):
                for sg_ in (1, -1):
                    placed.append((kind, poly * [sg_, 1]))
                return True
        return False

    zb, lid = info["zb"], info["lid"]
    # cheek arcade: lancet windows between the lower lid and the base
    for u in np.arange(3.0, 75.0, 3.6 + ms.web + 0.7):
        if u < 9:
            continue
        lid_z = np.interp(u, lid[:, 0], lid[:, 1]) if lid[0, 0] <= u <= lid[-1, 0] else None
        top = (lid_z - ms.web - 1.0) if lid_z is not None else info["ze"] - 2
        base = zb + ms.web + 1.5
        try_place("lancet", [lambda u=u, w=w, h=h: lancet_poly(u, base, w, h, slope2) if h > 2 else None
                             for w in (3.6, 3.0) for h in np.arange(top - base - 4, 1, -1.0)])
    # lozenge and dagger column over the bridge (centre only)
    c_lo = info["zn"] + ms.web + 3
    z = c_lo
    while z < info["zv"] - 4:
        ok = False
        for hw in (3.5, 3.0, 2.5):
            poly = lozenge_poly([0, z + hw * math.tan(D(slope2))], hw, slope2)
            if clear(poly):
                placed.append(("lozenge", poly))
                z += 2 * hw * math.tan(D(slope2)) + ms.web + 0.6
                ok = True
                break
        if not ok:
            z += 1.0
    # daggers inside the spires
    for u0, h0, w0 in info["spires"]:
        L0 = h0 - info["zv"]
        try_place("dagger", [lambda u0=u0, L=L: dagger_poly([u0, info["zv"] + 1], [u0, info["zv"] + 1 + L], L * 0.11)
                             for L in np.arange(L0 * 0.75, 4, -1.0)])
    # an eyebrow chevron of lozenges parallel to each eye's pointed top
    eye = info["eye"]
    k = int(np.argmax(eye[:, 1]))
    apex = eye[k]
    tz = math.tan(D(slope2))
    for flank_end in (eye[-1], eye[len(info["lid"]) - 1]):  # inner corner, outer corner
        d = apex - flank_end
        L = np.linalg.norm(d)
        d /= L
        nrm = np.array([-d[1], d[0]])
        if nrm[1] < 0:
            nrm = -nrm
        hw = 2.6
        for row, (off, sizes) in enumerate(((ms.web + 0.6 + hw * tz * 0.9, (2.6, 2.2, 1.8)),
                                            (2 * ms.web + 1.2 + hw * tz * 2.6, (2.0, 1.7)))):
            for f in np.arange(0.12 + 0.1 * row, 1.25, 0.2):
                c = flank_end + d * L * f + nrm * off
                try_place("lozenge", [lambda c=c, h=h: lozenge_poly(c, h, slope2) for h in sizes])
    try_place("lozenge", [lambda h=h: lozenge_poly(apex + [0, ms.web + 0.6 + h * tz * 1.05], h, slope2) for h in (2.6, 2.2)])
    # temple daggers between the eye and the side edge
    for u in np.arange(info["ue"] + 12, 90, 5.0):
        try_place("dagger", [lambda u=u, z=z, L=L: dagger_poly([u, z], [u + 0.2 * L, z + L], L * 0.12)
                             for L in (16, 12, 9, 7) for z in np.arange(info["zb"] + 4, info["ze"] + 20, 2.0)])
    return placed


def plan_sdf(outline, holes, h=0.15, pad=8, round_r=1.3, tip_r=2.0):
    """Signed distance of (outline minus holes) on a 2D grid (negative inside). The region is
    opened with a disc of radius round_r: convex tips become round (never thinner than 2 round_r)
    and slivers thinner than that disappear; the pointed tops of holes stay sharp."""
    from matplotlib.path import Path
    from scipy import ndimage
    lo, hi = outline.min(0) - pad, outline.max(0) + pad
    us = np.arange(lo[0], hi[0], h)
    zs = np.arange(lo[1], hi[1], h)
    G = np.stack(np.meshgrid(us, zs, indexing="ij"), -1).reshape(-1, 2)
    inside = Path(outline).contains_points(G).reshape(len(us), len(zs))
    if tip_r > 0:  # blunt the outline's own points first (at least 2 tip_r wide)
        core = ndimage.distance_transform_edt(inside) * h > tip_r
        inside = ndimage.distance_transform_edt(~core) * h <= tip_r
    for _, P in holes:
        inside &= ~Path(P).contains_points(G).reshape(len(us), len(zs))
    if round_r > 0:
        core = ndimage.distance_transform_edt(inside) * h > round_r
        inside = ndimage.distance_transform_edt(~core) * h <= round_r
    d = (ndimage.distance_transform_edt(~inside) - ndimage.distance_transform_edt(inside)) * h
    return d, lo, h


def sheet_solid(head, cm, face, outline, holes, T, rho, round_r, zb):
    """A sheet of thickness T lying on `face`, cut to the 2D plan (outline minus holes, in arc
    length u along the band and height z). Returns (sdf, bbox)."""
    wall = Wall(head, cm, 0.0)
    d2, lo2, h2 = plan_sdf(outline, holes, round_r=round_r)
    u_of_th = lambda th: np.interp(np.abs(th), wall.th[:4001], wall.arc[:4001]) * np.sign(th)
    th_of_u = lambda u: np.interp(np.abs(u), wall.arc[:4001], wall.th[:4001]) * np.sign(u)

    def sdf(X, Y, Z):
        from scipy.ndimage import map_coordinates
        th, n = face.invert(X, Y, Z)
        u = u_of_th(th)
        g = np.stack([(u - lo2[0]) / h2, (Z - lo2[1]) / h2])
        dp = map_coordinates(d2, g.reshape(2, -1), order=1, mode="nearest", cval=50).reshape(X.shape)
        # the surface leans (face narrowing toward the jaw, dome, nose ridge): offsets are taken
        # horizontally, so divide by the slope factor to get the thickness along the true normal
        e = 0.5
        rad = lambda th_, z_: np.hypot(*face.point(th_, z_)[..., :2].transpose(-1, *range(th_.ndim)))
        gu = (rad(th_of_u(u + e), Z) - rad(th_of_u(u - e), Z)) / (2 * e)
        gu = gu - (rad(th_of_u(u + e), Z * 0 + 0) - rad(th_of_u(u - e), Z * 0 + 0)) / (2 * e) * 0  # radius change along u
        gz = (rad(th, Z + e) - rad(th, Z - e)) / (2 * e)
        gb = (face.bump(th_of_u(u + e), Z) - face.bump(th_of_u(u - e), Z)) / (2 * e)
        n = n / np.sqrt(1 + gb * gb + gz * gz)
        ds = np.abs(n - T / 2) - T / 2
        a_, b_ = ds + rho, dp + rho
        return np.sqrt(np.maximum(a_, 0) ** 2 + np.maximum(b_, 0) ** 2) + np.minimum(np.maximum(a_, b_), 0) - rho

    us = np.linspace(outline[:, 0].min(), outline[:, 0].max(), 80)
    zz = np.linspace(zb - 3, outline[:, 1].max(), 60)
    UU, ZZ = np.meshgrid(us, zz)
    pts = np.vstack([face.point(th_of_u(UU), ZZ, 0).reshape(-1, 3), face.point(th_of_u(UU), ZZ, T).reshape(-1, 3)])
    return sdf, (pts.min(0) - 3, pts.max(0) + 3)


def design_masque(head: Head, cm: Common, ms: Masque, s: Sizes = None):
    s = s or Sizes()
    rng = np.random.default_rng(cm.seed)
    wall = Wall(head, cm, 0.0)
    slope2 = cm.min_slope + 4
    outline, holes, info = masque_plan(s, ms, slope2)
    zb = info["zb"]
    face = FaceShell(head, cm.clearance, nose=(-(s.brow_to_band + 8), zb - 12, ms.nose_height, 11.0))
    tcen = info["temple"]
    r_el = ms.hole / 2
    keep = [teardrop_poly(tcen, r_el + ms.web + 0.5)]
    holes = holes + masque_tracery(outline, holes, ms, info, slope2, keep)
    for sg_ in (1, -1):
        holes.append(("strap", teardrop_poly(tcen * [sg_, 1], r_el)))
    # tips are rounded by an opening; it would also erase any web narrower than 2 round_r, so the
    # rounding stays safely below half the narrowest web the tracery leaves (web + 0.4)
    sdf, bbox = sheet_solid(head, cm, face, outline, holes, ms.thickness, ms.edge_round,
                            min(1.5, (ms.web + 0.4) / 2 - 0.1), zb)
    # print base: the mask's lowest edge becomes z = 0 (shift everything up)
    info2 = dict(holes=len(holes), eye_apex=info["eye_apex"], base_z=zb)
    LAST_NOSE[0] = face.nose
    return [], info2, [], [(sdf, bbox)], -zb


# ----------------------------------------------------------------------------------------------
# Design 3: phantom - an asymmetric lace mask over one side of the face, forehead to jaw.
@dataclass
class Phantom:
    """Three-quarter face lace mask: organic Voronoi cells, each turned into a pointed window."""
    side: int = _f(1, "which side it covers: 1 = wearer's left, -1 = wearer's right")
    eye_spacing: float = _f(64.0, "distance between the pupils, mm")
    eye_width: float = _f(33.0, "width of the eye opening")
    thickness: float = _f(2.6, "sheet thickness (>= min_load)")
    edge_round: float = _f(1.0, "edge rounding radius")
    jaw: float = _f(92.0, "flat lower edge (print base) this far below the eyebrows")
    crest_height: float = _f(34.0, "forehead flame tip above the band line")
    temple_height: float = _f(52.0, "temple flame tip above the band line")
    cell: float = _f(8.5, "lace cell size far from the eye")
    cell_near: float = _f(5.0, "lace cell size next to the eye")
    rim: float = _f(2.9, "solid border along every edge")
    web: float = _f(3.0, "material between lace holes (>= min_load; also sets how round the tips are)")
    nose_height: float = _f(16.0, "how far the nose ridge stands out at the bottom of the nose")
    hole: float = _f(4.5, "strap hole diameter (teardrop shaped)")


def _clip_halfplane(P, n, c):
    """Keep the part of polygon P with n . p <= c (Sutherland-Hodgman, one plane)."""
    out = []
    for i in range(len(P)):
        a, b = P[i - 1], P[i]
        da, db = n @ a - c, n @ b - c
        if db <= 0:
            if da > 0:
                out.append(a + (b - a) * da / (da - db))
            out.append(b)
        elif da <= 0:
            out.append(a + (b - a) * da / (da - db))
    return np.array(out) if len(out) >= 3 else None


def inset_convex(P, w):
    """Move every edge of a convex polygon inward by w (exact offset)."""
    if _area(P) < 0:
        P = P[::-1]
    Q = P.copy()
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        d = b - a
        nrm = np.array([d[1], -d[0]]) / (np.linalg.norm(d) + 1e-12)  # outward for CCW
        Q = _clip_halfplane(Q, nrm, nrm @ a - w)
        if Q is None:
            return None
    return Q


def _area(P):
    x, y = P[:, 0], P[:, 1]
    return 0.5 * (x @ np.roll(y, -1) - y @ np.roll(x, -1))


def pointed_cell(poly, slope, web):
    """Voronoi cell -> printable hole: inset by half the web, then clip under a pointed roof whose
    flanks climb at `slope`; the apex is lowered until every edge with material above it (the
    hole's top) is at least that steep."""
    P = inset_convex(poly, web / 2)
    if P is None or _area(np.asarray(P)) < 2.0:
        return None
    t = math.tan(D(slope))
    s_ = math.sin(D(slope))
    cu = P[:, 0].mean()
    for az in np.arange(P[:, 1].max() + 0.1, P[:, 1].min(), -0.25):
        n1 = np.array([t, 1.0]) / math.hypot(t, 1)   # below the right flank: z + t (u - cu) <= az
        n2 = np.array([-t, 1.0]) / math.hypot(t, 1)  # below the left flank
        Q = _clip_halfplane(P, n1, (az + t * cu) / math.hypot(t, 1))
        Q = _clip_halfplane(Q, n2, (az - t * cu) / math.hypot(t, 1)) if Q is not None else None
        if Q is None or _area(Q) < 1.5:
            return None
        if _area(Q) < 0:
            Q = Q[::-1]
        ok = True
        for i in range(len(Q)):
            d = Q[(i + 1) % len(Q)] - Q[i]
            L = np.linalg.norm(d)
            if L < 0.25:
                continue
            nrm = np.array([d[1], -d[0]]) / L  # outward normal (CCW): pointing away from the hole
            if nrm[1] > 1e-6 and abs(d[1]) / L < s_ - 1e-3:  # a top edge flatter than the slope
                ok = False
                break
        if ok:
            return Q
    return None


def design_phantom(head: Head, cm: Common, ps: Phantom, s: Sizes = None):
    from matplotlib.path import Path
    from scipy.spatial import Voronoi, cKDTree
    s = s or Sizes()
    rng = np.random.default_rng(cm.seed)
    slope2 = cm.min_slope + 4
    t = math.tan(D(slope2))
    bb = s.brow_to_band
    zb = -(bb + ps.jaw)
    ze = -(bb + 15)
    ue = ps.eye_spacing / 2 * 1.04
    zc, zt = ps.crest_height, ps.temple_height
    # outline for the wearer's left side (u > 0), mirrored later if needed
    outline = np.vstack([
        bezier([[1.5, zc], [6, 18], [12, 6], [16, 8]], 25),
        bezier([[16, 8], [22, 14], [26, 24], [28, 30]], 15),                   # flame
        bezier([[28, 30], [31, 18], [38, 10], [44, 14]], 15),
        bezier([[44, 14], [54, 22], [60, 36], [63, zt]], 20),                  # temple flame (top: free)
        bezier([[63, zt], [74, 36], [86, 12], [90, -10]], 25),
        bezier([[90, -10], [92, -40], [90, -75], [86, zb - 3]], 40),          # back edge, gently curved, steep
        seg(86, zb - 3, 40, zb - 3, 30)[1:],                                    # below the plate, cut flat
        seg(40, zb - 3, 40, zb, 3)[1:],
        bezier([[40, zb], [30, zb + 20], [20, -80], [15, -70]], 30)[1:],      # around the mouth, steep
        bezier([[15, -70], [11, -60], [7, -50], [6, -40]], 15)[1:],           # beside the nose
        seg(6, -40, 1.5, -10, 15)[1:],
        seg(1.5, -10, 1.5, zc, 15)[1:-1],
    ])
    ui, uo = ue - ps.eye_width / 2, ue + ps.eye_width / 2
    zi, zo = ze - 2.5, ze + 3.5
    ua = (zo - zi + (uo + ui) * t) / (2 * t)
    za = zi + (ua - ui) * t
    lid = bezier([[ui, zi], [ui + 7, ze - 11], [uo - 13, ze - 12], [uo, zo]], 40)
    eye = np.vstack([lid, seg(uo, zo, ua, za, 25)[1:], seg(ua, za, ui, zi, 25)[1:-1]])
    holes = [("eye", eye)]
    straps = [np.array([82.0, -30.0]), np.array([78.0, zb + 22]), np.array([8.0, -2.0])]
    r_s = ps.hole / 2
    keep = [teardrop_poly(c, r_s + ps.rim + 0.5) for c in straps]
    keep.append(seg(0, zb, 120, zb, 200))  # the base line: holes keep a full rim above the plate
    # organic lace: graded Poisson sites -> Voronoi -> pointed holes inside the rim
    region = Path(outline)
    edge_pts = np.vstack([resample(outline, 0.4), resample(np.vstack([eye, eye[:1]]), 0.4)] + [resample(np.vstack([k_, k_[:1]]), 0.4) for k_ in keep])
    et = cKDTree(edge_pts)
    eye_t = cKDTree(resample(np.vstack([eye, eye[:1]]), 0.4))
    lo, hi = outline.min(0), outline.max(0)
    cand = rng.uniform(lo, hi, (60000, 2))
    cand = cand[region.contains_points(cand) & ~Path(eye).contains_points(cand)]
    def csize(p):
        d = eye_t.query(p)[0]
        return ps.cell_near + (ps.cell - ps.cell_near) * np.clip(d / 35, 0, 1)
    sites = []
    for p in cand:
        cs_ = csize(p)
        if et.query(p)[0] < ps.rim * 0.5:
            continue
        if sites and np.min(np.linalg.norm(np.array(sites[-400:]) - p, axis=1)) < cs_:
            continue
        if sites and cKDTree(np.array(sites)).query(p)[0] < cs_:
            continue
        sites.append(p)
    sites = np.array(sites)
    ring = np.array([[x, y] for x in np.linspace(lo[0] - 40, hi[0] + 40, 12) for y in (lo[1] - 40, hi[1] + 40)] +
                    [[x, y] for y in np.linspace(lo[1] - 40, hi[1] + 40, 12) for x in (lo[0] - 40, hi[0] + 40)])
    vor = Voronoi(np.vstack([sites, ring]))
    lace = []
    for k, si in enumerate(sites):
        reg = vor.regions[vor.point_region[k]]
        if -1 in reg or len(reg) < 3:
            continue
        hole_ = pointed_cell(vor.vertices[reg], slope2, ps.web)
        if hole_ is None or np.ptp(hole_[:, 0]) < 1.8:
            continue
        c0 = hole_.mean(0)
        for f in np.linspace(1.0, 0.4, 13):  # near an edge: scale down (angles, so steepness, are kept)
            hs = c0 + (hole_ - c0) * f
            Pp = resample(np.vstack([hs, hs[:1]]), 0.3)
            if region.contains_points(Pp).all() and et.query(Pp)[0].min() >= ps.rim and not Path(eye).contains_points(Pp).any():
                if np.ptp(hs[:, 0]) >= 1.8:
                    lace.append(("lace", hs))
                break
    keep_l = lace
    holes += keep_l + [("strap", teardrop_poly(c, r_s)) for c in straps]
    sgn = 1 if ps.side >= 0 else -1
    if sgn < 0:
        outline = outline[::-1] * [-1, 1]
        holes = [(k_, h_[::-1] * [-1, 1]) for k_, h_ in holes]
    face = FaceShell(head, cm.clearance, nose=(-(bb + 8), -(bb + 70), ps.nose_height, 11.0))
    rr = min(1.5, ps.web / 2 - 0.05, ps.rim / 2 - 0.05)
    sdf, bbox = sheet_solid(head, cm, face, outline, holes, ps.thickness, ps.edge_round, rr, zb)
    LAST_NOSE[0] = face.nose
    return [], dict(lace=len(keep_l), base_z=zb), [], [(sdf, bbox)], -zb


# ----------------------------------------------------------------------------------------------
# Design 4: eartip - a filigree elf-ear tip that slips over the top of the ear, printed upright.
@dataclass
class Eartip:
    """Hollow pointed ear tip with organic lace, standing on its open base while printing."""
    length: float = _f(34.0, "inside length of the opening, front to back (fits over the top of the ear)")
    depth: float = _f(15.0, "inside depth of the opening, across the ear")
    height: float = _f(40.0, "height of the cavity; the solid point adds about a third more")
    bulge: float = _f(0.6, "how much the sides bulge before narrowing to the point (0 = straight cone)")
    sweep: float = _f(7.0, "how far the tip leans toward the back of the ear, mm")
    thickness: float = _f(2.3, "wall thickness (>= min_load)")
    cell: float = _f(4.6, "lace cell size")
    web: float = _f(2.5, "vein and midrib width")
    rim: float = _f(3.0, "solid band around the opening")
    solid_tip: float = _f(8.0, "solid band below the point, mm")
    roof: float = _f(58.0, "slope of the leaf veins in the unrolled plan (steeper still on the real, narrowing wall)")
    slot: float = _f(2.6, "height of the slots between veins")


class EarShell:
    """Elliptic sections around a gently swept axis. The cavity (inner surface) closes at `height`;
    the outer skin is the cavity grown by the wall thickness and closes a little higher, so the
    top is a solid point. Sections keep one aspect ratio, so one arc-length table serves all."""

    def __init__(self, es: Eartip):
        self.es = es
        self.k = es.depth / es.length
        ph = np.linspace(-np.pi, np.pi, 4001)
        ds = np.hypot(np.sin(ph), self.k * np.cos(ph))
        S = np.concatenate([[0], np.cumsum((ds[1:] + ds[:-1]) / 2 * np.diff(ph))])
        self.ph, self.S = ph, S - np.interp(0, ph, S)  # arc length on the unit-A ellipse, 0 at the front

    def prof(self, z, H):
        t = np.clip(z / H, 0, 1)
        return (1 - t) * (1 + self.es.bulge * t)

    def cx(self, z):
        t = np.clip(z / self.es.height, 0, 1.3)
        return -self.es.sweep * t ** 2

    def sdist(self, X, Y, Z, grow):
        """Signed horizontal distance to the cavity grown by `grow` (closing proportionally higher)."""
        es = self.es
        H = es.height * (1 + grow / (es.depth / 2))  # for a cone this keeps the narrow walls exactly `grow` thick
        p = self.prof(Z, H)
        A = (es.length / 2 + grow) * p + 1e-4
        B = (es.depth / 2 + grow) * p + 1e-4
        x, y = X - self.cx(Z), Y
        u, v = x / A, y / B
        q = np.sqrt(u * u + v * v) + 1e-9
        g = np.sqrt((u / A) ** 2 + (v / B) ** 2) / q
        # parameter of the nearest point on the ellipse (Newton), so hole walls run along normals
        t = np.arctan2(A * y, B * x)
        for _ in range(6):
            c, s_ = np.cos(t), np.sin(t)
            f = (A * A - B * B) * s_ * c - x * A * s_ + y * B * c
            fp = (A * A - B * B) * (c * c - s_ * s_) - x * A * c - y * B * s_
            t = t - f / np.where(np.abs(fp) > 1e-9, fp, 1e-9)
        return (q - 1) / np.maximum(g, 1e-6), np.arctan2(np.sin(t), np.cos(t)), A

    def arc(self, ph, A=None):
        """Plan coordinate: arc length at the base scale, so constant u runs along a meridian."""
        return np.interp(ph, self.ph, self.S) * self.es.length / 2

    def half_perim(self, z):
        p = self.prof(z, self.es.height)
        return (self.S[-1] - self.S[0]) / 2 * self.es.length / 2 * p


def design_eartip(head: Head, cm: Common, es: Eartip):
    from matplotlib.path import Path
    from scipy.spatial import Voronoi, cKDTree
    rng = np.random.default_rng(cm.seed)
    sh = EarShell(es)
    T = es.thickness
    # unrolled plan: u = base-scale arc length round the section from the front, z = height.
    # Holes stay on the two flat sides; ribs run up the tightly curved front and back.
    half0 = (sh.S[-1] - sh.S[0]) / 2 * es.length / 2
    rib = 0.2 * half0
    z_lo, z_hi = es.rim, es.height - es.solid_tip
    panels = [np.array([[a_, z_lo], [b_, z_lo], [b_, z_hi], [a_, z_hi]])
              for a_, b_ in ((rib, half0 - rib), (-(half0 - rib), -rib))]
    # leaf venation on each flat side: a vertical midrib, side veins climbing toward it at
    # `roof` degrees (herringbone); the holes are the slots between veins, each roofed by a vein
    t = math.tan(D(es.roof))
    w = es.web
    holes = []
    sq = lambda z: max(float(sh.prof(z, es.height)), 0.12)  # how much the plan is squeezed sideways at z
    for pa in panels:
        ua, ub = pa[0, 0], pa[1, 0]
        um = (ua + ub) / 2
        for side in (-1, 1):  # left half (rib -> midrib, rising), right half mirrored
            z0 = z_lo - 40.0
            while z0 < z_hi:
                # size this slot and the vein above it from the squeeze at the slot's upper end, so
                # both keep their true widths on the narrowing wall
                L = (um - ua)
                zc = lambda z: min(max(z, z_lo), z_hi)
                # plan slope chosen so the real vein climbs at `roof` even at its low (least
                # squeezed) end; it only gets steeper toward the midrib
                k_lo = sq(zc(z0))
                tp = t * k_lo
                z_top = z0 + es.slot + tp * L
                k_hi = sq(zc(z_top + 6))
                fac = math.sqrt(1 + (tp / k_hi) ** 2)  # thickness from the steepest (highest) end
                slot_v, vein_v = es.slot * fac, w * fac
                half_mid = w / 2 / k_hi
                e0, e1 = (ua, um - half_mid) if side < 0 else (um + half_mid, ub)
                dist = (lambda u, e0=e0: u - e0) if side < 0 else (lambda u, e1=e1: e1 - u)
                lo_z = lambda u, z0=z0, tp=tp: z0 + tp * dist(u)
                hi_z = lambda u, z0=z0, sv=slot_v, tp=tp: z0 + sv + tp * dist(u)
                us = (e0, e1) if side < 0 else (e1, e0)
                keep_u = [u for u in np.linspace(us[0], us[1], 80) if lo_z(u) >= z_lo and hi_z(u) <= z_hi]
                if len(keep_u) >= 2 and abs(keep_u[-1] - keep_u[0]) * sq(lo_z(keep_u[-1])) >= 2.0:
                    u0, u1 = keep_u[0], keep_u[-1]
                    holes.append(("vein", np.array([[u0, lo_z(u0)], [u1, lo_z(u1)], [u1, hi_z(u1)], [u0, hi_z(u0)]])))
                z0 += slot_v + vein_v
    sites = np.zeros((0, 2))
    outline = np.array([[-300, -10], [300, -10], [300, es.height + 10], [-300, es.height + 10]])
    d2, lo2, h2 = plan_sdf(outline, holes, round_r=min(1.3, es.web / 2 - 0.05), tip_r=0)
    from scipy.ndimage import map_coordinates

    tip_r = (cm.min_load + cm.thin_margin) / 2 + 0.1
    Ho = es.height * (1 + T / (es.depth / 2))
    zz_ = np.linspace(0, Ho, 2000)
    Bo = (es.depth / 2 + T) * sh.prof(zz_, Ho)
    z_cap = float(zz_[np.argmax(Bo < tip_r)])
    x_cap = float(sh.cx(z_cap))
    b_cap = tip_r
    a_cap = float((es.length / 2 + T) * sh.prof(z_cap, Ho))
    c_cap = 2.2

    def sdf(X, Y, Z):
        e = 0.3
        def norm(grow):  # walls lean: horizontal distance over |grad| is the true distance
            d, ph, A = sh.sdist(X, Y, Z, grow)
            dz = (sh.sdist(X, Y, Z + e, grow)[0] - sh.sdist(X, Y, Z - e, grow)[0]) / (2 * e)
            return d / np.sqrt(1 + dz * dz), ph, A
        d_in, ph, A = norm(0.0)
        d_out, _, _ = norm(T)
        solid = np.maximum(d_out, -d_in)
        # blunt point: cut where the narrow side is 2 tip_r thick and cap with a dome tangent to it
        ell = (np.sqrt(((X - x_cap) / a_cap) ** 2 + (Y / b_cap) ** 2 + ((Z - z_cap) / c_cap) ** 2) - 1) * min(a_cap, b_cap, c_cap)
        solid = np.minimum(np.maximum(solid, Z - z_cap), np.maximum(ell, z_cap - Z))
        u = sh.arc(ph, A)
        g = np.stack([(u - lo2[0]) / h2, (Z - lo2[1]) / h2])
        dp = map_coordinates(d2, g.reshape(2, -1), order=1, mode="nearest").reshape(X.shape)
        return np.maximum(solid, dp)

    A0, B0 = es.length / 2, es.depth / 2
    Ho = es.height * (1 + T / B0)
    bbox = (np.array([-A0 - es.sweep * (Ho / es.height) ** 2 - T - 4, -B0 - T - 4, -4]), np.array([A0 + T + 4, B0 + T + 4, Ho + 4]))
    return [], dict(slots=len(holes)), [], [(sdf, bbox)], 0.0  # opening = print base at z = 0


def ear_frame(head: Head, s: Sizes, side=1, tilt_out=22.0, lean_back=15.0):
    """Approximate ear on the preview head: centre, and axes (front, outward, up) of its plane."""
    wall_P = None
    u = s.front_to_ear + 14.0
    th = np.interp(u, head.arc, head.th)
    sc = float(head.below(np.array(-(s.band_to_tragus - 6)))) if s.band_to_tragus > 6 else 1.0
    c = np.array([head.a * math.cos(th) * sc, side * head.b * math.sin(th) * sc, -(s.band_to_tragus - 6)])
    n = np.array([head.b * math.cos(th), side * head.a * math.sin(th), 0.0])
    n /= np.linalg.norm(n)
    f = np.array([-n[1] * side, n[0] * side, 0.0]) * side  # tangent toward the face
    if f[0] < 0:
        f = -f
    up = np.array([0, 0, 1.0])
    # stand the ear out from the head (rotate about up) and lean its top back
    a = D(tilt_out) * side
    def rot(v, k, ang):
        k = k / np.linalg.norm(k)
        return v * math.cos(ang) + np.cross(k, v) * math.sin(ang) + k * (k @ v) * (1 - math.cos(ang))
    f2 = rot(f, up, -a * 1.0)
    n2 = rot(n, up, -a * 1.0)
    b = D(lean_back)
    up2 = rot(up, n2, b * side)
    f2 = rot(f2, n2, b * side)
    return c + n2 * 3.0, f2, n2, up2


def ear_mesh(head: Head, s: Sizes, side=1, n=40):
    c, f, nv, up = ear_frame(head, s, side)
    th, ph = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, n, endpoint=False), indexing="ij")
    X = np.sin(th) * np.cos(ph) * 17.0
    Y = np.sin(th) * np.sin(ph) * 4.5
    Z = np.cos(th) * 31.0
    V = c + X.reshape(-1, 1) * f + Y.reshape(-1, 1) * nv + Z.reshape(-1, 1) * up
    F = []
    for i in range(n - 1):
        for j in range(n):
            a_, b_ = i * n + j, i * n + (j + 1) % n
            F += [(a_, b_, b_ + n), (a_, b_ + n, a_ + n)]
    return V, np.array(F)


def eartip_worn(m, head: Head, s: Sizes, side=1, depth_on=21.0):
    """Place the printed tip over the top of the ear (mirrored for the other side)."""
    c, f, nv, up = ear_frame(head, s, side)
    V = m.vertices.copy()
    if side < 0:
        V[:, 1] *= -1
    base = c + up * (31.0 - depth_on)
    W = base + V[:, :1] * f + V[:, 1:2] * nv + V[:, 2:3] * up
    F = m.faces if side > 0 else m.faces[:, ::-1]
    return W, F


# ----------------------------------------------------------------------------------------------
# Design 5: antler - a branching antler on a headband clip; every branch climbs within a cone.
@dataclass
class Antler:
    """Free-standing antler that slides onto a headband; grows only within the printable cone."""
    side: int = _f(1, "1 = wearer's left (tines curve outward to +y), -1 = right")
    beam_length: float = _f(125.0, "length of the main beam")
    sweep: float = _f(34.0, "how far the beam leans back near its top, degrees from vertical (< 90 - min_slope)")
    tines: int = _f(5, "number of tines along the beam")
    tine_length: float = _f(50.0, "length of the longest tine")
    beam_radius: float = _f(4.2, "beam radius at the base")
    tip_radius: float = _f(1.25, "radius at every tip (load-bearing minimum applies)")
    band_width: float = _f(10.5, "headband slot width")
    band_thickness: float = _f(3.6, "headband slot height (below its pointed roof)")
    gnarl: float = _f(1.0, "how much the branches meander")


def grow_branch(p, d, L, r0, r1, slope, rng, steer, gnarl, step=1.4):
    """A tapered branch from p, starting along d, steered by steer(i, d) -> preferred direction;
    every step keeps at least `slope` degrees of elevation."""
    smin = math.sin(D(slope))
    n = max(3, int(L / step))
    P = [np.array(p, float)]
    d = np.array(d, float) / np.linalg.norm(d)
    w = np.zeros(3)
    for i in range(1, n):
        w = 0.85 * w + rng.normal(0, 0.035 * gnarl, 3)
        tgt = steer(i / n, d)
        d = d + 0.10 * (tgt - d) + w
        d /= np.linalg.norm(d)
        if d[2] < smin:  # lift back into the printable cone, keeping the heading
            h = d[:2] / (np.linalg.norm(d[:2]) + 1e-9)
            d = np.array([h[0] * math.cos(math.asin(smin)), h[1] * math.cos(math.asin(smin)), smin])
        P.append(P[-1] + d * step)
    P = np.array(P)
    R = r1 + (r0 - r1) * (1 - np.linspace(0, 1, n)) ** 0.9
    return P, R


def design_antler(head: Head, cm: Common, an: Antler):
    rng = np.random.default_rng(cm.seed)
    slope = cm.min_slope + 2
    sg_ = 1 if an.side >= 0 else -1
    # pedestal: block with a slot for the headband (running side to side) under a pointed roof
    bw, bt = an.band_width, an.band_thickness
    t = math.tan(D(slope + 3))
    roof = bw / 2 * t
    bx, by = bw + 7.0, 16.0
    floor = 3.2
    bz = floor + bt + roof + 3.5
    z_slot0 = floor

    def block(X, Y, Z):
        zc_, hz = (bz - 4.0) / 2, (bz + 4.0) / 2  # runs 4 mm below the plate: the cut leaves square bottom edges
        q = np.stack([np.abs(X) - bx / 2, np.abs(Y) - by / 2, np.abs(Z - zc_) - hz])
        box = np.linalg.norm(np.maximum(q + 2.0, 0), axis=0) + np.minimum(q.max(0) + 2.0, 0) - 2.0  # rounded box
        # slot: |x| <= bw/2, z0 <= z <= z0 + bt, plus the roof |x| <= (z0 + bt + roof - z) / t
        sx = np.abs(X) - bw / 2
        roof_d = (np.abs(X) * t + (Z - (z_slot0 + bt + roof))) / math.sqrt(1 + t * t)
        slot = np.maximum(np.maximum(sx, z_slot0 - Z), roof_d)
        return np.maximum(box, -slot)

    chains = []
    base = np.array([0.0, 0.0, bz - 1.5])
    lean = D(an.sweep)
    back = np.array([-math.sin(lean), 0.18 * sg_, math.cos(lean)])
    back /= np.linalg.norm(back)
    beam, Rb = grow_branch(base, [0, 0, 1], an.beam_length, an.beam_radius, an.tip_radius * 1.3, slope, rng,
                           lambda f, d: np.array([0, 0, 1.0]) * (1 - f) + back * f + np.array([0.25, 0, 0]) * max(f - 0.8, 0) * 4,
                           an.gnarl)
    chains.append((beam, Rb, False, False, "load"))
    sbeam = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(beam, axis=0), axis=1))])
    tines = []
    for k in range(an.tines):
        f = 0.22 + 0.62 * k / max(an.tines - 1, 1)
        i = int(np.searchsorted(sbeam, f * sbeam[-1]))
        p = beam[i]
        # alternate forward and outward tines; lower ones longer
        az = (0.0 if k % 2 == 0 else 55.0 * sg_) + rng.normal(0, 8)
        el = slope + 6 + 10 * rng.random()
        d = np.array([math.cos(D(el)) * math.cos(D(az)), math.cos(D(el)) * math.sin(D(az)), math.sin(D(el))])
        L = an.tine_length * (1.0 - 0.45 * f) * rng.uniform(0.85, 1.1)
        r0 = min(Rb[i] * 0.78, an.beam_radius * 0.7)
        up = np.array([0, 0, 1.0])
        P, R = grow_branch(p, d, L, r0, an.tip_radius, slope, rng, lambda ff, dd, d0=d: d0 * (1 - ff) + up * ff * 0.7, an.gnarl)
        tines.append((P, R))
        # a small fork near the end of the longer tines
        if L > 26:
            j = int(len(P) * 0.6)
            az2 = math.degrees(math.atan2(P[j, 1] - P[j - 1, 1], P[j, 0] - P[j - 1, 0])) + 50 * (1 if k % 2 else -1) * sg_
            d2 = np.array([math.cos(D(slope + 8)) * math.cos(D(az2)), math.cos(D(slope + 8)) * math.sin(D(az2)), math.sin(D(slope + 8))])
            P2, R2 = grow_branch(P[j], d2, L * 0.38, max(R[j] * 0.85, an.tip_radius), an.tip_radius, slope, rng,
                                 lambda ff, dd, d0=d2: d0 * (1 - ff) + up * ff * 0.6, an.gnarl)
            tines.append((P2, R2))
    # crown of the beam: a two-point fork at the top
    for azd in (25, -35):
        j = int(len(beam) * 0.9)
        az = math.degrees(math.atan2(back[1], back[0])) + azd * sg_
        d = np.array([math.cos(D(slope + 5)) * math.cos(D(az)), math.cos(D(slope + 5)) * math.sin(D(az)), math.sin(D(slope + 5))])
        P, R = grow_branch(beam[j], d, 20, max(Rb[j] * 0.85, an.tip_radius), an.tip_radius, slope, rng,
                           lambda ff, dd, d0=d: d0 * (1 - ff) + np.array([0, 0, 1.0]) * ff * 0.5, an.gnarl)
        tines.append((P, R))
    # keep tines clear of each other (shorten any that come within a gap of another)
    from scipy.spatial import cKDTree
    placed = [beam]
    for P, R in tines:
        others = cKDTree(np.vstack([q for q in placed]))
        if others.query(P[0])[0] > 1.0:  # its parent was shortened: it would start in mid-air
            continue
        dd, _ = others.query(P)
        bad = np.nonzero((dd < R + 2.0 + 3.0) & (np.arange(len(P)) > 6))[0]
        if len(bad):
            P, R = P[:bad[0]], R[:bad[0]]
            if len(P) < 6:
                continue
            R = np.maximum(R, an.tip_radius)
        chains.append((P, R, False, False, "load"))
        placed.append(P)
    bbox = (np.array([-bx / 2 - 3, -by / 2 - 3, -1]), np.array([bx / 2 + 3, by / 2 + 3, bz + 1]))
    return chains, dict(tines=len(chains) - 1, slope_design=slope), [], [(block, bbox)], 0.0


def headband_mesh(head: Head, an: Antler, x0=8.0):
    """A plain headband over the top of the head (for previews), and its centre line and normals."""
    a, b, H = head.a, head.b, head.H
    bw, bt = an.band_width, an.band_thickness
    ys = np.linspace(-b * 0.97, b * 0.97, 160)
    top = H * np.sqrt(np.clip(1 - (x0 / a) ** 2 - (ys / b) ** 2, 0, 1))
    P = np.c_[np.full_like(ys, x0), ys, top + 1.5 + bt / 2]
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    N = np.cross(T, [1.0, 0, 0])
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    N *= np.sign(N[:, 2:3] + 1e-9)
    V, F = [], []
    for p, n in zip(P, N):
        for dx, dn in ((-bw / 2, -bt / 2), (bw / 2, -bt / 2), (bw / 2, bt / 2), (-bw / 2, bt / 2)):
            V.append(p + [dx, 0, 0] + n * dn)
    for i in range(len(P) - 1):
        for k in range(4):
            a0, a1 = i * 4 + k, i * 4 + (k + 1) % 4
            F += [(a0, a1, a1 + 4), (a0, a1 + 4, a0 + 4)]
    return np.array(V), np.array(F), P, N, ys


def antler_worn(m, head: Head, an: Antler, spread=42.0):
    """A mirrored pair on the headband, each standing square on it."""
    V, F, P, N, ys = headband_mesh(head, an)
    worn = []
    for sd in (1, -1):
        i = int(np.argmin(np.abs(ys - spread * sd)))
        ang = math.atan2(-N[i, 1], N[i, 2])
        Vm = m.vertices.copy()
        if sd < 0:
            Vm[:, 1] *= -1
        Vm[:, 2] -= 3.2 + an.band_thickness / 2  # slot centre onto the band centre
        c, s_ = math.cos(ang), math.sin(ang)
        R = np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]])
        worn.append((Vm @ R.T + P[i], m.faces if sd > 0 else m.faces[:, ::-1]))
    return worn, [(V, F, 3)]


def preview_scene(design, m, head, s: Sizes, ds, lift):
    """How each design is shown on the head: placed pieces, extra props, camera, labels."""
    if design == "eartip":
        worn = [eartip_worn(m, head, s, sd) for sd in (1, -1)]
        ears = [ear_mesh(head, s, sd) + (1,) for sd in (1, -1)]
        return dict(worn=worn, extra=ears, hero=(70, 8), frame=np.vstack([worn[0][0], ears[0][0]]),
                    small_views=((0, 5), (180, 10)), small_titles=("front", "back"))
    if design == "antler":
        worn, extra = antler_worn(m, head, ds)
        return dict(worn=worn, extra=extra, hero=(28, 14), frame=np.vstack([w[0] for w in worn] + [extra[0][0]]))
    worn = [(m.vertices - [0, 0, lift], m.faces)]
    if design in ("masque", "phantom"):
        return dict(worn=worn, nose=LAST_NOSE[0], hero=(25, 6) if design == "masque" else (38, 4))
    return dict(worn=worn, hero=(32, 18))


AUTO_VOXEL = {"cathedral": 0.4, "masque": 0.4, "phantom": 0.4, "eartip": 0.25, "antler": 0.3}

TITLES = {
    "cathedral": "cathedral - gothic circlet, stands on its own band",
    "masque": "masque - gothic half-mask, prints standing on its lower edge",
    "phantom": "phantom - three-quarter lace mask, prints standing on its jaw edge",
    "eartip": "eartip - leaf-veined elf ear tip, prints standing on its opening",
    "antler": "antler - grows only inside the printable cone, slides onto a headband",
}


# ----------------------------------------------------------------------------------------------
DESIGNS = {
    "cathedral": (Cathedral, design_cathedral),
    "masque": (Masque, design_masque),
    "phantom": (Phantom, design_phantom),
    "eartip": (Eartip, design_eartip),
    "antler": (Antler, design_antler),
}


def build_solid_field(chains, solids, vox, k, margin=5.0):
    """Smooth union of strut chains (build_field) and direct SDF solids on one voxel grid."""
    los, his = [], []
    if chains:
        F0, lo0 = build_field(chains, vox, k)
        los.append(lo0)
        his.append(lo0 + vox * (np.array(F0.shape) - 1))
    for _, (blo, bhi) in solids:
        los.append(np.asarray(blo, float) - margin)
        his.append(np.asarray(bhi, float) + margin)
    lo = np.min(los, 0)
    if chains:  # keep the chain grid aligned
        lo = lo0 - np.ceil((lo0 - lo) / vox) * vox
    dims = np.ceil((np.max(his, 0) - lo) / vox).astype(int) + 1
    F = np.full(dims, margin, np.float32)
    if chains:
        o = np.round((lo0 - lo) / vox).astype(int)
        F[o[0]:o[0] + F0.shape[0], o[1]:o[1] + F0.shape[1], o[2]:o[2] + F0.shape[2]] = F0
    for f, (blo, bhi) in solids:
        i0 = np.maximum(np.floor((np.asarray(blo) - lo) / vox).astype(int), 0)
        i1 = np.minimum(np.ceil((np.asarray(bhi) - lo) / vox).astype(int) + 1, dims)
        ys = lo[1] + vox * np.arange(i0[1], i1[1])
        zs = lo[2] + vox * np.arange(i0[2], i1[2])
        for x0 in range(i0[0], i1[0], 16):
            x1 = min(x0 + 16, i1[0])
            xs = lo[0] + vox * np.arange(x0, x1)
            X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
            d = np.clip(f(X, Y, Z), -margin, margin).astype(np.float32)
            cur = F[x0:x1, i0[1]:i1[1], i0[2]:i1[2]]
            F[x0:x1, i0[1]:i1[1], i0[2]:i1[2]] = -np.log(np.exp(-k * cur) + np.exp(-k * d)) / k
    return F, lo


def generate(s: Sizes, cm: Common, design, ds, verbose=True):
    """Build one design. Returns the mesh in print position (flat base on z = 0), the head, the
    chains and the height the piece was lifted by (worn position = mesh shifted down by it)."""
    t0 = time.time()
    log = print if verbose else (lambda *a: None)
    if cm.voxel <= 0:
        from dataclasses import replace
        cm = replace(cm, voxel=AUTO_VOXEL.get(design, 0.4))
    head = Head(s)
    fn = DESIGNS[design][1]
    res = fn(head, cm, ds, s) if "s" in fn.__code__.co_varnames[:fn.__code__.co_argcount] else fn(head, cm, ds)
    chains, info = res[0], res[1]
    cuts = res[2] if len(res) > 2 else []
    solids = res[3] if len(res) > 3 else []
    lift = res[4] if len(res) > 4 else 0.0
    chains = enforce_thickness(chains, cm)
    log(f"  {len(chains)} struts, {', '.join(f'{k} {v:.4g}' if isinstance(v, float) else f'{k} {v}' for k, v in info.items())}"
        + (f"; shallowest strut {chain_slopes(chains):.1f} deg" if chains else "") + f" ({time.time() - t0:.1f}s)")
    F, lo = build_solid_field([c[:3] for c in chains], solids, cm.voxel, cm.blend)
    for f, c in cuts:  # holes: subtract within a box around each
        i0 = np.maximum(((c - 12 - lo) / cm.voxel).astype(int), 0)
        i1 = np.minimum(((c + 12 - lo) / cm.voxel).astype(int), F.shape)
        g = [lo[k] + cm.voxel * np.arange(i0[k], i1[k]) for k in range(3)]
        X, Y, Z = np.meshgrid(*g, indexing="ij")
        F[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]] = np.maximum(F[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]], -f(X, Y, Z))
    log(f"  field {F.shape} ({time.time() - t0:.1f}s)")
    m = mesh_from_field(F, lo, cm.voxel, cm.smooth, cm.target_faces, -lift)
    log(f"  mesh {len(m.faces)} tris, watertight={m.is_watertight} ({time.time() - t0:.1f}s)")
    print_thickness(thickness_report(m, F, lo, cm.voxel, chains, cm), cm)
    m.apply_translation([0, 0, lift])
    return m, head, chains, lift


def save_canvas(canvas, path, title, labels=(), footer=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    top = 46 if title else 0
    bot = 30 if footer else 0
    Hc, Wc = canvas.shape[:2]
    full = np.zeros((Hc + top + bot, Wc, 3)) + np.array([0.17, 0.17, 0.19])
    full[top:top + Hc] = canvas
    fig = plt.figure(figsize=(Wc / 100, full.shape[0] / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(full, interpolation="none")
    ax.set_axis_off()
    for t, x, y in labels:
        ax.text(x, top + y + 12, t, color="#d8d8d8", ha="center", va="top", fontsize=12)
    if title:
        ax.text(Wc / 2, 12, title, color="w", ha="center", va="top", fontsize=16)
    if footer:
        ax.text(10, full.shape[0] - 8, footer, color="#aaaaaa", ha="left", va="bottom", fontsize=11)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def render_check(m, rep, path, title, size=640):
    """Print orientation, seen from below and from the side; red = overhang past the limit."""
    mat = np.where(rep["bad"], 2, 0)
    V = m.vertices
    lo, hi = V.min(0), V.max(0)
    pad = 15
    pv = np.array([[lo[0] - pad, lo[1] - pad, -0.6], [hi[0] + pad, lo[1] - pad, -0.6],
                   [hi[0] + pad, hi[1] + pad, -0.6], [lo[0] - pad, hi[1] + pad, -0.6]])
    pf = np.array([[0, 1, 2], [0, 2, 3]])
    views = [("on the plate", 30, 20), ("from below, front", 20, -40), ("from below, back", 200, -40)]
    imgs = render_views([(V, m.faces, mat), (pv, pf, 3)], [(30, 20)], size=size, frame=V)
    imgs += render_views([(V, m.faces, mat)], [(a, e) for _, a, e in views[1:]], size=size, frame=V)
    save_sheet(imgs, [n for n, _, _ in views], path, title=title)


def render_showcase(m, head, path, title, footer, lift=0.0, nose=None, hero=(32, 18), rep=None, size=640,
                    worn=None, extra=(), frame=None, small_views=((0, 5), (90, 5)), small_titles=("front", "side")):
    """Presentation sheet: hero view on the head, front and side views, and the piece as it
    sits on the build plate (overhangs past the limit in red). worn = [(V, F)] replaces the piece
    on the head (e.g. a placed pair); extra = more (V, F, material) for the head scene."""
    hv, hf = head_mesh(head, nose=nose)
    pieces = [(m.vertices - [0, 0, lift], m.faces, 0)] if worn is None else [(V, F, 0) for V, F in worn]
    objs = pieces + [(hv, hf, 1)] + list(extra)
    fr = frame if frame is not None else np.vstack([p[0] for p in pieces])
    big = render_views(objs, [hero], size=2 * size, frame=fr, zoom=0.92)[0]
    sm = size * 2 // 3
    small = render_views(objs, list(small_views), size=sm, frame=fr, zoom=0.92)
    V = m.vertices
    lo, hi = V.min(0), V.max(0)
    pad = 12
    pv = np.array([[lo[0] - pad, lo[1] - pad, -0.4], [hi[0] + pad, lo[1] - pad, -0.4],
                   [hi[0] + pad, hi[1] + pad, -0.4], [lo[0] - pad, hi[1] + pad, -0.4]])
    mat = np.where(rep["bad"], 2, 0) if rep is not None else 0
    small += render_views([(V, m.faces, mat), (pv, np.array([[0, 1, 2], [0, 2, 3]]), 3)], [(35, 22)], size=sm,
                          frame=V, zoom=0.9)
    col = np.vstack(small)
    if col.shape[0] < big.shape[0]:
        col = np.vstack([col, np.zeros((big.shape[0] - col.shape[0], col.shape[1], 3)) + 0.17])
    canvas = np.concatenate([big, col[:big.shape[0]]], axis=1)
    labels = [("", 0, 0), (small_titles[0], big.shape[1] + sm / 2, 0), (small_titles[1], big.shape[1] + sm / 2, sm),
              ("as printed: flat base on the plate, red = overhang", big.shape[1] + sm / 2, 2 * sm)]
    save_canvas(canvas, path, title, labels, footer)


# ----------------------------------------------------------------------------------------------
def _add_dataclass_args(ap, dc, title):
    g = ap.add_argument_group(title)
    for f in fields(dc):
        name = "--" + f.name.replace("_", "-")
        if f.type in (bool, "bool"):
            g.add_argument(name, type=lambda x: x.lower() in ("1", "true", "yes", "on"), default=f.default,
                           help=f.metadata["help"] + f" (default {f.default})")
        else:
            g.add_argument(name, type=type(f.default), default=f.default, help=f.metadata["help"] + f" (default {f.default})")


def main():
    import re
    import contextlib
    import io
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--design", choices=list(DESIGNS), default="cathedral")
    known, _ = pre.parse_known_args()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--design", choices=list(DESIGNS), default="cathedral",
                    help="which piece to build; --design NAME --help lists that design's options")
    _add_dataclass_args(ap, Sizes, "head measurements (mm, as in crown_generator.py)")
    _add_dataclass_args(ap, Common, "print rules and mesh")
    dcls = DESIGNS[known.design][0]
    _add_dataclass_args(ap, dcls, f"{known.design} style")
    ap.add_argument("--out", help="output STL (default: <design>.stl)")
    ap.add_argument("--preview", help="also render a presentation PNG (on a head, plus the piece on the plate)")
    ap.add_argument("--check-render", help="also render the print orientation from below, overhangs in red")
    args = ap.parse_args()
    s = Sizes(**{f.name: getattr(args, f.name) for f in fields(Sizes)})
    cm = Common(**{f.name: getattr(args, f.name) for f in fields(Common)})
    ds = dcls(**{f.name: getattr(args, f.name) for f in fields(dcls)})
    out = args.out or f"{args.design}.stl"
    print(f"generating {args.design}")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        m, head, chains, lift = generate(s, cm, args.design, ds)
        rep = overhang_report(m, cm.check_angle)
        print_report(rep, cm.check_angle)
    log = buf.getvalue()
    print(log, end="")
    m.export(out)
    e = m.extents
    thin = int(re.search(r"thin regions .*?: (\d+)", log).group(1))
    share = 100 * rep["overhang_area"] / max(rep["down_area"], 1)
    big = sum(1 for q in rep["patches"] if q[0] >= 10.0 and q[3] > 3.0)
    ok = m.is_watertight and thin == 0 and len(rep["minima"]) == 0 and big == 0
    print(f"wrote {out}: {e[0]:.0f} x {e[1]:.0f} x {e[2]:.0f} mm, {m.volume / 1000:.1f} cm3 (~{m.volume / 1000 * 1.24:.0f} g PLA), "
          f"watertight={m.is_watertight}; flat base on z = 0")
    print(f"printability: {'PASS' if ok else 'CHECK'} (no thin regions, no loose minima, no overhang patch of 10 mm2 or more that is over 3 mm wide"
          f"{'' if ok else ' - see the report above'})")
    footer = (f"{e[0]:.0f} x {e[1]:.0f} x {e[2]:.0f} mm, {m.volume / 1000:.1f} cm3 (~{m.volume / 1000 * 1.24:.0f} g PLA), "
              f"watertight={m.is_watertight}  |  overhang > {cm.check_angle:.0f} deg: {share:.2f}% of down-facing area  |  "
              f"loose minima: {len(rep['minima'])}  |  thin regions: {thin}  |  printability {'PASS' if ok else 'CHECK'}")
    if args.preview:
        sc = preview_scene(args.design, m, head, s, ds, lift)
        render_showcase(m, head, args.preview, TITLES[args.design] + ", no supports", footer, rep=rep, **sc)
        print(f"wrote {args.preview}")
    if args.check_render:
        render_check(m, rep, args.check_render, f"{args.design}: red = overhang past {cm.check_angle:.0f} deg")
        print(f"wrote {args.check_render}")


if __name__ == "__main__":
    main()
