#!/usr/bin/env python3
"""Parametric organic-lattice crown (open-back tiara with swept spikes) -> watertight STL, sizes in mm.

  python crown_generator.py                                   # average head -> crown.stl
  python crown_generator.py --circumference 548 --front-to-back 280 --out anna.stl --preview anna.png
  python crown_generator.py --diagram measurements.png --no-stl
"""
import argparse
import math
import time
from dataclasses import dataclass, field, fields

import numpy as np
from scipy.spatial import Voronoi, cKDTree


def _f(default, help_):
    return field(default=default, metadata={"help": help_})


@dataclass
class Sizes:
    """Head measurements, all taken with a tape; numbers match the measurement diagram."""
    circumference: float = _f(565.0, "(1) around the head along the band line: mid-forehead, just above the ears, widest point at the back")
    front_to_back: float = _f(290.0, "(2) over the top: band line at mid-forehead to band line at the back of the head")
    ear_to_ear: float = _f(260.0, "(3) over the top: band line above one ear to band line above the other")
    brow_to_band: float = _f(25.0, "(4) top of the eyebrows up to the band line on the forehead")
    front_to_ear: float = _f(125.0, "(5) along the band line: forehead centre to where the ear joins the head at the front")
    band_to_tragus: float = _f(45.0, "(6) band line straight down to the tragus (nub in front of the ear canal)")


@dataclass
class Style:
    """Look and print settings."""
    front_height: float = _f(78.0, "lattice height above the band at the front")
    side_height: float = _f(38.0, "lattice height above the band at the temples")
    back_extent: float = _f(70.0, "how far the band reaches behind the front of the ear")
    cell: float = _f(19.0, "mean lattice cell size")
    strut: float = _f(1.25, "lattice strut radius")
    rim: float = _f(1.9, "outline strut radius")
    band: float = _f(2.3, "bottom band strut radius")
    cheek_reach: float = _f(0.45, "cheek point position, as a fraction of front-to-ear (smaller = further forward)")
    cheek_round: float = _f(7.0, "corner radius of the cheek tip")
    joint_round: float = _f(14.0, "fillet size where the side panels join the band")
    base_drop: float = _f(36.0, "flat print base of the side panels, this far below the tragus")
    base_width: float = _f(4.0, "width of the flat print base strip (>= 3)")
    horns: int = _f(7, "number of horns, evenly spaced along the crown top (odd: one at the front centre)")
    horn_length: float = _f(130.0, "length of the front horn")
    horn_angle: float = _f(30.0, "common end direction of the horns: degrees above horizontal, pointing back")
    horn_spread: float = _f(0.10, "sideways fan-out of the horn ends (0 = all exactly parallel)")
    horn_taper: float = _f(0.3, "how much shorter the rearmost horns are than the front one (fraction)")
    spike_scale: float = _f(1.0, "horn length multiplier (0 = no horns)")
    horn_tip_diameter: float = _f(4.0, "diameter of the ball each horn ends in, mm")
    horn_root: float = _f(50.0, "arches between neighbouring horns join each horn this far (mm) up from its root (0 = no arches)")
    clearance: float = _f(1.0, "minimum gap between head and the inner surface (hair, comfort)")
    blend: float = _f(0.9, "smooth-union sharpness, 1/mm; lower = more webbed, molten look")
    elastic_loops: bool = _f(True, "add a small loop at each back end for an elastic cord")
    seed: int = _f(7, "random seed of the lattice")
    voxel: float = _f(0.45, "mesh resolution (voxel size)")
    smooth: int = _f(8, "Taubin smoothing iterations")
    target_faces: int = _f(600000, "decimate to about this many triangles (0 = keep all)")


ELONG = 1.3  # cells are this much taller than wide


def offset(st, r):
    # struts sit on the head; ln2/k pays for the inward bulge of webbed junctions
    return st.clearance + r + math.log(2) / st.blend


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def poly_sdf(px, py, V):
    """Signed distance to a closed polygon (negative inside)."""
    d = (px - V[0, 0]) ** 2 + (py - V[0, 1]) ** 2
    s = np.ones(np.broadcast(px, py).shape)
    for i in range(len(V)):
        a, b = V[i], V[i - 1]
        ex, ey = b[0] - a[0], b[1] - a[1]
        wx, wy = px - a[0], py - a[1]
        h = np.clip((wx * ex + wy * ey) / (ex * ex + ey * ey), 0, 1)
        d = np.minimum(d, (wx - ex * h) ** 2 + (wy - ey * h) ** 2)
        c1, c2, c3 = py >= a[1], py < b[1], ex * wy > ey * wx
        s = np.where((c1 & c2 & c3) | (~c1 & ~c2 & ~c3), -s, s)
    return s * np.sqrt(d)


def fillet(V, i, r, n=10):
    """Replace polygon corner i with a circular arc of radius r."""
    p, a, b = V[i], V[i - 1], V[(i + 1) % len(V)]
    ea, eb = (a - p) / np.linalg.norm(a - p), (b - p) / np.linalg.norm(b - p)
    half = math.acos(np.clip(ea @ eb, -1, 1)) / 2
    tdist = r / math.tan(half)
    c = p + (ea + eb) / np.linalg.norm(ea + eb) * r / math.sin(half)
    pa, pb = p + ea * tdist, p + eb * tdist
    a0, a1 = math.atan2(*(pa - c)[::-1]), math.atan2(*(pb - c)[::-1])
    da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
    arc = [c + r * np.array([math.cos(a0 + da * k / n), math.sin(a0 + da * k / n)]) for k in range(n + 1)]
    return np.vstack([V[:i], arc, V[i + 1:]])


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


# ----------------------------------------------------------------------------------------------
def ellipse_perimeter(a, b):
    h = ((a - b) / (a + b)) ** 2
    return math.pi * (a + b) * (1 + 3 * h / (10 + math.sqrt(4 - 3 * h)))  # Ramanujan


def head_axes(s: Sizes):
    """Half length a, half width b and dome height H from the three tape loops."""
    from scipy.optimize import least_squares

    def res(x):
        a, b, H = x
        return [ellipse_perimeter(a, b) - s.circumference,
                ellipse_perimeter(a, H) / 2 - s.front_to_back,
                ellipse_perimeter(b, H) / 2 - s.ear_to_ear]
    r = s.circumference / (2 * math.pi)
    sol = least_squares(res, [r * 1.1, r * 0.9, r * 0.9], bounds=([20, 20, 20], [300, 300, 300]))
    if max(abs(e) for e in sol.fun) > 2.0:
        raise SystemExit(f"Measurements 1-3 don't fit a head shape (off by {max(abs(e) for e in sol.fun):.0f} mm); "
                         "re-check circumference, front-to-back and ear-to-ear.")
    a, b, H = sol.x
    if not (0.95 <= a / b <= 1.6 and 0.6 <= H / b <= 1.6):
        raise SystemExit(f"Measurements 1-3 give an implausible head (half length {a:.0f}, half width {b:.0f}, "
                         f"dome height {H:.0f} mm); re-check circumference, front-to-back and ear-to-ear.")
    return a, b, H


class Head:
    """Head as an elliptic band with an ellipsoid dome above it and vertical sides below.

    Surface coords: u = arc length along the band from the forehead centre (+ = wearer's left),
    v = arc length up the dome from the band (below the band: plain height)."""

    def __init__(self, s: Sizes):
        self.a, self.b, self.H = head_axes(s)
        self.chin = s.brow_to_band + 125
        self.th = np.linspace(0, np.pi, 4001)
        x, y = self.a * np.cos(self.th), self.b * np.sin(self.th)
        self.arc = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
        self.tg = np.linspace(0, np.pi / 2 * 0.995, 400)

    def surf(self, u, v):
        u, v = np.atleast_1d(np.asarray(u, float)), np.atleast_1d(np.asarray(v, float))
        th = np.interp(np.abs(u), self.arc, self.th) * np.sign(u)
        bx, by = self.a * np.cos(th), self.b * np.sin(th)
        r = np.hypot(bx, by)
        tg = self.tg
        ds = np.sqrt((r[:, None] * np.sin(tg)) ** 2 + (self.H * np.cos(tg)) ** 2)
        s = np.concatenate([np.zeros((len(r), 1)), np.cumsum((ds[:, 1:] + ds[:, :-1]) / 2 * np.diff(tg), 1)], 1)
        vp = np.minimum(np.maximum(v, 0), s[:, -1])
        i = np.clip((s < vp[:, None]).sum(1) - 1, 0, len(tg) - 2)
        rows = np.arange(len(r))
        f = (vp - s[rows, i]) / (s[rows, i + 1] - s[rows, i])
        t = tg[i] + f * (tg[i + 1] - tg[i])
        up = v >= 0
        scale = np.where(up, np.cos(t), self.below(v))
        z = np.where(up, self.H * np.sin(t), v)
        return np.stack([bx * scale, by * scale, z], -1)

    def below(self, z):
        # face narrows towards the cheeks and jaw
        return np.clip(1 - (np.minimum(z, 0) / self.chin) ** 2, 0.05, 1) ** 0.4

    def frame(self, u, v, h=0.25):
        pu = (self.surf(u + h, v) - self.surf(u - h, v))
        pv = (self.surf(u, v + h) - self.surf(u, v - h))
        n = np.cross(pu, pv)
        unit = lambda w: w / np.linalg.norm(w, axis=-1, keepdims=True)
        return unit(pu), unit(pv), unit(n)

    def map(self, u, v, n):
        _, _, nn = self.frame(u, v)
        return self.surf(u, v) + np.asarray(n, float).reshape(-1, 1) * nn


# ----------------------------------------------------------------------------------------------
class Design:
    """2D silhouette of the crown in head surface coords (symmetric in u)."""

    def __init__(self, s: Sizes, st: Style):
        self.s, self.st = s, st
        self.ue = s.front_to_ear
        self.uend = self.ue + st.back_extent
        self.vdrop = max(s.brow_to_band - 6, 4)
        bt = s.band_to_tragus
        ue = self.ue
        self.vbase = -(bt + st.base_drop)  # flat print base, below the ear lobe
        # side panel: temple -> cheek point -> flat bottom under the ear -> behind the ear
        self.tip = np.array([ue * st.cheek_reach, -(s.brow_to_band + 25)])
        vb = self.vbase
        self.side_poly = np.array([[ue - 24, 3], self.tip, [ue - 30, vb + 7], [ue - 20, vb], [ue + 50, vb],
                                   [ue + 60, vb + 8], [ue + 66, vb + 28], [ue + 67, 3]])
        self.side_poly = fillet(self.side_poly, 1, st.cheek_round)  # blunt, comfortable cheek tip
        self.ear_c, self.ear_ax = np.array([ue + 14, -(bt - 4)]), np.array([18.0, 29.0])
        m = max(st.horns // 2, 1)  # horns sit on evenly spaced crown peaks
        self.peaks = list(np.arange(m + 1) * 0.88 * self.uend / m)
        self.pk = np.array(self.peaks)
        self.horns = []  # (u, centreline, radii), filled by spike_chains

    def base(self, u):
        st, u = self.st, np.abs(u)
        f = np.clip(u / self.ue, 0, 1)
        h = st.side_height + (st.front_height - st.side_height) * 0.5 * (1 + np.cos(np.pi * f))
        g = np.clip((u - self.ue) / (self.uend - self.ue), 0, 1)
        return h - 0.35 * st.side_height * g

    def top(self, u):
        au = np.abs(u)
        d = np.abs(au[..., None] - self.pk)
        j = d.argmin(-1)
        gaps = np.diff(np.concatenate([self.pk, [self.uend + 10]]))
        half = np.where(au >= self.pk[j], gaps[j], np.concatenate([[gaps[0]], gaps])[j]) / 2
        x = np.clip(d.min(-1) / half, 0, 1)
        return self.base(u) * (1 - 0.3 * (1 - (1 - x) ** 2))

    def bottom(self, u):
        u = np.abs(u)
        vee = -self.vdrop * np.clip(1 - u / 24, 0, 1) ** 1.4
        brow = 3 * np.exp(-((u - 40) / 14) ** 2)
        ear = 6 * np.exp(-((u - (self.ue + 28)) / 22) ** 2)
        return vee + brow + ear

    def sdf(self, u, v):
        u, v = np.asarray(u, float), np.asarray(v, float)
        au = np.abs(u)
        body = np.maximum(np.maximum(self.bottom(u) - v, v - self.top(u)), au - self.uend)
        side = poly_sdf(au, v, self.side_poly)
        ey = np.clip((v - self.ear_c[1]) / self.ear_ax[1], -1.2, 1.2)
        k = np.hypot((au - self.ear_c[0]) / (self.ear_ax[0] * (1 + 0.25 * ey)), (v - self.ear_c[1]) / self.ear_ax[1])
        side = np.maximum(side, -(k - 1) * self.ear_ax.min())
        return np.maximum(smin(body, side, self.st.joint_round), self.vbase - v)

    def frac(self, u, v):
        b, t = self.bottom(u), self.top(u)
        return np.clip((v - b) / np.maximum(t - b, 1), 0, 1)

    def cell_size(self, u, v):
        return self.st.cell * (0.72 + 0.5 * self.frac(u, v))

    def vrange(self):
        return self.vbase - 6, self.st.front_height + 6


# ----------------------------------------------------------------------------------------------
def make_sites(d: Design, rng):
    vlo, vhi = d.vrange()
    cmin = d.st.cell * 0.72
    cand = rng.uniform([0, vlo], [d.uend, vhi], (60000, 2))
    cs = d.cell_size(cand[:, 0], cand[:, 1])
    ok = (d.sdf(cand[:, 0], cand[:, 1]) < -0.25 * cs) & (cand[:, 0] > 0.42 * cs)
    cand, cs = cand[ok], cs[ok]
    grid, acc, g = {}, [], cmin * 0.6
    for p, c in zip(cand, cs):
        ps = p / [1, ELONG]
        key = (int(ps[0] // g), int(ps[1] // g))
        rr = int(math.ceil(c / g)) + 1
        good = True
        for dx in range(-rr, rr + 1):
            for dy in range(-rr, rr + 1):
                for q, cq in grid.get((key[0] + dx, key[1] + dy), ()):
                    if np.hypot(*(ps - q)) < 0.85 * max(c, cq):
                        good = False
                        break
                if not good:
                    break
            if not good:
                break
        if good:
            grid.setdefault(key, []).append((ps, c))
            acc.append(p)
    sites = np.array(acc)

    # Lloyd relaxation with density ~ 1/cell^2
    smp = rng.uniform([0, vlo], [d.uend, vhi], (250000, 2))
    smp = smp[d.sdf(smp[:, 0], smp[:, 1]) < 0]
    w = (cmin / d.cell_size(smp[:, 0], smp[:, 1])) ** 2
    smp = smp[rng.uniform(size=len(smp)) < w] / [1, ELONG]
    for _ in range(5):
        s = sites / [1, ELONG]
        idx = cKDTree(s).query(smp)[1]
        cnt = np.bincount(idx, minlength=len(s))
        new = np.stack([np.bincount(idx, smp[:, k], len(s)) for k in (0, 1)], 1)
        s = np.where(cnt[:, None] > 0, new / np.maximum(cnt, 1)[:, None], s)
        sites = s * [1, ELONG]
        sites[:, 0] = np.maximum(sites[:, 0], 0.42 * d.cell_size(sites[:, 0], sites[:, 1]))
    return sites


def runs(mask):
    out, start = [], None
    for i, m in enumerate(list(mask) + [False]):
        if m and start is None:
            start = i
        elif not m and start is not None:
            out.append((start, i))
            start = None
    return out


def warp(p, amp, lam=19.0):
    """Smooth symmetric domain warp that bends straight Voronoi edges into organic curves."""
    u, v = p[:, 0], p[:, 1]
    au, sg = np.abs(u), np.sign(u)
    fade = np.clip(au / 6, 0, 1)
    du = amp * fade * (np.sin(v / lam * 2.1 + 0.7) * np.cos(au / lam * 1.3) + 0.5 * np.sin((au + v) / lam * 3.1))
    dv = amp * (np.sin(au / lam * 1.7 + 1.9) * np.cos(v / lam * 1.1) + 0.5 * np.sin((au - v) / lam * 2.9 + 0.4))
    return np.c_[u + sg * du, v + dv]


def lattice_chains(d: Design, sites):
    """Voronoi edges clipped to the silhouette -> list of (pts2d, radius)."""
    allp = np.vstack([sites, sites * [-1, 1]]) / [1, ELONG]
    lo, hi = allp.min(0) - 60, allp.max(0) + 60
    xs, ys = np.linspace(lo[0], hi[0], 40), np.linspace(lo[1], hi[1], 20)
    ring = np.vstack([np.c_[xs, np.full_like(xs, lo[1])], np.c_[xs, np.full_like(xs, hi[1])],
                      np.c_[np.full_like(ys, lo[0]), ys], np.c_[np.full_like(ys, hi[0]), ys]])
    vor = Voronoi(np.vstack([allp, ring]))
    st, chains = d.st, []
    for i, j in vor.ridge_vertices:
        if i < 0 or j < 0:
            continue
        a, b = vor.vertices[i] * [1, ELONG], vor.vertices[j] * [1, ELONG]
        n = max(1, int(math.ceil(np.hypot(*(b - a)) / 1.2)))
        pts = warp(a + (b - a) * np.linspace(0, 1, n + 1)[:, None], 0.22 * st.cell)
        mid = (pts[:-1] + pts[1:]) / 2
        ins = d.sdf(mid[:, 0], mid[:, 1]) < -0.4
        for s0, s1 in runs(ins):
            p = pts[s0:s1 + 1]
            if np.hypot(*(p[-1] - p[0])) >= 1.5:
                r = st.strut * (1 + 0.25 * (1 - d.frac(p[:, 0], p[:, 1])))
                chains.append((p, r, False))
    return chains


def rim_chains(d: Design):
    from skimage.measure import find_contours
    vlo, vhi = d.vrange()
    step = 0.4
    us = np.arange(-d.uend - 15, d.uend + 15, step)
    vs = np.arange(vlo - 10, vhi + 10, step)
    G = d.sdf(us[None, :], vs[:, None])
    out = []
    for c in find_contours(G, 0.0):
        p = np.c_[us[0] + c[:, 1] * step, vs[0] + c[:, 0] * step]
        seg = np.hypot(*np.diff(p, axis=0).T)
        L = seg.sum()
        if L < 50:
            continue
        closed = np.hypot(*(p[0] - p[-1])) < 1.0
        s = np.concatenate([[0], np.cumsum(seg)])
        n = int(L / 1.5)
        si = np.linspace(0, L, n + 1)[:-1] if closed else np.linspace(0, L, n + 1)
        q = np.c_[np.interp(si, s, p[:, 0]), np.interp(si, s, p[:, 1])]
        st = d.st
        r = st.band + (st.rim - st.band) * smoothstep(0.2, 0.5, d.frac(q[:, 0], q[:, 1]))
        r = np.where(q[:, 1] < d.vbase + 1.5, np.maximum(r, st.base_width / 2 + 1.0), r)
        out.append((q, r, closed))
    return out


def chain_to_3d(head: Head, st: Style, pts2d, r, zbase=None):
    P = head.map(pts2d[:, 0], pts2d[:, 1], offset(st, r))
    if zbase is not None:  # base strut centred on the cut plane -> full-width flat foot
        P[pts2d[:, 1] < zbase + 0.5, 2] = zbase
    return P, r


def horn(head: Head, d: Design, u0, al, L, r0, step=1.2):
    """Steered toward a shared end direction; slides along the head while that would cut into it."""
    st = d.st
    v0 = float(d.top(np.array([u0]))[0]) - 4
    tu, tv, _ = (x[0] for x in head.frame(np.array([u0]), np.array([v0])))
    p = head.map(np.array([u0]), np.array([v0]), [offset(st, r0)])[0]
    ax = np.array([head.a, head.b, head.H])
    rho = np.linalg.norm(p / ax)
    e = math.radians(st.horn_angle)
    D = np.array([-math.cos(e), st.horn_spread * p[1] / head.b, math.sin(e)])
    D /= np.linalg.norm(D)
    dirv = math.cos(al) * tv + math.sin(al) * np.sign(u0) * tu
    n = max(4, int(L / step))
    P = [p]
    for i in range(1, n):
        w = smoothstep(0.0, 0.35, i / n)
        dirv = dirv + 0.12 * w * (D - dirv)
        dirv /= np.linalg.norm(dirv)
        p = p + dirv * (L / n)
        q = np.linalg.norm(p / ax)
        if q < rho:  # would enter the head: stay on it and slide
            p = p * rho / q
            nrm = p / ax ** 2
            nrm /= np.linalg.norm(nrm)
            dirv = dirv - min(dirv @ nrm, 0) * nrm
            dirv /= np.linalg.norm(dirv)
        P.append(p)
    f = np.linspace(0, 1, n)
    rt = min(st.horn_tip_diameter / 2 + 0.1, r0)  # blunt ball end; +0.1 offsets mesh smoothing shrink
    return np.array(P), rt + (r0 - rt) * (1 - f) ** 0.8, False


def quarter_ellipse(P, dP, M, tM, n):
    """Quarter ellipse from P (leaving along dP) to M (arriving along tM), tangent at both ends."""
    A = np.stack([tM, dP], 1)
    al, be = np.maximum(np.linalg.lstsq(A, M - P, rcond=None)[0], 3.0)
    e1, e2 = -al * tM, be * dP
    C = M - e2
    th = np.linspace(0, np.pi / 2, n)[:, None]
    X = C + e1 * np.cos(th) + e2 * np.sin(th)
    return X + (P - X[0]) * np.cos(th) ** 2  # absorb the residual of a non-planar fit at P


def point_along(P, s):
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    s = min(s, 0.8 * L[-1])
    i = int(np.clip(np.searchsorted(L, s), 1, len(P) - 1))
    tan = P[i] - P[i - 1]
    return P[i - 1] + tan * (s - L[i - 1]) / max(L[i] - L[i - 1], 1e-9), tan / np.linalg.norm(tan), i


def arch_chains(head: Head, d: Design):
    """Post-process: an elliptic arch between neighbouring horns, tangent to both and to the panel top."""
    st = d.st
    if st.horn_root <= 0 or len(d.horns) < 2:
        return []
    ax = np.array([head.a, head.b, head.H])
    hs = sorted(d.horns, key=lambda h: h[0])
    out = []
    for (ua, Pa, Ra), (ub, Pb, Rb) in zip(hs[:-1], hs[1:]):
        um = (ua + ub) / 2
        vm = float(d.top(np.array([um]))[0])
        M = head.map(np.array([um]), np.array([vm]), [offset(st, st.rim)])[0]
        tM = head.frame(np.array([um]), np.array([vm]))[0][0]
        tM = tM * np.sign(ub - ua)
        halves = []
        for P, Rr, sgn in ((Pa, Ra, 1), (Pb, Rb, -1)):
            p, tan, i = point_along(P, st.horn_root)
            n = max(8, int(np.linalg.norm(p - M) * 1.6 / 1.2))
            X = quarter_ellipse(p, -tan, M, sgn * tM, n)
            r = 0.5 + (st.rim - 0.5) * smoothstep(0, 0.45, np.linspace(0, 1, n))  # emerges from inside the horn
            halves.append((X, r))
        X = np.vstack([halves[0][0], halves[1][0][::-1][1:]])
        r = np.concatenate([halves[0][1], halves[1][1][::-1][1:]])
        q = np.linalg.norm(X / ax, axis=1)
        rho = np.linalg.norm(M / ax)
        X = np.where((q < rho)[:, None], X * (rho / q)[:, None], X)  # never dip into the head
        out.append((X, r, False))
    return out


def spike_chains(head: Head, d: Design):
    """Horns from the crown peaks and band ends, plus small points at the forehead and cheeks."""
    st = d.st
    out = []
    if st.spike_scale > 0:
        for pk in d.peaks:
            f = pk / d.uend
            L = st.horn_length * (1 - st.horn_taper * f) * st.spike_scale
            al = math.radians(60 * f ** 0.8)  # sweep from up (front) toward the back (sides)
            r0 = st.rim * min(1.1 + L / 200, 1.8)
            for sg in ((1,) if pk == 0 else (1, -1)):
                out.append(horn(head, d, sg * pk, al, L, r0))
                d.horns.append((sg * pk, out[-1][0], out[-1][1]))

    # small point under the forehead V
    specs = [(0.0, -d.vdrop + 2, 180, 6)]
    r0 = st.rim * 1.2
    for u0, v0, alpha, length in specs:
        tu, tv, nn = (x[0] for x in head.frame(np.array([u0]), np.array([v0])))
        p = head.map(np.array([u0]), np.array([v0]), [offset(st, r0)])[0]
        sg = np.sign(u0)
        a = math.radians(alpha)
        dvec = math.cos(a) * tv + math.sin(a) * sg * tu
        dvec /= np.linalg.norm(dvec)
        s = np.linspace(0, 1, max(3, int(length / 1.2)))[:, None]
        out.append((p + dvec * length * s, 0.6 + (r0 - 0.6) * (1 - s[:, 0]) ** 0.9, False))
    return out


def loop_chains(head: Head, d: Design):
    st = d.st
    if not st.elastic_loops:
        return []
    out = []
    vb = float(d.bottom(np.array([d.uend]))[0]) + st.band + 3.5
    R, rr = 4.0, 1.4  # ring radius, strut radius -> ~5 mm hole
    uc = d.uend + R + 2.4  # ring fuses with the end rim but its hole stays clear of it
    th = np.linspace(0, 2 * np.pi, 41)[:-1]
    for sg in (1, -1):
        p2 = np.c_[sg * (uc + R * np.cos(th)), vb + R * np.sin(th)]
        r = np.full(len(p2), rr)
        out.append((head.map(p2[:, 0], p2[:, 1], offset(st, r)), r, True))
    return out


# ----------------------------------------------------------------------------------------------
def build_field(chains, vox, k, chunk=6):
    """Exp smooth-union of tapered capsules on a voxel grid; one term per chain per voxel."""
    margin = 5.0
    allp = np.vstack([c[0] for c in chains])
    rmax = max(c[1].max() for c in chains)
    lo = allp.min(0) - rmax - margin - 2 * vox
    hi = allp.max(0) + rmax + margin + 2 * vox
    dims = np.ceil((hi - lo) / vox).astype(int) + 1
    S = np.zeros(dims, np.float32)
    for P, R, closed in chains:
        P, R = P.astype(np.float32), R.astype(np.float32)
        if closed:
            P, R = np.vstack([P, P[:1]]), np.concatenate([R, R[:1]])
        nseg = len(P) - 1
        A, B, rA, rB = P[:-1], P[1:], R[:-1], R[1:]
        for c0 in range(0, nseg, chunk):
            c1 = min(c0 + chunk, nseg)
            own = np.arange(c0, c1)
            nb = np.arange(c0 - chunk, c1 + chunk)
            nb = nb % nseg if closed else nb[(nb >= 0) & (nb < nseg)]
            nb = np.unique(nb)
            pts = np.vstack([A[own], B[own]])
            i0 = np.maximum(np.floor((pts.min(0) - rmax - margin - lo) / vox).astype(int), 0)
            i1 = np.minimum(np.ceil((pts.max(0) + rmax + margin - lo) / vox).astype(int) + 1, dims)
            X = (lo[0] + vox * np.arange(i0[0], i1[0], dtype=np.float32))[:, None, None]
            Y = (lo[1] + vox * np.arange(i0[1], i1[1], dtype=np.float32))[None, :, None]
            Z = (lo[2] + vox * np.arange(i0[2], i1[2], dtype=np.float32))[None, None, :]
            best = np.full((len(X), Y.shape[1], Z.shape[2]), np.inf, np.float32)
            mine = np.zeros(best.shape, bool)
            ownset = set(own.tolist())
            for j in nb:
                ab = B[j] - A[j]
                L2 = max(float(ab @ ab), 1e-9)
                dx, dy, dz = X - A[j][0], Y - A[j][1], Z - A[j][2]
                t = np.clip((dx * ab[0] + dy * ab[1] + dz * ab[2]) / L2, 0, 1)
                dd = np.sqrt((dx - t * ab[0]) ** 2 + (dy - t * ab[1]) ** 2 + (dz - t * ab[2]) ** 2) - (rA[j] + t * (rB[j] - rA[j]))
                m = dd < best
                best = np.where(m, dd, best)
                mine = np.where(m, j in ownset, mine)
            contrib = np.where(mine & (best < margin), np.exp(-k * best), 0).astype(np.float32)
            S[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]] += contrib
    floor = math.exp(-k * margin)
    F = np.where(S > floor, -np.log(np.maximum(S, 1e-30)) / k, margin).astype(np.float32)
    return F, lo


def mesh_from_field(F, lo, vox, smooth_iters, target_faces, z_cut):
    import trimesh
    from skimage.measure import marching_cubes
    z = lo[2] + vox * np.arange(F.shape[2], dtype=np.float32)
    F = np.maximum(F, (z_cut - z)[None, None, :])
    v, f, _, _ = marching_cubes(F, 0.0, spacing=(vox, vox, vox))
    m = trimesh.Trimesh(v + lo, f, process=True)
    parts = m.split(only_watertight=False)
    if len(parts) > 1:
        big = max(len(p.faces) for p in parts)
        m = trimesh.util.concatenate([p for p in parts if len(p.faces) > 0.01 * big])
    if m.volume < 0:
        m.invert()
    flat = m.vertices[:, 2] < z_cut + 1e-3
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


def generate(s: Sizes, st: Style, verbose=True):
    t0 = time.time()
    log = print if verbose else (lambda *a: None)
    head, d = Head(s), Design(s, st)
    rng = np.random.default_rng(st.seed)
    sites = make_sites(d, rng)
    chains2d = lattice_chains(d, sites) + rim_chains(d)
    chains = [(*chain_to_3d(head, st, p, r, d.vbase), c) for p, r, c in chains2d]
    chains += spike_chains(head, d) + loop_chains(head, d)
    chains += arch_chains(head, d)
    log(f"  {len(sites) * 2} cells, {len(chains)} struts ({time.time() - t0:.1f}s)")
    F, lo = build_field(chains, st.voxel, st.blend)
    log(f"  field {F.shape} ({time.time() - t0:.1f}s)")
    m = mesh_from_field(F, lo, st.voxel, st.smooth, st.target_faces, d.vbase)
    log(f"  mesh {len(m.faces)} tris, watertight={m.is_watertight} ({time.time() - t0:.1f}s)")
    return m, head, d, chains


# ----------------------------------------------------------------------------------------------
def head_mesh(head: Head, s: Sizes, nu=90, nv=40):
    """Mannequin-egg head for previews: dome above the band, tapering to the chin below."""
    th = np.linspace(0, 2 * np.pi, nu)
    chin = head.chin
    z = np.concatenate([np.linspace(-chin, 0, nv)[:-1], head.H * np.sin(np.linspace(0, np.pi / 2, nv))])
    sc = np.where(z >= 0, np.sqrt(np.clip(1 - (z / head.H) ** 2, 0, 1)), head.below(z))
    X = (head.a - 2) * np.cos(th)[None] * sc[:, None]
    Y = (head.b - 2) * np.sin(th)[None] * sc[:, None]
    Z = np.repeat(z[:, None], nu, 1)
    V = np.stack([X, Y, Z], -1).reshape(-1, 3)
    faces = []
    for i in range(len(z) - 1):
        for j in range(nu - 1):
            a, b, c, e = i * nu + j, i * nu + j + 1, (i + 1) * nu + j + 1, (i + 1) * nu + j
            faces += [(a, b, c), (a, c, e)]
    return V, np.array(faces)


def render_preview(mesh, head, s, path, faces_max=90000):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    import fast_simplification
    v, f = mesh.vertices, mesh.faces
    if len(f) > faces_max:
        v, f = fast_simplification.simplify(v, f, 1 - faces_max / len(f))
    hv, hf = head_mesh(head, s)
    views = [("front", 0, 5), ("three-quarter", 40, 15), ("side", 90, 5), ("back", 160, 25)]
    fig = plt.figure(figsize=(20, 5.5), facecolor="#2b2b2e")
    light = np.array([0.4, 0.3, 0.85])
    light /= np.linalg.norm(light)
    for k, (name, az, el) in enumerate(views):
        ax = fig.add_subplot(1, 4, k + 1, projection="3d", computed_zorder=False)
        ax.set_facecolor("#2b2b2e")
        tris = np.concatenate([v[f], hv[hf]])
        nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
        azr, elr = math.radians(az), math.radians(el)
        cam = np.array([math.cos(elr) * math.cos(azr), math.cos(elr) * math.sin(azr), math.sin(elr)])
        lam = np.abs(nrm @ light) * 0.65 + 0.35 * np.abs(nrm @ cam)
        base = np.concatenate([np.tile([0.86, 0.84, 0.80], (len(f), 1)), np.tile([0.55, 0.42, 0.36], (len(hf), 1))])
        spec = np.concatenate([np.abs(nrm[:len(f)] @ ((light + cam) / np.linalg.norm(light + cam))) ** 25, np.zeros(len(hf))])
        col = np.clip(base * lam[:, None] + 0.5 * spec[:, None], 0, 1)
        pc = Poly3DCollection(tris, facecolors=col, edgecolors="none", linewidths=0)
        ax.add_collection3d(pc)
        c = (v.max(0) + v.min(0)) / 2
        R = (v.max(0) - v.min(0)).max() / 2 * 0.8
        ax.set_xlim(c[0] - R, c[0] + R)
        ax.set_ylim(c[1] - R, c[1] + R)
        ax.set_zlim(c[2] - R, c[2] + R)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(el, az)
        ax.set_axis_off()
        ax.set_title(name, color="w")
    fig.subplots_adjust(0, 0, 1, 0.95, 0, 0)
    fig.savefig(path, dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)


def render_diagram(s: Sizes, st: Style, path, chains=None):
    """Measurement guide: front, side and top views of a head with numbered dimensions."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse, FancyArrowPatch
    head = Head(s)
    a, b, H = head.a, head.b, head.H
    bb, bt = s.brow_to_band, s.band_to_tragus
    chin = bb + 125
    skin, line, band_c, dim = "#f3dcc8", "#5a4636", "#c08a2e", "#1f5fbf"

    fig = plt.figure(figsize=(18, 11.5), facecolor="w")
    axF = fig.add_axes([0.01, 0.30, 0.30, 0.66])
    axS = fig.add_axes([0.31, 0.30, 0.34, 0.66])
    axT = fig.add_axes([0.66, 0.42, 0.33, 0.54])
    axL = fig.add_axes([0.02, 0.0, 0.96, 0.29])
    for ax in (axF, axS, axT, axL):
        ax.set_aspect("equal")
        ax.axis("off")

    def arrow(ax, p, q, label, off=(0, 0), both=True, color=dim):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="<|-|>" if both else "-|>", mutation_scale=14, color=color, lw=1.8))
        m = ((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1])
        ax.text(*m, label, color="w", fontsize=13, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="circle,pad=0.25", fc=color, ec="none"))

    def badge(ax, x, y, label):
        ax.text(x, y, label, color="w", fontsize=13, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="circle,pad=0.25", fc=dim, ec="none"), zorder=6)

    def arc_tape(ax, rx, ry, label):
        # tape over the top of the head, band line to band line
        tt = np.linspace(0, np.pi, 120)
        x, y = rx * np.cos(tt), ry * np.sin(tt)
        ax.plot(x, y, color=dim, lw=1.8, zorder=5)
        for i, j in ((3, 0), (-4, -1)):
            ax.annotate("", (x[j], y[j]), (x[i], y[i]), arrowprops=dict(arrowstyle="-|>", color=dim, lw=1.8), zorder=5)
        badge(ax, x[38], y[38] + 9, label)

    def crown_proj(ax, sel, ij):
        if not chains:
            return
        for P, R, closed in chains:
            P = P.astype(float).copy()
            P[~sel(P)] = np.nan
            ax.plot(P[:, ij[0]], P[:, ij[1]], color=band_c, lw=1.1, alpha=0.9, solid_capstyle="round", zorder=3)

    # ---- front view
    t = np.linspace(0, np.pi, 100)
    top = np.c_[b * np.cos(t), H * np.sin(t)]
    zz = np.linspace(0, -chin, 60)
    w = b * (0.97 - 0.25 * smoothstep(-(bb + 60), -chin, zz)) * np.clip(1 - (zz / chin) ** 6, 0, 1) ** 0.5
    outline = np.vstack([top, np.c_[-w, zz], np.c_[w, zz][::-1]])
    axF.fill(outline[:, 0], outline[:, 1], fc=skin, ec=line, lw=1.5)
    ez = -bb - 13
    for sg in (1, -1):
        axF.add_patch(Ellipse((sg * (b * 0.97 + 6), -bt + 2), 16, 58, fc=skin, ec=line, lw=1.3))
        axF.add_patch(Ellipse((sg * 0.3 * b, ez), 24, 10, fc="w", ec=line, lw=1.2))
        axF.add_patch(Ellipse((sg * 0.3 * b, ez), 9, 9, fc="#6b8fb3", ec="none"))
        axF.plot(sg * (0.3 * b + np.linspace(-15, 15, 20)), -bb + 2 * np.sin(np.linspace(0, np.pi, 20)), color=line, lw=3)
    axF.plot([0, -5, 0, 5], [ez - 8, ez - 38, ez - 42, ez - 38], color=line, lw=1.2)
    axF.plot(np.linspace(-14, 14, 20), ez - 62 + 3 * np.sin(np.linspace(0, np.pi, 20)), color="#b05050", lw=2.5)
    crown_proj(axF, lambda P: P[:, 0] > 0, (1, 2))
    axF.plot([-b - 2, b + 2], [0, 0], "--", color=band_c, lw=2)
    axF.text(b + 20, 2, "band line", color=band_c, fontsize=11, va="bottom")
    arrow(axF, (-0.62 * b, -bb), (-0.62 * b, 0), "4", off=(-10, 0))
    arrow(axF, (b + 30, 0), (b + 30, -bt), "6", off=(11, 0))
    arc_tape(axF, b + 8, H + 8, "3")
    axF.plot([b * 0.97 + 2, b + 36], [-bt, -bt], ":", color=dim, lw=1)
    axF.annotate("tragus", (b * 0.97 + 1, -bt), (b + 36, -bt - 18), fontsize=9, color=dim, arrowprops=dict(arrowstyle="-", color=dim, lw=0.8))
    axF.plot([-b - 35, -0.62 * b], [-bb, -bb], ":", color=dim, lw=1)
    axF.text(-b - 36, -bb - 3, "eyebrows", fontsize=9, color=dim, va="top")
    axF.set_xlim(-b - 50, b + 60)
    axF.set_ylim(-bb - 187, H + st.front_height * 0.9)
    axF.set_title("FRONT", fontsize=14, fontweight="bold")

    # ---- side view (face to the right)
    e_th = np.interp(s.front_to_ear, head.arc, head.th)
    xe = a * np.cos(e_th)
    dome = np.c_[-a * np.cos(t), H * np.sin(t)]
    face = np.array([[1, -bb + 8], [4, -bb], [0, -bb - 10], [3, -bb - 16], [22, -bb - 48], [20, -bb - 54],
                     [8, -bb - 57], [9, -bb - 66], [5, -bb - 71], [8, -bb - 76], [3, -bb - 86], [7, -bb - 100],
                     [2, -bb - 112], [-25, -bb - 117], [-55, -bb - 108], [-60, -bb - 150]]) + [a, 0]
    nape = np.array([[-a * 0.55, -bb - 150], [-a * 0.6, -bb - 95], [-a * 0.88, -bb - 55], [-a, -12]])
    sil = np.vstack([dome, face, nape])
    axS.fill(sil[:, 0], sil[:, 1], fc=skin, ec=line, lw=1.5)
    axS.plot([xe - 8, a - 22], [-bt - 30, -bb - 113], color=line, lw=0.8, alpha=0.5)
    axS.add_patch(Ellipse((a - 9, -bb - 13), 8, 7, fc="w", ec=line, lw=1))
    axS.plot(a - 9 + np.linspace(-9, 9, 10), -bb + 1.5 * np.sin(np.linspace(0, np.pi, 10)), color=line, lw=3)
    axS.add_patch(Ellipse((xe - 14, -bt + 3), 28, 58, fc=skin, ec=line, lw=1.3))
    axS.add_patch(Ellipse((xe - 15, -bt + 3), 13, 30, fc="none", ec=line, lw=0.9))
    crown_proj(axS, lambda P: P[:, 1] > 0, (0, 2))
    axS.plot([-a - 3, a + 3], [0, 0], "--", color=band_c, lw=2, zorder=4)
    yb = -bb - 162
    arc_tape(axS, a + 8, H + 8, "2")
    axS.plot([xe, xe], [0, -bt + 22], ":", color=dim, lw=1)
    axS.plot([xe], [-bt + 22], "o", color=dim, ms=5)
    axS.annotate("front of ear", (xe, -bt + 22), (xe + 18, -bt - 45), fontsize=9, color=dim,
                 arrowprops=dict(arrowstyle="-", color=dim, lw=0.8))
    axS.set_xlim(-a - 25, a + 40)
    axS.set_ylim(yb - 25, H + st.front_height * 0.9)
    axS.set_title("SIDE", fontsize=14, fontweight="bold")

    # ---- top view (x up = face, y horizontal)
    th = np.linspace(0, 2 * np.pi, 200)
    axT.fill(b * np.sin(th), a * np.cos(th), fc=skin, ec=line, lw=1.5)
    axT.plot((b + 2) * np.sin(th), (a + 2) * np.cos(th), "--", color=band_c, lw=2)
    axT.text(-b - 6, -a * 0.55, "1", color="w", fontsize=13, fontweight="bold", ha="center", va="center",
             bbox=dict(boxstyle="circle,pad=0.25", fc=dim, ec="none"))
    axT.text(-b - 14, -a * 0.75, "tape all\naround", color=dim, fontsize=9, ha="right")
    axT.plot([0, -4, 4, 0], [a, a + 8, a + 8, a], color=line, lw=1.2)
    axT.text(0, a + 14, "nose", ha="center", fontsize=9, color=line)
    for sg in (1, -1):
        e_th = np.interp(s.front_to_ear, head.arc, head.th)
        ey, ex_ = b * np.sin(e_th) * sg, a * np.cos(e_th)
        axT.add_patch(Ellipse((ey + sg * 4, ex_ - 14), 8, 30, fc=skin, ec=line, lw=1.2))
    e_th = np.interp(s.front_to_ear, head.arc, head.th)
    tt = np.linspace(0, e_th, 50)
    axT.plot((b + 9) * np.sin(tt), (a + 9) * np.cos(tt), color=dim, lw=1.8)
    axT.annotate("", ((b + 9) * np.sin(e_th), (a + 9) * np.cos(e_th)), ((b + 9) * np.sin(tt[-3]), (a + 9) * np.cos(tt[-3])),
                 arrowprops=dict(arrowstyle="-|>", color=dim, lw=1.8))
    mid = tt[25]
    badge(axT, (b + 20) * np.sin(mid), (a + 20) * np.cos(mid), "5")
    axT.plot([0, 0], [-a, a], ":", color=dim, lw=1.8)
    axT.plot([-b, b], [0, 0], ":", color=dim, lw=1.8)
    badge(axT, 9, -a * 0.45, "2")
    badge(axT, b * 0.5, 9, "3")
    axT.text(-b * 0.5, -9, "2, 3: over the top", color=dim, fontsize=9, ha="center", va="top")
    axT.set_xlim(-b - 60, b + 50)
    axT.set_ylim(-a - 15, a + 25)
    axT.set_title("TOP", fontsize=14, fontweight="bold")

    # ---- legend
    axL.set_xlim(0, 100)
    axL.set_ylim(0, 30)
    rows = [("1", "circumference", "Around the head along the band line: mid-forehead, just above the ears, widest point at the back."),
            ("2", "front-to-back", "Over the top of the head: band line at mid-forehead to band line at the back."),
            ("3", "ear-to-ear", "Over the top of the head: band line above one ear to band line above the other."),
            ("4", "brow-to-band", "Top of the eyebrows up to where the band should sit on the forehead."),
            ("5", "front-to-ear", "Along the band line: forehead centre to where the ear meets the head."),
            ("6", "band-to-tragus", "Band line straight down to the tragus, the nub in front of the ear canal.")]
    defaults = {f.name: getattr(s, f.name) for f in fields(s)}
    axL.text(0.5, 28.5, "Soft tape only, in millimetres; pass each as  --<name> <mm>  (defaults = average adult)",
             fontsize=12, fontweight="bold", va="top")
    for i, (n, name, desc) in enumerate(rows):
        y = 24 - i * 3.4
        axL.text(1.2, y, n, color="w", fontsize=12, fontweight="bold", ha="center", va="center",
                 bbox=dict(boxstyle="circle,pad=0.25", fc=dim, ec="none"))
        axL.text(3, y, f"--{name}", fontsize=12, family="monospace", va="center")
        axL.text(21, y, f"{defaults[name.replace('-', '_')]:.0f} mm", fontsize=12, va="center", color="#555")
        axL.text(29, y, desc, fontsize=12, va="center")
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for dc, title in ((Sizes, "head measurements (mm, see --diagram)"), (Style, "style")):
        g = ap.add_argument_group(title)
        for f in fields(dc):
            name = "--" + f.name.replace("_", "-")
            if f.type in (bool, "bool"):
                g.add_argument(name, type=lambda x: x.lower() in ("1", "true", "yes", "on"), default=f.default,
                               help=f.metadata["help"] + f" (default {f.default})")
            else:
                g.add_argument(name, type=type(f.default), default=f.default, help=f.metadata["help"] + f" (default {f.default})")
    ap.add_argument("--out", default="crown.stl", help="output STL")
    ap.add_argument("--preview", help="also render a PNG preview on a head")
    ap.add_argument("--diagram", help="also render the measurement guide PNG")
    ap.add_argument("--no-stl", action="store_true", help="skip mesh generation")
    args = ap.parse_args()
    s = Sizes(**{f.name: getattr(args, f.name) for f in fields(Sizes)})
    st = Style(**{f.name: getattr(args, f.name) for f in fields(Style)})

    chains = None
    if not args.no_stl:
        print("generating crown")
        m, head, d, chains = generate(s, st)
        out = m.copy()
        out.apply_translation([0, 0, -d.vbase])  # print base on z = 0
        out.export(args.out)
        on = np.all(np.abs(out.vertices[out.faces][:, :, 2]) < 1e-4, axis=1)
        print(f"  flat print base: {out.area_faces[on].sum():.0f} mm2 at z=0")
        ext = m.extents
        print(f"wrote {args.out}: {ext[0]:.0f} x {ext[1]:.0f} x {ext[2]:.0f} mm, volume {m.volume / 1000:.1f} cm3 "
              f"(~{m.volume / 1000 * 1.24:.0f} g PLA), watertight={m.is_watertight}")
        if args.preview:
            render_preview(m, head, s, args.preview)
            print(f"wrote {args.preview}")
    if args.diagram:
        if chains is None:
            d, head = Design(s, st), Head(s)
            c2 = lattice_chains(d, make_sites(d, np.random.default_rng(st.seed))) + rim_chains(d)
            chains = [(*chain_to_3d(head, st, p, r), c) for p, r, c in c2] + spike_chains(head, d)
            chains += arch_chains(head, d)
        render_diagram(s, st, args.diagram, chains)
        print(f"wrote {args.diagram}")


if __name__ == "__main__":
    main()
