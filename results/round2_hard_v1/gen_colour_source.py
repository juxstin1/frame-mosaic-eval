"""Colour maths for the colour probes: sRGB <-> CIELAB (D65) and CIEDE2000.

CIEDE2000 follows Sharma, Wu and Dalal (2005), "The CIEDE2000 colour-difference formula:
implementation notes, supplementary test data, and mathematical observations"; the tests check
it against pairs from that paper's table. kL = kC = kH = 1.
"""
import math

import numpy as np

WHITE_D65 = np.array([0.95047, 1.0, 1.08883])
_M = np.array([[0.4124564, 0.3575761, 0.1804375],
               [0.2126729, 0.7151522, 0.0721750],
               [0.0193339, 0.1191920, 0.9503041]])
_M_INV = np.linalg.inv(_M)


def _to_linear(c):
    c = np.asarray(c, dtype=float) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _to_gamma(c):
    c = np.asarray(c, dtype=float)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.abs(c) ** (1 / 2.4) - 0.055) * 255.0


def srgb_to_lab(rgb):
    """8-bit sRGB (r, g, b) -> (L, a, b)."""
    xyz = _M @ _to_linear(rgb) / WHITE_D65
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def lab_to_srgb(lab):
    """(L, a, b) -> unrounded sRGB in 0-255, and whether it lies inside the sRGB gamut."""
    L, a, b = lab
    fy = (L + 16) / 116
    f = np.array([fy + a / 500, fy, fy - b / 200])
    xyz = np.where(f > 6 / 29, f ** 3, 3 * (6 / 29) ** 2 * (f - 4 / 29)) * WHITE_D65
    lin = _M_INV @ xyz
    return _to_gamma(lin), bool(np.all(lin >= -1e-9) and np.all(lin <= 1 + 1e-9))


def ciede2000(lab1, lab2):
    L1, a1, b1 = (float(v) for v in lab1)
    L2, a2, b2 = (float(v) for v in lab2)
    c_bar = (math.hypot(a1, b1) + math.hypot(a2, b2)) / 2
    g = 0.5 * (1 - math.sqrt(c_bar ** 7 / (c_bar ** 7 + 25 ** 7)))
    a1p, a2p = (1 + g) * a1, (1 + g) * a2
    c1p, c2p = math.hypot(a1p, b1), math.hypot(a2p, b2)
    h1p = math.degrees(math.atan2(b1, a1p)) % 360 if c1p else 0.0
    h2p = math.degrees(math.atan2(b2, a2p)) % 360 if c2p else 0.0
    dLp, dCp = L2 - L1, c2p - c1p
    if c1p * c2p == 0:
        dhp = 0.0
    elif abs(h2p - h1p) <= 180:
        dhp = h2p - h1p
    elif h2p - h1p > 180:
        dhp = h2p - h1p - 360
    else:
        dhp = h2p - h1p + 360
    dHp = 2 * math.sqrt(c1p * c2p) * math.sin(math.radians(dhp) / 2)
    Lp_bar, Cp_bar = (L1 + L2) / 2, (c1p + c2p) / 2
    if c1p * c2p == 0:
        hp_bar = h1p + h2p
    elif abs(h1p - h2p) <= 180:
        hp_bar = (h1p + h2p) / 2
    elif h1p + h2p < 360:
        hp_bar = (h1p + h2p + 360) / 2
    else:
        hp_bar = (h1p + h2p - 360) / 2
    t = (1 - 0.17 * math.cos(math.radians(hp_bar - 30)) + 0.24 * math.cos(math.radians(2 * hp_bar))
         + 0.32 * math.cos(math.radians(3 * hp_bar + 6)) - 0.20 * math.cos(math.radians(4 * hp_bar - 63)))
    d_theta = 30 * math.exp(-(((hp_bar - 275) / 25) ** 2))
    rc = 2 * math.sqrt(Cp_bar ** 7 / (Cp_bar ** 7 + 25 ** 7))
    sl = 1 + 0.015 * (Lp_bar - 50) ** 2 / math.sqrt(20 + (Lp_bar - 50) ** 2)
    sc = 1 + 0.045 * Cp_bar
    sh = 1 + 0.015 * Cp_bar * t
    rt = -math.sin(math.radians(2 * d_theta)) * rc
    return math.sqrt((dLp / sl) ** 2 + (dCp / sc) ** 2 + (dHp / sh) ** 2 + rt * (dCp / sc) * (dHp / sh))


def delta_e(rgb1, rgb2):
    """CIEDE2000 between two 8-bit sRGB colours."""
    return ciede2000(srgb_to_lab(rgb1), srgb_to_lab(rgb2))


def colour_at(ref, target, direction, tol):
    """An 8-bit colour that is `target` CIEDE2000 from `ref`, reached along `direction` in Lab.

    Walks out from ref along the (normalised) Lab direction while the colour stays in gamut,
    bisects to the continuous point at the target distance, then picks the 8-bit colour within
    +-2 per channel whose measured CIEDE2000 is closest to the target. None when the target is
    out of gamut along that direction or no 8-bit colour lands within tol."""
    ref = tuple(int(v) for v in ref)
    ref_lab = srgb_to_lab(ref)
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    dist = lambda t: ciede2000(ref_lab, ref_lab + t * d)
    t_hi, step = 0.0, 0.5
    while True:
        nxt = t_hi + step
        if nxt > 150 or not lab_to_srgb(ref_lab + nxt * d)[1]:
            break
        t_hi = nxt
        if dist(t_hi) >= target:
            break
    if dist(t_hi) < target:
        return None
    lo, hi = 0.0, t_hi
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if dist(mid) < target else (lo, mid)
    centre = np.rint(lab_to_srgb(ref_lab + hi * d)[0]).astype(int)
    best = None
    for dr in range(-2, 3):
        for dg in range(-2, 3):
            for db in range(-2, 3):
                cand = tuple(int(np.clip(v, 0, 255)) for v in centre + (dr, dg, db))
                if cand == ref:
                    continue
                err = abs(delta_e(ref, cand) - target)
                if best is None or err < best[0]:
                    best = (err, cand)
    return best[1] if best and best[0] <= tol else None


def hex_code(rgb):
    return "#" + "".join(f"{int(v):02X}" for v in rgb)


def parse_hex(code):
    code = code.lstrip("#")
    return tuple(int(code[i:i + 2], 16) for i in (0, 2, 4))


def ciede2000_many(lab, labs):
    """CIEDE2000 from one Lab colour to each row of an (n, 3) array; same formula as ciede2000."""
    labs = np.atleast_2d(np.asarray(labs, dtype=float))
    L1, a1, b1 = (float(v) for v in lab)
    L2, a2, b2 = labs[:, 0], labs[:, 1], labs[:, 2]
    c_bar = (math.hypot(a1, b1) + np.hypot(a2, b2)) / 2
    g = 0.5 * (1 - np.sqrt(c_bar ** 7 / (c_bar ** 7 + 25 ** 7)))
    a1p, a2p = (1 + g) * a1, (1 + g) * a2
    c1p, c2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.where(c1p == 0, 0.0, np.degrees(np.arctan2(b1, a1p)) % 360)
    h2p = np.where(c2p == 0, 0.0, np.degrees(np.arctan2(b2, a2p)) % 360)
    dLp, dCp = L2 - L1, c2p - c1p
    diff = h2p - h1p
    dhp = np.where(c1p * c2p == 0, 0.0,
                   np.where(np.abs(diff) <= 180, diff, np.where(diff > 180, diff - 360, diff + 360)))
    dHp = 2 * np.sqrt(c1p * c2p) * np.sin(np.radians(dhp) / 2)
    Lp_bar, Cp_bar = (L1 + L2) / 2, (c1p + c2p) / 2
    hsum = h1p + h2p
    hp_bar = np.where(c1p * c2p == 0, hsum,
                      np.where(np.abs(h1p - h2p) <= 180, hsum / 2,
                               np.where(hsum < 360, (hsum + 360) / 2, (hsum - 360) / 2)))
    t = (1 - 0.17 * np.cos(np.radians(hp_bar - 30)) + 0.24 * np.cos(np.radians(2 * hp_bar))
         + 0.32 * np.cos(np.radians(3 * hp_bar + 6)) - 0.20 * np.cos(np.radians(4 * hp_bar - 63)))
    d_theta = 30 * np.exp(-(((hp_bar - 275) / 25) ** 2))
    rc = 2 * np.sqrt(Cp_bar ** 7 / (Cp_bar ** 7 + 25 ** 7))
    sl = 1 + 0.015 * (Lp_bar - 50) ** 2 / np.sqrt(20 + (Lp_bar - 50) ** 2)
    sc = 1 + 0.045 * Cp_bar
    sh = 1 + 0.015 * Cp_bar * t
    rt = -np.sin(np.radians(2 * d_theta)) * rc
    return np.sqrt((dLp / sl) ** 2 + (dCp / sc) ** 2 + (dHp / sh) ** 2 + rt * (dCp / sc) * (dHp / sh))
