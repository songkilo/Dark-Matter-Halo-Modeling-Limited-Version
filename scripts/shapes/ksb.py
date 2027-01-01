"""KSB+ moment measurement with Gaussian window (Kaiser, Squires & Broadhurst 1995; Luppino & Kaiser 1997;
Hoekstra et al. 1998).  All responses are derived here from first-order expansions of the windowed
second moments, so no external formulae are needed:

  Q_ij = sum W I x_i x_j,  T = Q11+Q22,  e = (Q11-Q22, 2 Q12)/T,   W = exp(-r^2/(2 rg^2))
  P_sh[a,b] = d e_a / d s_b   shear:  image(x) -> I((1+S)^-1 x), S = s1 sigma_z + s2 sigma_x  (s = g to 1st order)
  P_sm[a,b] = d e_a / d m_b   smear: convolution with a small anisotropic kernel of covariance m = m1 sz + m2 sx

All in the pixel frame (x = column, y = row); conversion to the sky frame is done by `to_sky`.
"""
import numpy as np


def _resp(dQ11, dQ22, dQ12, Q11, Q22, Q12):
    T = Q11 + Q22
    e1, e2 = (Q11 - Q22) / T, 2 * Q12 / T
    dT = dQ11 + dQ22
    return np.array([(dQ11 - dQ22 - e1 * dT) / T, (2 * dQ12 - e2 * dT) / T])


def measure_stamp(stamp, mask, x0, y0, rg, niter=4, sigma_pix=None):
    """Windowed moments of a stamp.  stamp: sky-subtracted image (2D), mask: True = use pixel.
    x0, y0: initial centroid in stamp pixel coordinates.  Returns dict (or None on failure)."""
    ny, nx = stamp.shape
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    m = mask.astype(float)
    I = stamp * m
    cx, cy = x0, y0
    for _ in range(niter):
        dx, dy = xx - cx, yy - cy
        W = np.exp(-(dx * dx + dy * dy) / (2 * rg * rg)) * m
        f = (W * I).sum()
        if not np.isfinite(f) or f <= 0:
            return None
        # fixed-point iteration for the window-weighted centroid (the factor 2 is the usual accelerator)
        cx += 2 * (W * I * dx).sum() / f
        cy += 2 * (W * I * dy).sum() / f
        if abs(cx - x0) > 3 * rg + 3 or abs(cy - y0) > 3 * rg + 3:
            return None
    dx, dy = xx - cx, yy - cy
    r2 = dx * dx + dy * dy
    W0 = np.exp(-r2 / (2 * rg * rg))
    W = W0 * m
    WI = W * I
    f = WI.sum()
    if f <= 0:
        return None
    Q11, Q22, Q12 = (WI * dx * dx).sum(), (WI * dy * dy).sum(), (WI * dx * dy).sum()
    T = Q11 + Q22
    if T <= 0:
        return None
    e = np.array([(Q11 - Q22) / T, 2 * Q12 / T])
    Wp = -W / (2 * rg ** 2)          # dW/d(r^2)
    Wpp = W / (4 * rg ** 4)          # d2W/d(r^2)^2
    Ip = I
    # --- shear response
    d1 = dx * dx - dy * dy
    d2 = 2 * dx * dy
    Psh = np.zeros((2, 2))
    # s1: (Sy) = (dx,-dy);  s2: (Sy) = (dy, dx)
    dQ = {}
    dQ[0] = ((WI * 2 * dx * dx).sum() + (2 * Wp * d1 * Ip * dx * dx).sum(),
             (-WI * 2 * dy * dy).sum() + (2 * Wp * d1 * Ip * dy * dy).sum(),
             0.0 + (2 * Wp * d1 * Ip * dx * dy).sum())
    dQ[1] = ((WI * 2 * dx * dy).sum() + (2 * Wp * d2 * Ip * dx * dx).sum(),
             (WI * 2 * dx * dy).sum() + (2 * Wp * d2 * Ip * dy * dy).sum(),
             (WI * r2).sum() + (2 * Wp * d2 * Ip * dx * dy).sum())
    for b in range(2):
        Psh[:, b] = _resp(*dQ[b], Q11, Q22, Q12)
    # --- smear response: 1/2 sum I [4 W'' f (x m x) + 4 W' ((m x)_i x_j + (m x)_j x_i) + 2 W m_ij]
    Psm = np.zeros((2, 2))
    for b in range(2):
        if b == 0:
            xmx, mx1, mx2, m11, m22, m12 = dx * dx - dy * dy, dx, -dy, 1.0, -1.0, 0.0
        else:
            xmx, mx1, mx2, m11, m22, m12 = 2 * dx * dy, dy, dx, 0.0, 0.0, 1.0
        t11 = 0.5 * (Ip * (4 * Wpp * dx * dx * xmx + 4 * Wp * 2 * mx1 * dx) + 2 * W * Ip * m11).sum()
        t22 = 0.5 * (Ip * (4 * Wpp * dy * dy * xmx + 4 * Wp * 2 * mx2 * dy) + 2 * W * Ip * m22).sum()
        t12 = 0.5 * (Ip * (4 * Wpp * dx * dy * xmx + 4 * Wp * (mx1 * dy + mx2 * dx)) + 2 * W * Ip * m12).sum()
        Psm[:, b] = _resp(t11, t22, t12, Q11, Q22, Q12)
    out = dict(e=e, T=T, Psh=Psh, Psm=Psm, flux_w=f, cx=cx, cy=cy)
    if sigma_pix is not None:
        # white-noise propagation: sigma_f^2 = s^2 sum W^2 ; Var(Q_ij) = s^2 sum W^2 x_i^2 x_j^2
        W2 = W * W
        s2 = sigma_pix ** 2
        out['snr'] = f / np.sqrt(s2 * W2.sum())
        vQ11, vQ22, vQ12 = s2 * (W2 * dx ** 4).sum(), s2 * (W2 * dy ** 4).sum(), s2 * (W2 * dx * dx * dy * dy).sum()
        c12 = s2 * (W2 * dx * dx * dy * dy).sum()
        # e1 = (Q11-Q22)/T: de1/dQ11 = 2 Q22/T^2, de1/dQ22 = -2 Q11/T^2 ;  e2 = 2Q12/T
        J1 = np.array([2 * Q22, -2 * Q11, 0.0]) / T ** 2
        J2 = np.array([-2 * Q12, -2 * Q12, 2 * T]) / T ** 2
        C = np.array([[vQ11, c12, s2 * (W2 * dx ** 3 * dy).sum()],
                      [c12, vQ22, s2 * (W2 * dx * dy ** 3).sum()],
                      [s2 * (W2 * dx ** 3 * dy).sum(), s2 * (W2 * dx * dy ** 3).sum(), vQ12]])
        out['sig_e'] = np.sqrt(np.array([J1 @ C @ J1, J2 @ C @ J2]))
    return out


def orthogonal_part(J):
    """Closest orthogonal matrix (polar decomposition) of the 2x2 pixel->sky Jacobian J."""
    U, _, Vt = np.linalg.svd(J)
    return U @ Vt


def to_sky(e1, e2, O):
    """Rotate/reflect spin-2 (e1,e2) from the pixel frame to the sky frame (x east, y north) using orthogonal O."""
    E = np.array([[e1, e2], [e2, -e1]])
    Es = O @ E @ O.T
    return Es[0, 0], Es[0, 1]


def to_sky_arr(e1, e2, O):
    a, b, c, d = O[0, 0], O[0, 1], O[1, 0], O[1, 1]
    # E' = O E O^T, E = [[e1,e2],[e2,-e1]]
    E11 = a * a * e1 + 2 * a * b * e2 - b * b * e1
    E12 = a * c * e1 + (a * d + b * c) * e2 - b * d * e1
    return E11, E12
