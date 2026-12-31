"""3D finite-difference reference solver matching the released ThermoPINNs physics.

Equation (physical units: mm, s, W, J; T in deg C), identical to
ThermoPINNs/Paper_Equation_param.py once the PINN's normalisation is undone
(t_phys = t * vm/v, u = T/UMAX):

    rho_cp(T) dT/dt = div( k(T) grad T ) + Q_goldak(x, y, z, t)

  k(T), rho_cp(T) : the upstream temperature-dependent fits (Hastelloy X).
                    The k / rho_cp INPUT columns of the network are vestigial
                    (never read by the physics), so they are not parameters here.
  Q               : Goldak double ellipsoid with the upstream tanh front/rear
                    switch (argfact 1000/mm), surface z = 0.03 mm, laser centre
                    x = vm * t, and the logistic start ramp at t = 0.03.
  BC              : zero flux on every face (upstream: Neumann 0 everywhere).
  IC              : 25 C at t = 0 (upstream: residual for t <= 0 is u_t only).

Domain: x in [-1, 1.8], y in [0, 1] (half domain; the source is symmetric in y and
the y = 0 plane is a symmetry plane = zero flux), z in [-1, 0.03]. Cell-centred
grid, explicit Euler, conservative face fluxes with arithmetic-mean face k.
Zero-flux faces are ghost cells replicating the boundary cell.

The 2D paper-3 solver's transverse-loss term k*beta*(T - T_amb) is deliberately
ABSENT: it only emulated the missing third dimension.
"""
import math, time
import numpy as np
import torch
import torch.nn.functional as F

VM, UMAX, T0 = 1.5, 3000.0, 25.0
XLIM, YLIM, ZLIM = (-1.0, 1.8), (0.0, 1.0), (-1.0, 0.03)
ZSURF = 0.03


def conductivity(T):          # W / (mm K)
    return (234.887443886408 + 0.018367198 * T + 225.10088 * torch.tanh(0.0118783 * (T - 1543.815))) / 1000.0


def rho_cp(T):                # J / (mm^3 K)
    return 8351.910158e-09 * (446.337248 + 0.14180844 * T
                              - 61.431671211432 * torch.exp(-0.00031858431233904 * (T - 525.0) ** 2)
                              + 1054.9650568 * torch.exp(-0.00006287810196136 * (T - 1545.0) ** 2))


def goldak(X, Y, Z, t_norm, P, a, b, cf, cr):
    """Upstream source(), with P in W and t normalised. Returns W / mm^3."""
    ff, fr = 2.0 / (1.0 + cr / cf), 2.0 / (1.0 + cf / cr)
    xc = t_norm * VM
    s_f = 0.5 + 0.5 * torch.tanh(1000.0 * (X - xc))
    s_r = 0.5 + 0.5 * torch.tanh(1000.0 * (xc - X))
    c = cf * s_f + cr * s_r
    f = ff * s_f + fr * s_r
    ramp = 1.0 - 1.0 / (1.0 + math.exp((t_norm - 0.03) * 400.0))
    return (2 * f * P / (a * b * c) * math.sqrt(3 / math.pi) ** 3
            * torch.exp(-3 * ((X - xc) ** 2 / c ** 2 + Y ** 2 / a ** 2 + (Z - ZSURF) ** 2 / b ** 2)) * ramp)


def _diffuse(T, inv_dx2):
    """Conservative div(k grad T) with zero-flux faces, and rho_cp(T). Fixed shapes,
    so it can be fused by torch.compile (the moving source window cannot).
    compile=False by default: on the DGX, Triton cannot build (no Python.h)."""
    k = conductivity(T); rc = rho_cp(T)
    Tp = F.pad(T[None, None], (1, 1, 1, 1, 1, 1), mode="replicate")[0, 0]
    kp = F.pad(k[None, None], (1, 1, 1, 1, 1, 1), mode="replicate")[0, 0]
    fx = 0.5 * (kp[1:, 1:-1, 1:-1] + kp[:-1, 1:-1, 1:-1]) * (Tp[1:, 1:-1, 1:-1] - Tp[:-1, 1:-1, 1:-1])
    fy = 0.5 * (kp[1:-1, 1:, 1:-1] + kp[1:-1, :-1, 1:-1]) * (Tp[1:-1, 1:, 1:-1] - Tp[1:-1, :-1, 1:-1])
    fz = 0.5 * (kp[1:-1, 1:-1, 1:] + kp[1:-1, 1:-1, :-1]) * (Tp[1:-1, 1:-1, 1:] - Tp[1:-1, 1:-1, :-1])
    rhs = (fx[1:] - fx[:-1] + fy[:, 1:] - fy[:, :-1] + fz[:, :, 1:] - fz[:, :, :-1]) * inv_dx2
    return rhs, rc


_diffuse_compiled = None


def grid(dx):
    nx = int(round((XLIM[1] - XLIM[0]) / dx)); ny = int(round((YLIM[1] - YLIM[0]) / dx))
    nz = int(round((ZLIM[1] - ZLIM[0]) / dx))
    xs = XLIM[0] + (np.arange(nx) + 0.5) * dx
    ys = YLIM[0] + (np.arange(ny) + 0.5) * dx
    zs = ZLIM[0] + (np.arange(nz) + 0.5) * dx
    return xs, ys, zs


def solve(P, v, a=0.05, b=0.11, cf=0.05, cr=0.16, dx=0.01, t_end=1.0, device="cuda",
          dtype=torch.float32, safety=0.9, src_halfwidth=6.0, verbose=False, snap_t=(), compile=False):
    """Integrate from t=0 to t_end (normalised). Returns dict with field T (nx,ny,nz) on CPU.

    snap_t: normalised times at which to also store the field (landed on exactly);
    returned as dict snaps {t: T}."""
    dev = torch.device(device)
    xs, ys, zs = grid(dx)
    X = torch.tensor(xs, dtype=dtype, device=dev)[:, None, None]
    Y = torch.tensor(ys, dtype=dtype, device=dev)[None, :, None]
    Z = torch.tensor(zs, dtype=dtype, device=dev)[None, None, :]
    T = torch.full((xs.size, ys.size, zs.size), T0, dtype=dtype, device=dev)
    t_scale = VM / v                                  # seconds per unit normalised time
    t_phys_end = t_end * t_scale
    # Source window: beyond src_halfwidth * (semi-axis) the Goldak term is < exp(-3*36).
    jy = int(np.searchsorted(ys, src_halfwidth * a)) + 1
    kz = int(np.searchsorted(zs, ZSURF - src_halfwidth * b))
    t, steps, t0 = 0.0, 0, time.time()
    inv_dx2 = 1.0 / dx ** 2
    # Fixed step from the WORST-CASE diffusivity over the whole temperature range:
    # k rises ~50x from 25 C to the melt and the source heats a cell by hundreds of
    # degrees per step, so a step sized from the current field goes stale at once.
    Tr = torch.linspace(T0, 4000.0, 8000, dtype=torch.float64)
    dt = safety * dx ** 2 / (6.0 * float((conductivity(Tr) / rho_cp(Tr)).max()))
    pending = sorted(float(s) * t_scale for s in snap_t if 0 < s <= t_end)
    snaps = {}
    global _diffuse_compiled
    diffuse = _diffuse
    if compile and dev.type == "cuda":
        if _diffuse_compiled is None:
            _diffuse_compiled = torch.compile(_diffuse, dynamic=False)
        diffuse = _diffuse_compiled
    while t < t_phys_end - 1e-15:
        dt_step = min(dt, t_phys_end - t, (pending[0] - t) if pending else dt)
        tn = t / t_scale
        rhs, rc = diffuse(T, inv_dx2)
        xc = tn * VM
        i0 = max(int(np.searchsorted(xs, xc - src_halfwidth * cr)) - 1, 0)
        i1 = min(int(np.searchsorted(xs, xc + src_halfwidth * cf)) + 1, xs.size)
        if i1 > i0:
            rhs[i0:i1, :jy, kz:] += goldak(X[i0:i1], Y[:, :jy], Z[:, :, kz:], tn, P, a, b, cf, cr)
        T = T + dt_step * rhs / rc
        t += dt_step; steps += 1
        while pending and t >= pending[0] - 1e-15:
            snaps[round(pending.pop(0) / t_scale, 6)] = T.float().cpu().numpy()
        if steps % 2000 == 0:
            tmax = float(T.max())
            if not math.isfinite(tmax) or tmax > 1e5:
                raise FloatingPointError("FD solution diverged at step %d (Tmax=%s)" % (steps, tmax))
            if verbose and steps % 10000 == 0:
                print("  step %d t=%.4f Tmax=%.1f" % (steps, t / t_scale, tmax), flush=True)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return dict(T=T.float().cpu().numpy(), snaps=snaps, xs=xs, ys=ys, zs=zs, dx=dx, steps=steps,
                wall_s=time.time() - t0, P=P, v=v, a=a, b=b, cf=cf, cr=cr, t_end=t_end)


def pool_dims(T, xs, ys, zs, t_melt=1345.0):
    """Melt-pool length (x), half-width (y, half domain) and depth (z) from T >= t_melt."""
    m = T >= t_melt
    if not m.any():
        return dict(length=0.0, half_width=0.0, depth=0.0)
    ix, iy, iz = np.where(m)
    dx = xs[1] - xs[0]
    return dict(length=float(xs[ix].max() - xs[ix].min() + dx),
                half_width=float(ys[iy].max() + dx / 2),
                depth=float(ZSURF - (zs[iz].min() - dx / 2)))
