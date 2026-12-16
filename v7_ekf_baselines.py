"""v1.6 (CEP revision): EKF / UKF / adaptive-EKF baselines.

The same wear law, log-theta prior, effective-age offset, network evidence (wear-increment and RUL soft
sensors), mounting record, inspections and two-layer conformal step as the proposed framework; only the
state estimator changes.

  state x = (h, l, delta, b_inc, b_rul): normalised age h, l = log theta, model discrepancy delta (OU),
  AR(1) biases of the two soft sensors (coloured noise, state augmentation, parameters from nested residuals).
  process:   h_k = h_{k-1} + dt exp(-l),  delta_k = rho delta_{k-1} + w,  b_k = phi b_{k-1} + w
  measure:   inspection   v = h^{-1}(h) + delta + e_I
             inc sensor   z = h^{-1}(h) - v_mount + delta + b_inc + e
             RUL sensor   z = (h* - h) exp(l) - 0 + b_rul + e         (first passage of the law)
  EKF   Jacobians by central differences.
  UKF   unscented predict/update (alpha=0.5, beta=2, kappa=0).
  AEKF  Sage-Husa adaptive EKF: no bias states (soft-sensor errors treated as white) and each sensor's
        measurement-noise variance re-estimated online from the innovations (fading factor b=0.97).
The log-theta prior is the pseudo-BMA moment-matched mixture of the conditional and pooled priors (a Gaussian
filter cannot carry the mixture). RUL = (h* - h) exp(l) sampled from the filtered Gaussian of (h, l).
  NPROC=6 python v7_ekf_baselines.py [DS ...] -> out/v7_kf.pkl
"""
import os, sys, pickle, time, numpy as np
from multiprocessing import Pool
from v2 import *
from mc import theta_prior, make_insp
from pipeline import conformal_Q, cqr_score, cqr_apply, emask, rul_true

METH = ['EKF', 'UKF', 'AEKF']


class Curve:
    def __init__(s, M):
        s.vv = np.linspace(M.k[0], M.k[-1] + 0.5 * (M.k[-1] - M.k[0]), 4000); s.hh = M.h(s.vv); s.M = M
    def hinv(s, h): return np.interp(h, s.hh, s.vv)
    def h(s, v): return np.interp(v, s.vv, s.hh)


def prior_mm(k, tr, ds, L):
    th = L['th']; uc = (ds != 'PHM'); c = D[k]['c']
    structs = [True, False] if uc else [False]
    pri = [theta_prior(tr, th, u) for u in structs]
    if len(pri) == 1: return float(pri[0][0](c)), float(pri[0][1])
    LP = np.zeros((len(tr), 2))
    for jj, j in enumerate(tr):
        tr2 = [x for x in tr if x != j]
        for q, u in enumerate(structs):
            f, s_ = theta_prior(tr2, th, u)
            LP[jj, q] = -0.5 * ((np.log(th[j]) - f(D[j]['c'])) / s_) ** 2 - np.log(s_)
    rng = np.random.default_rng(0); U = rng.dirichlet(np.ones(len(tr)), size=1000)   # Bayesian-bootstrap pseudo-BMA, as in run_v2
    Z = len(tr) * U @ LP; Z -= Z.max(1, keepdims=True); W = np.exp(Z); W /= W.sum(1, keepdims=True); wp = W.mean(0)
    ms = np.array([f(c) for f, _ in pri]); ss = np.array([s for _, s in pri])
    m = float(wp @ ms); return m, float(np.sqrt(wp @ (ss ** 2 + (ms - m) ** 2)))


class KF:
    def __init__(s, meth, x, P):
        s.meth = meth; s.x = x; s.P = P; s.n = len(x)
    # ---- generic helpers (f: x(n,N)->x(n,N), g: x(n,N)->(N,)) ----
    def _sig(s, a=0.5, b=2.0):
        n = s.n; lam = a * a * n - n
        wm = np.full(2 * n + 1, 0.5 / (n + lam)); wm[0] = lam / (n + lam); wc = wm.copy(); wc[0] += 1 - a * a + b
        Lc = np.linalg.cholesky((n + lam) * s.P + 1e-15 * np.eye(n))
        X = np.column_stack([s.x] + [s.x + Lc[:, i] for i in range(n)] + [s.x - Lc[:, i] for i in range(n)])
        return X, wm, wc
    def _jac(s, f, x):
        n = len(x); J = []
        for i in range(n):
            e = np.zeros(n); e[i] = max(1e-6, 1e-4 * abs(x[i]))
            J.append((f((x + e)[:, None]) - f((x - e)[:, None])).reshape(-1) / (2 * e[i]))
        return np.array(J).T
    def predict(s, f, Q):
        if s.meth == 'ukf':
            X, wm, wc = s._sig(); Y = f(X); m = Y @ wm; d = Y - m[:, None]
            s.x = m; s.P = (d * wc) @ d.T + Q
        else:
            F = s._jac(f, s.x); s.x = f(s.x[:, None])[:, 0]; s.P = F @ s.P @ F.T + Q
        s.P = (s.P + s.P.T) / 2
    def update(s, g, z, r):
        """scalar update; returns innovation and its prior predictive variance (without r)"""
        if s.meth == 'ukf':
            X, wm, wc = s._sig(); Y = g(X); yb = float(Y @ wm); d = Y - yb
            Pyy0 = float(wc @ d ** 2); Pxy = ((X - s.x[:, None]) * wc) @ d
        else:
            H = s._jac(g, s.x).reshape(-1); yb = float(g(s.x[:, None])[0])
            Pyy0 = float(H @ s.P @ H); Pxy = s.P @ H
        nu = z - yb; S = Pyy0 + r; K = Pxy / S
        s.x = s.x + K * nu; s.P = s.P - np.outer(K, K) * S; s.P = (s.P + s.P.T) / 2
        return nu, Pyy0


def kf_run(k, tr, ds, insp_dt, srcs, meth='ekf', ns=4000, timing=False):
    L = law(tr, ds); C = Curve(L['M']); m0, s0 = prior_mm(k, tr, ds, L)
    hstar = float(C.h(TH[ds])); ins = make_insp(k, insp_dt, SIG_I); vI0 = ins[0]
    tt = D[k]['tte']; K = len(tt); sdl, elld = L['disc']; ebar, se = L['shift'][:2]
    adapt = meth == 'aekf'; mode = 'ukf' if meth == 'ukf' else 'ekf'
    names = ['inc', 'rul']; nb = 0 if adapt else 2; n = 3 + nb
    # initial state: model path starts at v_mount + eps, eps ~ N(ebar, se) (effective-age offset in wear units)
    va = max(vI0 + ebar, C.vv[0]); hm = float(C.h(va)); sl = (float(C.h(va + 1e-4)) - float(C.h(va - 1e-4))) / 2e-4
    x = np.zeros(n); x[0] = hm; x[1] = m0
    P = np.zeros((n, n)); P[0, 0] = (sl * se) ** 2; P[1, 1] = s0 ** 2; P[2, 2] = sdl ** 2
    for i, nm in enumerate(names[:nb]): P[3 + i, 3 + i] = srcs[nm]['psi'] * (srcs[nm]['kappa'] * srcs[nm]['s'][0]) ** 2
    kf = KF(mode, x, P)
    def gv(X): return C.hinv(X[0]) + X[2]                               # inspection / mount record
    def ginc(X): return C.hinv(X[0]) - vI0 + X[2] + (X[3] if nb else 0.0)
    def grul(X): return (hstar - X[0]) * np.exp(X[1]) + (X[4] if nb else 0.0)
    G = {'inc': ginc, 'rul': grul}
    lam = {nm: 1.0 for nm in names}; bfade = 0.97; kcount = 0
    kf.update(gv, vI0, SIG_I ** 2)                                      # condition on the mount record
    R = np.zeros(K); lo = np.zeros(K); hi = np.zeros(K); rng = np.random.default_rng(0); tcost = []
    for i in range(K):
        t0 = time.perf_counter()
        if i > 0:
            dt = tt[i] - tt[i - 1]; rho = np.exp(-dt / elld)
            a = np.ones(n); a[2] = rho
            for j, nm in enumerate(names[:nb]): a[3 + j] = srcs[nm]['phi']
            def f(X, dt=dt, a=a):
                Y = X * a[:, None]; Y[0] = X[0] + dt * np.exp(-X[1]); Y[1] = X[1]; return Y
            Q = np.zeros((n, n)); Q[0, 0] = 1e-12; Q[2, 2] = sdl ** 2 * (1 - rho ** 2)
            for j, nm in enumerate(names[:nb]):
                sc = srcs[nm]; Q[3 + j, 3 + j] = sc['psi'] * (sc['kappa'] * sc['s'][i]) ** 2 * (1 - sc['phi'] ** 2)
            kf.predict(f, Q); kcount += 1
            for nm in names:
                sc = srcs[nm]; base = (sc['kappa'] * sc['s'][i]) ** 2
                r = (1 - sc['psi']) * base if not adapt else lam[nm] * base
                nu, Pyy0 = kf.update(G[nm], sc['z'][i], r)
                if adapt:   # Sage-Husa: R_k = (1-d) R_{k-1} + d (nu^2 - H P- H'), d = (1-b)/(1-b^k)
                    d = (1 - bfade) / (1 - bfade ** kcount)
                    lam[nm] = float(np.clip((1 - d) * lam[nm] + d * max(nu * nu - Pyy0, 0.0) / base, 0.05, 1e3))
            if i in ins: kf.update(gv, ins[i], SIG_I ** 2)
        smp = rng.multivariate_normal(kf.x[:2], kf.P[:2, :2], ns)
        Rv = np.maximum((hstar - smp[:, 0]) * np.exp(smp[:, 1]) - 0.0, 0.0)
        R[i] = np.median(Rv); lo[i], hi[i] = np.quantile(Rv, [0.05, 0.95]); tcost.append(time.perf_counter() - t0)
    o = dict(R=R, lo=lo, hi=hi)
    if timing: o['t'] = np.array(tcost)
    return o


def job(arg):
    ds, k = arg; T = tags(ds); tr = [t for t in T if t != k]; N = Nets(ds, qens=True)
    srcs, _ = N.outer_srcs(k, tr); out = {}
    inner = {j: N.inner_srcs(k, j, tr) for j in tr}
    for scen, idt in [('none', None), ('insp', INSP[ds])]:
        d = {}
        for m in METH:
            o = kf_run(k, tr, ds, idt, srcs, meth=m.lower()); sc = []
            for j in tr:
                tr2 = [x for x in tr if x != j]
                oj = kf_run(j, tr2, ds, idt, inner[j], meth=m.lower()); mm = emask(j)
                sc.append(cqr_score(rul_true(j)[mm], oj['lo'][mm], oj['hi'][mm]))
            Q = conformal_Q(sc); lo_, hi_ = cqr_apply(np.maximum(o['lo'], 0), o['hi'], Q)
            d[m] = o; d[m + 'CP'] = dict(R=o['R'], lo=lo_, hi=hi_, Q=Q)
        out[scen] = d
    return ds, k, out


if __name__ == '__main__':
    DSS = sys.argv[1:] or ['PHM', 'NUAA', 'MILL', 'MATWI']
    args = [(ds, k) for ds in DSS for k in tags(ds)]; OUT = {}
    with Pool(int(os.environ.get('NPROC', '6'))) as p:
        for ds, k, o in p.imap_unordered(job, args):
            OUT.setdefault(ds, {})[k] = o; print(ds, k, flush=True)
    f = 'out/v7_kf.pkl'; old = pickle.load(open(f, 'rb')) if os.path.exists(f) else {}
    for ds in OUT: old[ds] = OUT[ds]
    pickle.dump(old, open(f, 'wb'))
    from metrics import tool_metrics
    for ds in OUT:
        for m in METH + [x + 'CP' for x in METH]:
            per = [tool_metrics(t, OUT[ds][t]['insp'][m]) for t in tags(ds)]
            print(ds, m, {c: round(float(np.nanmean([q[c] for q in per])), 1) for c in ['nMAE', 'MAElate', 'PICP', 'NMPIW', 'NIS']})
