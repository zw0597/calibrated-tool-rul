"""v1.6 (CEP revision): per-window computing cost of the complete online pipeline, single thread.

  per window:  (1) soft sensors: 5 wear-increment nets + 5 RUL quantile nets + 5 DE+ nets (forward pass, batch 1)
               (2) bank of grid filters (run_v2; per-window cost = (T(full history) - T(first 3 windows)) / (K-3))
               (3) stacking with DE+ and conformal adjustment
  and, for comparison, the EKF / UKF / adaptive-EKF filters of v7_ekf_baselines.py.
Network weights do not affect the cost, so the soft sensors are instantiated with the trained architecture and
input sizes. Run with one thread:
  OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NT=1 python v7_timing.py <label>         (performance core)
  taskpolicy -c background env ... python v7_timing.py <label>                           (efficiency core only)
-> out/v7_timing_<label>.pkl"""
import os, sys, time, pickle, resource, platform, numpy as np, torch
torch.set_num_threads(1)
from v2 import *
import lib
from lib import Net, Norm, P as PST
import v7_ekf_baselines as KB
from pipeline import cqr_apply

LABEL = sys.argv[1] if len(sys.argv) > 1 else 'pcore'
REP = int(os.environ.get('REP', '3'))


def nets_cost(k, tr, nwin=200):
    X = D[k]['Xte']; ch = X.shape[2]; ns = PST[k]['Ste'].shape[1]
    specs = [(2, 3)] * 5 + [(5, 3)] * 5 + [(2, 6)] * 5          # (outputs, condition inputs): inc, RUL quantile, DE+
    nets = []
    for nout, nc in specs:
        n = Net(ch, ns, nout, nc=nc); n.eval(); nets.append((n, nc))
    nm = Norm(tr); Xa, Sa, Ca = nm(k, 'te')
    idx = np.linspace(0, len(Xa) - 1, nwin).astype(int); ts = []
    with torch.no_grad():
        for i in idx:
            x, s = Xa[i:i + 1], Sa[i:i + 1]; t0 = time.perf_counter()
            for n, nc in nets:
                c = torch.zeros(1, nc); c[:, :Ca.shape[1]] = Ca[i:i + 1][:, :min(nc, Ca.shape[1])]; n(x, s, c)
            ts.append(time.perf_counter() - t0)
    npar = sum(sum(p.numel() for p in n.parameters()) for n, _ in nets)
    return float(np.median(ts)), float(np.percentile(ts, 95)), npar, X.shape[1:]


def bank_cost(k, tr, ds, srcs):
    full = {kk: D[k][kk] for kk in ('tte', 'wte')}; K = len(full['tte'])
    def run(nk):
        D[k]['tte'] = full['tte'][:nk]; D[k]['wte'] = full['wte'][:nk]
        t0 = time.perf_counter(); o = run_v2(k, tr, srcs, INSP[ds]); dt = time.perf_counter() - t0
        D[k]['tte'], D[k]['wte'] = full['tte'], full['wte']; return dt, o
    run(3)   # warm-up (law and prior caches are offline quantities)
    tf = min(run(K)[0] for _ in range(REP)); t3 = min(run(3)[0] for _ in range(REP))
    o = run(K)[1]; nh = len(o['bank'])
    return (tf - t3) / (K - 3), tf, K, nh


def stack_cost(n=2000):
    q1 = np.sort(np.random.rand(5)) * 100; q2 = np.sort(np.random.rand(5)) * 100; ts = []
    for _ in range(n):
        t0 = time.perf_counter(); q = 0.6 * q1 + 0.4 * q2; cqr_apply(np.array([q[0]]), np.array([q[4]]), 0.2); ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def kf_cost(k, tr, ds, srcs):
    out = {}
    for m in KB.METH:
        o = min((KB.kf_run(k, tr, ds, INSP[ds], srcs, meth=m.lower(), timing=True, ns=4000) for _ in range(REP)), key=lambda r: r['t'][1:].sum())
        out[m] = float(np.median(o['t'][1:]))
    return out


if __name__ == '__main__':
    RES = dict(label=LABEL, machine=platform.machine(), proc=platform.processor(), torch_threads=torch.get_num_threads(), ds={})
    for ds in ['PHM', 'NUAA', 'MILL', 'MATWI']:
        T = tags(ds); k = T[0]; tr = [t for t in T if t != k]; N = Nets(ds, qens=True)
        srcs, _ = N.outer_srcs(k, tr)
        nmed, n95, npar, shp = nets_cost(k, tr)
        bw, btot, K, nh = bank_cost(k, tr, ds, srcs)
        sc = stack_cost(); kc = kf_cost(k, tr, ds, srcs)
        RES['ds'][ds] = dict(tool=k, K=K, win_shape=shp, nets_ms=nmed * 1e3, nets95_ms=n95 * 1e3, nparams=npar,
                             bank_ms=bw * 1e3, bank_hyp=nh, bank_total_s=btot, stack_ms=sc * 1e3,
                             total_ms=(nmed + bw + sc) * 1e3, kf_ms={m: v * 1e3 for m, v in kc.items()})
        print(ds, {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in RES['ds'][ds].items()}, flush=True)
    RES['maxrss_MB'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
    print('peak RSS MB', round(RES['maxrss_MB'], 1))
    pickle.dump(RES, open(f'out/v7_timing_{LABEL}.pkl', 'wb'))
