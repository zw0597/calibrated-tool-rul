"""Backbone study for JIM: the framework (unstacked, periodic inspections, two-layer conformal step) with the
wear-increment soft sensor implemented as 1D-CNN (paper), BiLSTM or Transformer; same RUL evidence, same law,
same settings. Reports the identified error persistence (kappa, psi, phi) and nMAE / PICP / NWS per backbone,
plus the independent-error variant (ar_on=False) of each backbone (raw intervals).
usage: python jim_backbone/eval_arch.py PHM|NUAA"""
import sys, os, pickle, time
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, '.')
import numpy as np
from v2 import *
from metrics import tool_metrics
ds = sys.argv[1]; T = tags(ds); idt = INSP[ds]
class NetsArch(Nets):
    def __init__(s, ds, trunk):
        super().__init__(ds, qens=True); s.trunk = trunk
        if trunk != 'cnn':
            s.AO = pickle.load(open(f'out/nets_{ds}_arch.pkl', 'rb'))
            s.AI = pickle.load(open(f'out/nets_{ds}_archinner.pkl', 'rb'))
    def outer(s, k):
        I, R = super().outer(k)
        if s.trunk != 'cnn':
            mu, sd = ens(s.AO, ('inc', s.trunk, k)); I = inc_src(mu, sd)
        return I, R
    def inner(s, k, j):
        I, R = super().inner(k, j)
        if s.trunk != 'cnn':
            mu, sd = ens(s.AI, ('inc', s.trunk, k, j)); I = inc_src(mu, sd)
        return I, R
OUT = {}; t0 = time.time()
for trunk in ['cnn', 'tf', 'lstm']:
    N = NetsArch(ds, trunk); per = []; perw = []; prm = []
    for k in T:
        tr = [t for t in T if t != k]
        S, (pI, pR) = N.outer_srcs(k, tr); prm.append(pI)
        o = run_v2(k, tr, S, idt)
        ow = run_v2(k, tr, S, idt, ar_on=False)
        sc = []
        for j in tr:
            tr2 = [x for x in tr if x != j]
            oj = run_v2(j, tr2, N.inner_srcs(k, j, tr), idt)
            m = emask(j); sc.append(cqr_score(rul_true(j)[m], oj['Rq'][m, 0], oj['Rq'][m, 4]))
        Q = conformal_Q(sc); lo, hi = cqr_apply(o['Rq'][:, 0], o['Rq'][:, 4], Q)
        per.append(dict(raw=tool_metrics(k, dict(R=o['R'], lo=o['Rq'][:, 0], hi=o['Rq'][:, 4])),
                        cp=tool_metrics(k, dict(R=o['R'], lo=lo, hi=hi)),
                        indep=tool_metrics(k, dict(R=ow['R'], lo=ow['Rq'][:, 0], hi=ow['Rq'][:, 4]))))
        print(ds, trunk, k, round(time.time() - t0), flush=True)
    OUT[trunk] = dict(per=per, params=prm)
    pickle.dump(OUT, open(f'jim_backbone/arch_eval_{ds}.pkl', 'wb'))
for trunk, r in OUT.items():
    f = lambda part, key: np.mean([p[part][key] for p in r['per']])
    pk = {q: np.mean([p[q] for p in r['params']]) for q in r['params'][0] if np.isscalar(r['params'][0][q])}
    print(ds, trunk, 'params', {q: round(float(v), 3) for q, v in pk.items()})
    print(ds, trunk, 'CP nMAE %.1f PICP %.1f NWS %.0f | raw PICP %.1f NWS %.0f | indep PICP %.1f NWS %.0f' % (
        f('cp', 'nMAE'), f('cp', 'PICP'), f('cp', 'NIS'), f('raw', 'PICP'), f('raw', 'NIS'), f('indep', 'PICP'), f('indep', 'NIS')))
print('DONE')
