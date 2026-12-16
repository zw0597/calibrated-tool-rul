"""Graphical abstract v1.6: Problem -> Diagnosis -> Method -> Evidence, all panels from the paper's data.
  python ga_v7.py -> figures/graphical_abstract.pdf/.png"""
import pickle, os, numpy as np
from style2 import *
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from v2 import Nets, tags, D, emask, rul_true
from metrics import tool_metrics
from v7_tests import preds
plt.rcParams.update({'font.size': 8.5, 'axes.labelsize': 8.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.2})
W, H = 13.28, 5.31
fig = plt.figure(figsize=(W, H)); bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(0, H); bg.axis('off')
COL = [('#b2442c', 'PROBLEM'), ('#8c6d1f', 'DIAGNOSIS'), ('#1b5e8c', 'METHOD'), ('#3c8c6e', 'EVIDENCE')]
X0 = [0.12, 3.36, 6.60, 9.98]; WID = [3.06, 3.06, 3.20, 3.18]
TITLES = ['Deep-network errors persist\non unseen tools', 'Variance inflation predicts\nthe coverage loss', 'Fusion that models the\npersistent error', 'Calibrated intervals,\nbetter decisions']
bg.text(W / 2, H - 0.13, 'Coloured-noise state estimation with deep soft sensors for calibrated remaining-useful-life prediction of cutting tools', ha='center', va='top', fontsize=12.5, fontweight='bold', color=INK)
for i, ((c, tag), x, w, t) in enumerate(zip(COL, X0, WID, TITLES)):
    bg.add_patch(FancyBboxPatch((x, 0.12), w, H - 0.68, boxstyle='round,pad=0.0,rounding_size=0.08', fc='white', ec=c, lw=1.3))
    bg.add_patch(FancyBboxPatch((x, H - 1.18), w, 0.62, boxstyle='round,pad=0.0,rounding_size=0.08', fc=c, ec=c, lw=1.3))
    bg.text(x + 0.12, H - 0.66, f'{i+1}  {tag}', color='white', fontsize=8, fontweight='bold', va='top')
    bg.text(x + 0.12, H - 0.86, t.replace('\n', ' '), color='white', fontsize=8.6, fontweight='bold', va='top')
    if i < 3: bg.add_patch(FancyArrowPatch((x + w + 0.01, 2.55), (X0[i + 1] - 0.01, 2.55), arrowstyle='-|>', mutation_scale=14, color=MID, lw=1.4))
# ---------- 1. ACF of normalised residuals on unseen tools (inner LOTO), PHM2010 + NUAA
NS = {ds: Nets(ds, True) for ds in ['PHM', 'NUAA']}; lags = np.arange(31); A = {'inc': [], 'rul': []}; P = {'inc': [], 'rul': []}
for ds in NS:
    for k in tags(ds):
        tr = [t for t in tags(ds) if t != k]; pI, pR = NS[ds].params(k, tr); P['inc'].append(pI); P['rul'].append(pR)
        for j in tr:
            I, R = NS[ds].inner(k, j)
            for src, z in [('inc', (I['z'] - (D[j]['wte'] - D[j]['wte'][0])) / I['s']), ('rul', ((R['z'] - rul_true(j)) / R['s'])[emask(j)])]:
                if len(z) < 35: continue
                v = np.mean(z * z); A[src].append([np.mean(z[l:] * z[:len(z) - l]) / v if l else 1.0 for l in lags])
ax = fig.add_axes([0.065, 0.36, 0.165, 0.38])
for src, col, lab in [('inc', '#b2442c', 'wear-increment net'), ('rul', '#1b5e8c', 'RUL net')]:
    a = np.array(A[src]); ax.fill_between(lags, np.percentile(a, 25, 0), np.percentile(a, 75, 0), color=col, alpha=0.15, lw=0)
    ax.plot(lags, np.median(a, 0), color=col, lw=1.6, label=lab)
ax.plot(lags, (lags == 0).astype(float), color=INK, lw=1.0, ls=(0, (1.5, 1.5)), label='i.i.d. assumption')
ax.set_xlim(0, 30); ax.set_ylim(-0.25, 1.05); ax.set_xlabel('lag (windows)'); ax.set_ylabel('autocorrelation of error')
ax.legend(loc='upper right', fontsize=6.8, handlelength=1.4)
psi = np.array([p['psi'] for v in P.values() for p in v]); kap = np.array([p['kappa'] for v in P.values() for p in v])
bg.text(0.24, 1.36, 'Held-out residuals, PHM2010 + NUAA (median, IQR)', fontsize=7.4, color=MID, va='top')
bg.text(0.24, 1.08, f'• here: {np.percentile(psi,10):.0%}–{psi.max():.0%} of error variance persists', fontsize=7.8, va='top')
bg.text(0.24, 0.80, f'• here: nominal spread too small by ×{np.percentile(kap,10):.1f}–{kap.max():.1f}', fontsize=7.8, va='top')
bg.text(0.24, 0.52, '• about ⅔ or more on all 53 tools and 100 engines', fontsize=7.8, va='top')
bg.text(0.24, 0.27, '→ naive fusion is over-confident', fontsize=8.2, va='top', fontweight='bold', color='#b2442c')
# ---------- 2. variance-inflation diagnostic: predicted vs observed coverage
L = pickle.load(open('out/v7_law.pkl', 'rb'))
for f in ['out/v7_law_ext.pkl']:
    if os.path.exists(f): L.update(pickle.load(open(f, 'rb')))
ax = fig.add_axes([0.312, 0.36, 0.165, 0.38]); ax.axhline(0.9, color=INK, lw=1.0, ls=(0, (1.5, 1.5)))
for ds, src, col, nm in [('PHM', 'inc', '#b2442c', 'PHM2010'), ('NUAA', 'rul', '#1b5e8c', 'NUAA'), ('CMAPSS', 'rul', '#3c8c6e', 'C-MAPSS engines')]:
    rows = {}
    for k, v in L.items():
        if k[0] == ds and k[2] == src: rows.setdefault(k[3], []).append(v)
    mx = max(len(v) for v in rows.values()); ns = sorted(n for n, v in rows.items() if len(v) >= max(3, 0.5 * mx))
    ax.plot(ns, [np.mean([a['pred_rc'] for a in rows[n]]) for n in ns], color=col, lw=1.4)
    ax.plot(ns, [np.mean([a['emp_rc'] for a in rows[n]]) for n in ns], 'o', color=col, ms=4.2, mec='white', mew=0.6, label=nm)
ax.plot([], [], color=MID, lw=1.4, label='predicted'); ax.plot([], [], 'o', color=MID, ms=4, label='observed')
ax.set_xscale('log'); ax.set_xlim(0.8, 260); ax.set_ylim(0, 1); ax.set_xticks([1, 10, 100]); ax.set_xticklabels(['1', '10', '100'])
ax.set_xlabel('windows averaged, $n$'); ax.set_ylabel('coverage of nominal 90%'); ax.legend(loc='lower left', fontsize=6.6, ncol=1, handlelength=1.2)
ax.text(0.98, 0.925, 'i.i.d. model: 90% for all $n$', transform=ax.transAxes, ha='right', fontsize=6.6, color=INK)
bg.text(3.48, 1.36, r'$\nu_n=(1-\psi)+\psi\,g_n(\phi)$,  coverage $=2\Phi(z/\sqrt{\nu_n})-1$', fontsize=8.2, va='top')
bg.text(3.48, 1.06, '• 3 parameters from nested folds, tested out of sample', fontsize=7.8, va='top')
bg.text(3.48, 0.78, '• error 0.11 vs 0.33 for the independence model', fontsize=7.8, va='top')
bg.text(3.48, 0.50, '• one window of evidence ≈ 1/5–1/200 independent', fontsize=7.8, va='top')
bg.text(3.48, 0.27, '→ recalibrating windows is not enough', fontsize=8.2, va='top', fontweight='bold', color='#8c6d1f')
# ---------- 3. method flow
c3 = '#1b5e8c'; x0 = X0[2] + 0.14; w3 = WID[2] - 0.28
def blk(y, h, title, body, fc='#eef4fa', new=False):
    bg.add_patch(FancyBboxPatch((x0, y), w3, h, boxstyle='round,pad=0.0,rounding_size=0.05', fc=fc, ec=c3, lw=1.0 if not new else 1.6))
    bg.text(x0 + 0.08, y + h - 0.06, title, fontsize=7.9, fontweight='bold', va='top', color=INK)
    bg.text(x0 + 0.08, y + h - 0.30, body, fontsize=7.3, va='top', color='#333333', linespacing=1.25)
    if new: bg.text(x0 + w3 - 0.07, y + h - 0.06, 'NEW', fontsize=6.4, fontweight='bold', color='white', va='top', ha='right', bbox=dict(boxstyle='round,pad=0.15', fc='#b2442c', ec='none'))
blk(3.42, 0.62, 'Mixed-effects scale-family wear law', r'$h(v_i(t))=a_i+t/\theta_i$; extended-Taylor prior on $\theta_i$')
blk(2.68, 0.66, 'Persistent-bias deep evidence', r'$y_k=f_k+b_k+w_k$,  $b_k=\phi\,b_{k-1}+\eta_k$' + '\nidentified by moments from nested residuals', new=True)
blk(1.94, 0.66, 'Grid filter + discrepancy-aware RUL', 'fuses law, evidence, inspections, OU discrepancy $\\delta$;\nRUL = first passage of $v+\\delta$; hypothesis averaging', new=True)
blk(1.20, 0.66, 'Stacking + tool-level conformal step', 'nested-weight stacking with inspection-aware DE;\ntools as exchangeable units (two-layer CP)', new=True)
for ya, yb in [(3.42, 3.34), (2.68, 2.60), (1.94, 1.86)]:
    bg.add_patch(FancyArrowPatch((x0 + w3 / 2, ya), (x0 + w3 / 2, yb), arrowstyle='-|>', mutation_scale=9, color=c3, lw=1.0))
bg.text(x0 + 0.02, 0.98, 'Inputs: signal windows, cutting condition,\nmounting wear, sparse inspections', fontsize=7.3, va='top', color=MID, linespacing=1.25)
bg.text(x0 + 0.02, 0.44, 'Output: RUL median + calibrated interval', fontsize=8.0, va='top', fontweight='bold', color=c3)
# ---------- 4. evidence
ax = fig.add_axes([0.79, 0.395, 0.19, 0.345]); DS = [('PHM', 'PHM2010'), ('NUAA', 'NUAA'), ('MILL', 'NASA'), ('MATWI', 'MATWI*')]
MS = [('DE', 'deep ensemble', 'o', '#d08a1f', True), ('DE+', 'DE + inspections', 'o', '#9a5b13', False), ('CQR+', 'conformal QR', 'h', '#c2569a', True), ('StackCP', 'proposed', '*', '#1b5e8c', True)]
ax.axhline(90, color=LIGHT, lw=0.9, ls=(0, (3, 2)))
for j, (m, nm, mk, col, fill) in enumerate(MS):
    v = [np.nanmean([tool_metrics(t, preds(ds, t, 'insp', m))['PICP'] for t in tags(ds)]) for ds, _ in DS]
    x = np.arange(4) + (j - 1.5) * 0.16
    ax.scatter(x, v, s=70 if mk == '*' else 26, marker=mk, facecolors=col if fill else 'white', edgecolors=col, linewidths=1.0, label=nm, zorder=3)
ax.set_xticks(range(4)); ax.set_xticklabels([n for _, n in DS]); ax.set_ylim(15, 102); ax.set_ylabel('interval coverage (%)')
ax.legend(loc='lower right', fontsize=6.5, ncol=2, handletextpad=0.1, columnspacing=0.6)
ax.text(3.45, 91, '90%', fontsize=6.6, color=MID, va='bottom', ha='right')
bg.text(10.08, 1.36, '40 tools, 4 datasets (*held out), 21 baselines', fontsize=7.4, color=MID, va='top')
bg.text(10.08, 1.08, '• calibrated coverage 89–94% on every dataset', fontsize=7.8, va='top')
bg.text(10.08, 0.80, '• interval score lower than 17 of 19', fontsize=7.8, va='top')
bg.text(10.08, 0.52, '• late-life error lower than all 19', fontsize=7.8, va='top')
bg.text(10.08, 0.27, '→ lowest replacement cost rate', fontsize=8.2, va='top', fontweight='bold', color='#3c8c6e')
fig.savefig('figures/graphical_abstract.png', dpi=200); fig.savefig('figures/graphical_abstract.pdf')
print('psi range', psi.min(), np.percentile(psi, 10), psi.max(), 'kappa', kap.min(), np.percentile(kap, 10), kap.max())
