"""v1.4 Figs. 6 and 7 with the four tool datasets (incl. MATWI) and the stacked proposed method.
  python f67_v7.py -> figures/fig6_tools.pdf/.png, figures/fig7_calib.pdf/.png"""
import pickle, numpy as np, functools
from style_cep import *
from v2 import *
from metrics import tool_metrics
import v6_analysis as V
import make_tables_v7 as T
import matplotlib.gridspec as gs
from matplotlib.colors import LogNorm
from pipeline import tags
DSC['MATWI'] = '#3d7a3a'; DNAME['MATWI'] = 'MATWI'
C['Framework'] = '#7fb0d8'; C['Framework alone'] = '#7fb0d8'; C['DE+CP'] = '#6b3a0a'
DS = ['PHM', 'NUAA', 'MILL', 'MATWI']
ST = pickle.load(open('out/v7_stack.pkl', 'rb'))
@functools.lru_cache(None)
def get(ds, t, m):
    if m in ('Stack', 'StackCP'): return ST[ds][t]['insp'][m]
    return V.preds(ds, t, 'insp', m)
tools = [(ds, t) for ds in DS for t in tags(ds)]
nd = {ds: len(tags(ds)) for ds in DS}; edges = np.cumsum([nd[d] for d in DS])
# ---------------- Fig. 7
MS = [('DE', 'DE', 'o', True), ('DE+', 'DE+', 'o', False), ('DE+CP', 'DE+CP', 'p', True), ('MCD', 'MCD', 'v', True), ('CQRraw', 'QR', 'D', False), ('CQR', 'CQR', 'D', True), ('CQR+', 'CQR+', 'h', True),
      ('Wiener', 'Wiener', 's', True), ('MCprior', 'Law', 'P', True), ('OursCP', 'Framework alone', '*', False), ('Stack', 'Proposed-raw', '*', False), ('StackCP', 'Proposed', '*', True)]
fig = plt.figure(figsize=(W2, 138 * MM)); G = gs.GridSpec(2, 4, figure=fig, wspace=0.36, hspace=0.5, top=0.86)
XL = {'PHM': (5, 120, [5, 10, 20, 50, 100]), 'NUAA': (40, 700, [50, 100, 200, 500]), 'MILL': (40, 700, [50, 100, 200, 500]), 'MATWI': (100, 4000, [100, 300, 1000, 3000])}
for j, ds in enumerate(DS):
    ax = fig.add_subplot(G[0, j]); ax.axhline(90, color=MID, lw=0.6, ls=(0, (3, 2)))
    lo, hi, tk = XL[ds]
    for m, nm, mk, fill in MS:
        a = T.agg(ds, 'insp', m)[0]; col = C[nm]; x = min(max(a['NMPIW'], lo), hi)
        ax.scatter(x, a['PICP'], s=40 if mk == '*' else 18, marker=mk, facecolors=col if fill else 'white', edgecolors=col, linewidths=0.8, zorder=3, label=nm, clip_on=False)
        if a['NMPIW'] > hi: ax.annotate(f'{a["NMPIW"]:.0f}→', (hi, a['PICP']), xytext=(-4, -16), textcoords='offset points', fontsize=6.4, color=col, ha='right')
    ax.set_xscale('log'); ax.set_ylim(0, 105); ax.set_xlim(lo, hi); ax.set_xticks(tk); ax.set_xticklabels([str(v) for v in tk]); ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel('NMPIW (% of life)')
    if j == 0: ax.set_ylabel('Coverage PICP (%)')
    ax.set_title(DNAME[ds], loc='left', fontsize=7.6); panel(ax, 'abcd'[j], x=-0.25)
    if j == 0: fig.legend(*ax.get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(0.5, 0.93), ncol=6, fontsize=7, handletextpad=0.15, columnspacing=0.7)
ax = fig.add_subplot(G[1, :])
for k, (m, nm, mk, fill) in enumerate([('DE', 'DE', 'o', True), ('DE+', 'DE+', 'o', False), ('CQR+', 'CQR+', 'h', True), ('Wiener', 'Wiener', 's', True), ('StackCP', 'Proposed', '*', True)]):
    v = np.array([tool_metrics(t, get(ds, t, m))['PICP'] for ds, t in tools]); x = np.arange(len(tools)) + (k - 2) * 0.15
    ax.scatter(x, v, s=22 if mk == '*' else 9, marker=mk, facecolors=C[nm] if fill else 'white', edgecolors=C[nm] if not fill else 'white', linewidths=0.6 if not fill else 0.3, label=nm, zorder=3)
    print('fig7 tools<80', nm, int((v < 80).sum()), 'zero', int((v == 0).sum()), '>=97', int((v >= 97).sum()))
ax.axhline(90, color=MID, lw=0.6, ls=(0, (3, 2)))
x0 = 0
for ds in DS:
    if x0: ax.axvline(x0 - 0.5, color=LIGHT, lw=0.6)
    ax.text(x0 + (nd[ds] - 1) / 2, -0.26, DNAME[ds], ha='center', fontsize=7.4, color=DSC[ds], clip_on=False, transform=ax.get_xaxis_transform()); x0 += nd[ds]
ax.set_xticks(range(len(tools))); ax.set_xticklabels([t for _, t in tools], fontsize=6.2, rotation=90); ax.set_ylim(-3, 103); ax.set_xlim(-0.6, len(tools) - 0.4)
ax.set_ylabel('Per-tool coverage (%)')
ax.legend(loc='lower left', ncol=5, fontsize=7, columnspacing=0.8, handletextpad=0.1, bbox_to_anchor=(0.0, 1.0), borderaxespad=0.1); panel(ax, 'e', x=-0.06)
fig.savefig('figs_cep/fig7_calib.pdf'); fig.savefig('figs_cep/fig7_calib.png', dpi=200)
