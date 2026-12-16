"""CEP Fig. 6: (a) per-tool nMAE distribution by method (strip + median), (b-e) error along the life. -> figs_cep/fig6_tools.pdf/png"""
import pickle, numpy as np, functools
from style_cep import *
from v2 import *
from metrics import tool_metrics
import v6_analysis as V
import matplotlib.gridspec as gs
from pipeline import tags
DSC['MATWI'] = '#3d7a3a'; DNAME['MATWI'] = 'MATWI'
DS = ['PHM', 'NUAA', 'MILL', 'MATWI']; MK = {'PHM': 'o', 'NUAA': 's', 'MILL': '^', 'MATWI': 'D'}
ST = pickle.load(open('out/v7_stack.pkl', 'rb'))
@functools.lru_cache(None)
def get(ds, t, m):
    if m in ('Stack', 'StackCP'): return ST[ds][t]['insp'][m]
    return V.preds(ds, t, 'insp', m)
MP = [('Pop', 'Pop'), ('DE', 'DE'), ('MCD', 'MCD'), ('CQRraw', 'QR'), ('DE+', 'DE+'), ('QR+', 'QR+'), ('Wiener', 'Wiener'), ('WienerC', 'Wiener-C'),
      ('PFC', 'PF-C'), ('MCprior', 'Law'), ('OursCP', 'Framework'), ('StackCP', 'Proposed')]
fig = plt.figure(figsize=(W2, 150 * MM)); G = gs.GridSpec(4, 2, figure=fig, width_ratios=[1.0, 0.92], wspace=0.42, hspace=0.75)
ax = fig.add_subplot(G[:, 0]); rng = np.random.default_rng(0)
for j, (m, nm) in enumerate(MP):
    allv = []
    for ds in DS:
        v = np.array([tool_metrics(t, get(ds, t, m))['nMAE'] for t in tags(ds)]); allv += list(v)
        y = j + rng.uniform(-0.28, 0.28, len(v))
        ax.scatter(np.clip(v, 1, 1000), y, s=9, marker=MK[ds], facecolors='none' if m not in ('StackCP',) else DSC[ds], edgecolors=DSC[ds], linewidths=0.6, alpha=0.85, zorder=3,
                   label=DNAME[ds] if j == 0 else None)
    med = np.median(allv); ax.plot([med, med], [j - 0.38, j + 0.38], color=INK, lw=1.8, zorder=4)
    ax.text(1150, j, f'{med:.1f}', va='center', ha='left', fontsize=7, color=INK)
ax.axhspan(len(MP) - 1.5, len(MP) - 0.5, color=FAINT, zorder=0, lw=0)
ax.set_xscale('log'); ax.set_xlim(1, 1000); ax.set_xticks([1, 10, 100, 1000]); ax.set_xticklabels(['1', '10', '100', '1000'])
ax.set_yticks(range(len(MP))); ax.set_yticklabels([n for _, n in MP]); ax.set_ylim(len(MP) - 0.5, -0.5)
ax.set_xlabel(r'$n$MAE per test tool (%), 40 tools'); ax.text(1.02, -0.035, 'median', transform=ax.transAxes, fontsize=7, ha='left', va='top', color=INK)
ax.legend(loc='lower left', bbox_to_anchor=(0.0, 1.01), ncol=4, fontsize=7, handletextpad=0.1, columnspacing=0.6, borderaxespad=0)
panel(ax, 'a', x=-0.30, y=1.06)
for j, ds in enumerate(DS):
    ax = fig.add_subplot(G[j, 1]); nb = 5 if ds == 'MILL' else 10; bb = np.linspace(0, 1, nb + 1); cc = (bb[1:] + bb[:-1]) / 2
    for m, nm, col, ls in [('DE', 'DE', C['DE'], '-'), ('DE+', 'DE+', C['DE+'], (0, (4, 1, 1, 1))), ('CQRraw', 'QR', C['QR'], '-'), ('Wiener', 'Wiener', C['Wiener'], (0, (3, 1.5))),
                           ('MCprior', 'Law', C['Law'], (0, (1, 1))), ('StackCP', 'Proposed', C['Proposed'], '-')]:
        E = np.full((len(tags(ds)), nb), np.nan)
        for i, t in enumerate(tags(ds)):
            mk = emask(t); fr = D[t]['tte'][mk] / tfail(t); e = np.abs(get(ds, t, m)['R'][mk] - rul_true(t)[mk]) / tfail(t) * 100
            for b in range(nb):
                s = (fr >= bb[b]) & (fr < bb[b + 1])
                if s.any(): E[i, b] = e[s].mean()
        mu = np.nanmean(E, 0); ax.plot(cc, mu, color=col, ls=ls, lw=1.6 if nm == 'Proposed' else 1.0, marker='o' if nm == 'Proposed' else None, ms=3, label=nm)
        if nm == 'Proposed': ax.fill_between(cc, np.nanmin(E, 0), np.nanmax(E, 0), color=C['Proposed'], alpha=0.12, lw=0)
    ax.set_xlim(0, 1); ax.set_ylim(0, {'PHM': 40, 'NUAA': 90, 'MILL': 80, 'MATWI': 300}[ds]); ax.set_ylabel('error (% of life)')
    if j == 3: ax.set_xlabel(r'Life fraction $t/T$')
    ax.set_title(DNAME[ds], loc='left', fontsize=7.6)
    if j == 0: ax.legend(loc='lower left', bbox_to_anchor=(-0.02, 1.18), ncol=3, fontsize=7, columnspacing=0.8, handlelength=1.5)
    panel(ax, 'bcde'[j], x=-0.24, y=1.02)
fig.savefig('figs_cep/fig6_tools.pdf'); fig.savefig('figs_cep/fig6_tools.png', dpi=200)
