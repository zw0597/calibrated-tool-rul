"""CEP: compact dataset table and merged decision/cost table."""
import pickle, numpy as np
from lib import D, tags, tfail, TH
from pipeline import emask, INSP
# --- dataset summary
info = {'PHM': ('PHM2010', 'ball-nose, HRC52 steel', '1', '7 (F, vib., AE) @ 25 Hz'),
        'NUAA': ('NUAA', 'end mill, Ti-6Al-4V', '9', '8 (F, M, vib., power) @ 15 Hz'),
        'MILL': ('NASA milling', 'face mill, cast iron/steel', '8', '6 (current, vib., AE) @ 25 Hz'),
        'MATWI': ('MATWI$^\\ast$', 'end mill, CK45/AISI 304', '10', '5 (F, vib., AE) @ 25 Hz')}
L = [r'\begin{table}[!tbp]', r'\centering',
     r'\caption{Run-to-failure datasets. Conds.: distinct cutting conditions; $V^\ast$: wear limit; $T$: time to $V^\ast$ (range over tools); $K^{\rm ev}$: evaluation windows; $\Delta$: inspection interval. $^\ast$Held out. Per-tool conditions, mounting wear and lives are listed in Supplementary Table~\ref{tab:data}.}',
     r'\label{tab:datasum}', r'\scriptsize\setlength{\tabcolsep}{2.2pt}', r'\begin{tabular}{lcccccc}', r'\toprule',
     r'Dataset & Tools & Conds. & $V^\ast$ ($\mu$m) & $T$ (s) & $K^{\rm ev}$ & $\Delta$ (s)\\', r'\midrule']
for ds in ['PHM', 'NUAA', 'MILL', 'MATWI']:
    T = tags(ds); lives = [tfail(t) for t in T]; ke = sum(int(emask(t).sum()) for t in T)
    L.append(f"{info[ds][0]} & {len(T)} & {info[ds][2]} & {TH[ds]*1000:.0f} & {min(lives):.0f}--{max(lives):.0f} & {ke} & {INSP[ds]:.0f}\\\\")
L += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
open('tables/tab_datasum.tex', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L[-8:-3]))
# --- merged decision + cost
R = pickle.load(open('out/v7_decision.pkl', 'rb')); C = pickle.load(open('out/v7_costrate.pkl', 'rb'))
MS = [('Pop', 'Pop (time-based)'), ('DE', 'DE'), ('DE+', 'DE+'), ('DE+CP', 'DE+CP'), ('CQR+', 'CQR+'), ('WienerC', 'Wiener-C'), ('MCprior', 'Law'), ('OursCP', 'Framework alone'), ('StackCP', r'\textbf{Proposed}')]
leads = (0.025, 0.05, 0.10, 0.15, 0.20, 0.30)
L = [r'\begin{table}[!tbp]', r'\centering',
     r'\caption{Replacement at the first window at which the lower 90\% bound falls below a lead time $L$ (fraction of the mean training life), 40 tools, periodic inspections: failures, mean wasted life (\% of tool life) and long-run cost rate relative to ideal replacement (failure cost $r=10$; best over $L$ chosen in hindsight). All methods and $r=20$: Supplementary Tables~\ref{tab:decision_full} and~\ref{tab:cost}.}',
     r'\label{tab:decision}', r'\scriptsize\setlength{\tabcolsep}{2.4pt}', r'\begin{tabular}{lccccccc}', r'\toprule',
     r' & \multicolumn{2}{c}{$L=5\%$} & \multicolumn{2}{c}{$L=10\%$} & \multicolumn{3}{c}{cost rate, $r=10$}\\', r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-8}',
     r'Method & fail. & waste & fail. & waste & $L$=5\% & $L$=10\% & best\\', r'\midrule']
for m, nm in MS:
    row = [nm]
    for l in (0.05, 0.10):
        per = R[(l, m)]; row += [str(int(sum(p['fail'] for p in per))), f"{np.mean([p['waste'] for p in per]):.1f}"]
    v = {l: C[m][(l, 10)] for l in leads}
    row += [f'{v[0.05]:.2f}', f'{v[0.10]:.2f}', f'{min(v.values()):.2f}']
    L.append(' & '.join(row) + r'\\')
L += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
open('tables/tab_decision_cep.tex', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L[-12:-3]))
