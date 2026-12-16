"""CEP version: one compact main-results table (periodic inspections) -> tables/tab_main_cep.tex"""
import numpy as np
import make_tables_v7 as T
DS = [('PHM', 'PHM2010'), ('NUAA', 'NUAA'), ('MILL', 'NASA milling'), ('MATWI', 'MATWI$^\\ast$')]
MS = [('DE', 'DE'), ('DE+', 'DE+'), ('DE+CP', 'DE+CP'), ('QR+', 'QR+'), ('CQR+', 'CQR+'), ('WienerC', 'Wiener-C'), ('WienerARCP', 'Wiener-AR'),
      ('PFC', 'PF-C'), ('EKFCP', 'EKF'), ('UKFCP', 'UKF'), ('AEKFCP', 'Adaptive KF'), ('MCprior', 'Law'), ('OursCP', 'Framework alone'), ('StackCP', r'\textbf{Proposed}')]
C = [('nMAE', 1, 'min'), ('MAElate', 0, 'min'), ('PICP', 1, None), ('NIS', 0, 'min')]
R = {(ds, m): T.agg(ds, 'insp', m)[0] for ds, _ in DS for m, _ in MS}
def fmt(v, d):
    if not np.isfinite(v): return '--'
    return f'{v:.0f}' if (d == 0 or abs(v) >= 1000) else f'{v:.{d}f}'
best = {}
for ds, _ in DS:
    for c, d, how in C:
        if how: best[(ds, c)] = min(float(fmt(R[(ds, m)][c], d)) for m, _ in MS)
L = [r'\begin{table*}[!tbp]', r'\centering',
     r'\caption{RUL prediction with periodic inspections (every 200, 300, 600 and 160 s for PHM2010, NUAA, NASA milling and MATWI), averaged over test tools: $n$MAE and NIS in \%, late-life MAE in s, coverage of the nominal 90\% interval (PICP) in \%. Bold: best per dataset and column (PICP excluded). $^\ast$Held out from development and evaluated under a published protocol. DE+, QR+: deep regressors with the mounting wear and the inspections as inputs; DE+CP, CQR+: the same with the two-layer conformal step; Wiener-C, PF-C: condition-dependent priors; Wiener-AR: Wiener hybrid with the AR(1) bias state; EKF, UKF, Adaptive KF: Gaussian filters on the proposed state model (Section~\ref{sec:baselines}), all with the conformal step; Framework alone: unstacked. RMSE, $\alpha$--$\lambda$ accuracy, interval widths, raw intervals and the remaining baselines (Pop, MCD, QR, CQR, LinEx, Wiener, Wiener-Net, PF, PF-Net, stacking control) are given in Supplementary Tables~\ref{tab:main_insp_a} and~\ref{tab:main_insp_b}.}',
     r'\label{tab:main}', r'\scriptsize\setlength{\tabcolsep}{2.6pt}', r'\begin{tabular}{l' + 'rrrr' * 4 + '}', r'\toprule',
     ' & ' + ' & '.join(r'\multicolumn{4}{c}{' + n + '}' for _, n in DS) + r'\\',
     ''.join(r'\cmidrule(lr){%d-%d}' % (2 + 4 * i, 5 + 4 * i) for i in range(4)),
     'Method' + r' & $n$MAE & MAE$_{\rm late}$ & PICP & NIS' * 4 + r'\\', r'\midrule']
for m, nm in MS:
    row = [nm]
    for ds, _ in DS:
        for c, d, how in C:
            s = fmt(R[(ds, m)][c], d)
            if how and s != '--' and abs(float(s) - best[(ds, c)]) < 1e-9: s = r'\textbf{' + s + '}'
            row.append(s)
    L.append(' & '.join(row) + r'\\')
    if m == 'MCprior': L.append(r'\midrule')
L += [r'\bottomrule', r'\end{tabular}', r'\end{table*}']
open('tables/tab_main_cep.tex', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L[9:-3]))
