"""v1.6 (CEP revision): Supplementary tables for the Kalman-type baselines and the computing cost.
  python make_tab_kf_timing.py -> tables/tab_Skf.tex, tables/tab_Stiming.tex"""
import pickle, numpy as np
import v6_analysis as V
import make_tables_v7 as T
from metrics import tool_metrics
from lib import tags
DS = [('PHM', 'PHM2010'), ('NUAA', 'NUAA'), ('MILL', 'NASA milling'), ('MATWI', 'MATWI$^\\ast$')]
MS = [('EKF', 'EKF, raw'), ('EKFCP', 'EKF'), ('UKF', 'UKF, raw'), ('UKFCP', 'UKF'), ('AEKF', 'Adaptive KF, raw'), ('AEKFCP', 'Adaptive KF'),
      ('WienerARCP', 'Wiener-AR'), ('OursCP', 'Framework alone'), ('StackCP', r'\textbf{Proposed}')]
C = [('nMAE', 1), ('MAElate', 0), ('PICP', 1), ('NIS', 0)]
def agg(ds, m):
    if m in ('OursCP', 'StackCP', 'WienerARCP'): return T.agg(ds, 'insp', m)[0]
    per = [tool_metrics(t, V.preds(ds, t, 'insp', m)) for t in tags(ds)]
    return {k: np.nanmean([q[k] for q in per]) for k in per[0]}
def fmt(v, d): return f'{v:.0f}' if (d == 0 or abs(v) >= 1000) else f'{v:.{d}f}'
L = [r'\begin{table}[!htbp]', r'\centering',
     r'\caption{Kalman-type estimators on the proposed state model (periodic inspections): extended (EKF) and unscented (UKF) Kalman filters with the AR(1) bias states, and the Sage--Husa adaptive filter without bias states; ``raw'': before the two-layer conformal step. Same evidence, priors and inspections as the proposed method; $n$MAE and NWS in \%, late-life MAE in s, PICP in \% at the nominal 90\%. $^\ast$Held out.}',
     r'\label{tab:Skf}', r'\scriptsize\setlength{\tabcolsep}{2.2pt}', r'\begin{tabular}{l' + 'rrrr' * 4 + '}', r'\toprule',
     ' & ' + ' & '.join(r'\multicolumn{4}{c}{' + n + '}' for _, n in DS) + r'\\',
     ''.join(r'\cmidrule(lr){%d-%d}' % (2 + 4 * i, 5 + 4 * i) for i in range(4)),
     'Method' + r' & $n$MAE & late & PICP & NWS' * 4 + r'\\', r'\midrule']
for m, nm in MS:
    row = [nm]
    for ds, _ in DS:
        r = agg(ds, m); row += [fmt(r[c], d) for c, d in C]
    L.append(' & '.join(row) + r'\\')
    if m == 'AEKFCP': L.append(r'\midrule')
L += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
open('tables/tab_Skf.tex', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L[10:-3]))

P = pickle.load(open('out/v7_timing_pcore.pkl', 'rb')); E = pickle.load(open('out/v7_timing_ecore.pkl', 'rb'))
L = [r'\begin{table}[!htbp]', r'\centering',
     r'\caption{Computing cost of the online step per signal window (median over the windows of the first test tool of each dataset; single thread, Python/NumPy and PyTorch). P: one performance core, E: one Arm efficiency core of an Apple M5 processor (background quality of service, which restricts the process to the efficiency cores). Networks: forward passes of the five increment, five RUL-quantile and five DE+ networks ($0.43$--$0.45\times10^6$ parameters in total, 1.8~MB in single precision); bank: the 12 (PHM2010) or 24 hypotheses of the grid-filter bank, including the RUL quantiles; stack: stacking with DE+ and the conformal adjustment. The filter state of the bank ($241\times21$ grid points, 24 hypotheses, three Gaussian states) occupies about 4~MB. The EKF, UKF and adaptive KF include the Monte Carlo RUL quantiles (4000 draws). Window period: 4--10~s on PHM2010 and NUAA, one cutting run on NASA milling and MATWI.}',
     r'\label{tab:Stiming}', r'\scriptsize\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{lrrrrrrrr}', r'\toprule',
     ' & ' + ' & '.join(r'\multicolumn{2}{c}{' + n + '}' for _, n in DS) + r'\\',
     ''.join(r'\cmidrule(lr){%d-%d}' % (2 + 2 * i, 3 + 2 * i) for i in range(4)),
     'ms per window' + ' & P & E' * 4 + r'\\', r'\midrule']
def ms(v): return '$<$0.01' if v < 0.01 else f'{v:.2f}' if v < 1 else (f'{v:.1f}' if v < 100 else f'{v:.0f}')
for key, nm in [('nets_ms', 'Networks (15)'), ('bank_ms', 'Grid-filter bank'), ('stack_ms', 'Stack + conformal'), ('total_ms', r'\textbf{Total}')]:
    row = [nm]
    for ds, _ in DS: row += [ms(P['ds'][ds][key]), ms(E['ds'][ds][key])]
    L.append(' & '.join(row) + r'\\')
L.append(r'\midrule')
for m, nm in [('EKF', 'EKF'), ('UKF', 'UKF'), ('AEKF', 'Adaptive KF')]:
    row = [nm]
    for ds, _ in DS: row += [ms(P['ds'][ds]['kf_ms'][m]), ms(E['ds'][ds]['kf_ms'][m])]
    L.append(' & '.join(row) + r'\\')
L += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
open('tables/tab_Stiming.tex', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L[10:-3]))
print('peak RSS', P['maxrss_MB'], E['maxrss_MB'])
