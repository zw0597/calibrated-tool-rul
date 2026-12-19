"""Table for the JIM backbone study (from jim_backbone/arch_eval_{PHM,NUAA}.pkl)."""
import os, pickle, numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NAME = {'cnn': '1D-CNN (paper)', 'lstm': 'BiLSTM', 'tf': 'Transformer'}
rows = []; summ = {}
for ds, lab in [('PHM', 'PHM2010'), ('NUAA', 'NUAA')]:
    O = pickle.load(open(f'jim_backbone/arch_eval_{ds}.pkl', 'rb'))
    for i, tr in enumerate(['cnn', 'lstm', 'tf']):
        r = O[tr]; f = lambda part, k: np.mean([p[part][k] for p in r['per']])
        pr = {q: np.mean([p[q] for p in r['params']]) for q in ('kappa', 'psi', 'phi')}
        v = dict(kappa=pr['kappa'], psi=pr['psi'], phi=pr['phi'], nMAE=f('cp', 'nMAE'), PICP=f('cp', 'PICP'), NWS=f('cp', 'NIS'),
                 rawP=f('raw', 'PICP'), rawN=f('raw', 'NIS'), indP=f('indep', 'PICP'), indN=f('indep', 'NIS'))
        summ[(ds, tr)] = v
        rows.append((lab if i == 0 else '', NAME[tr], v))
L = [r"\begin{table*}[!t]", r"\centering",
     r"\caption{Framework with three AI backbones for the wear-increment soft sensor (PHM2010: 3 tools, NUAA: 9 tools; periodic inspections; framework alone, $\omega_{\rm S}=1$). Error model identified from the nested held-out residuals (mean over outer folds); nMAE, coverage (PICP) and interval score (NWS) after the two-layer conformal step; raw intervals with the persistent-bias model and with independent errors (no bias states). RUL evidence, wear law and all settings unchanged.}",
     r"\label{tab:backbone}", r"\footnotesize\setlength{\tabcolsep}{4pt}",
     r"\begin{tabular}{@{}llccccccccc@{}}", r"\toprule",
     r" & & \multicolumn{3}{c}{Error model} & \multicolumn{3}{c}{Calibrated} & \multicolumn{2}{c}{Raw, persistent bias} & Raw, indep.\\",
     r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}\cmidrule(l){11-11}",
     r"Dataset & Soft-sensor backbone & $\kappa_I$ & $\psi_I$ & $\phi_I$ & $n$MAE (\%) & PICP (\%) & NWS & PICP (\%) & NWS & PICP (\%) / NWS\\", r"\midrule"]
for lab, nm, v in rows:
    if lab == 'NUAA': L.append(r"\addlinespace")
    L.append(f"{lab} & {nm} & {v['kappa']:.1f} & {v['psi']:.2f} & {v['phi']:.3f} & {v['nMAE']:.1f} & {v['PICP']:.1f} & {v['NWS']:.0f} & {v['rawP']:.1f} & {v['rawN']:.0f} & {v['indP']:.1f} / {v['indN']:.0f}\\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
open('jim_backbone/tab_backbone.tex', 'w').write('\n'.join(L) + '\n')
pickle.dump(summ, open('jim_backbone/backbone_summary.pkl', 'wb'))
for k, v in summ.items(): print(k, {a: round(float(b), 3) for a, b in v.items()})
