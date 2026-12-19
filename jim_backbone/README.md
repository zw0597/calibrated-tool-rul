# Backbone study (BiLSTM and Transformer soft sensors)

The framework is run with the wear-increment soft sensor implemented as the paper's 1D-CNN, a BiLSTM or a Transformer
(the alternative trunks of the architecture study, `out/nets_{PHM,NUAA}_arch.pkl`), with the RUL evidence, wear law and
all settings unchanged (PHM2010 and NUAA, periodic inspections, framework alone, two-layer conformal step).

1. `train_arch_inner.py PHM|NUAA` trains the inner leave-one-tool-out networks of both trunks (two members) → `out/nets_{ds}_archinner.pkl`.
2. `eval_arch.py PHM|NUAA` identifies the error model, runs the framework and its conformal step, and the independent-error variant → `arch_eval_{ds}.pkl`.
3. `make_tab_backbone.py` writes `tab_backbone.tex`.

Run from the repository root with the environment of `requirements.txt`; the scripts use the repository's own modules.
