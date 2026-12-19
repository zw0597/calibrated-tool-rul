# Frozen evaluation protocol: Denkena et al. (2023) multi-machine milling data

Written on 19 December 2026, before any file of the dataset had been opened. At the time of writing only the public file
listing of Mendeley Data (file names, which encode machine, tool, run, cumulated contact time and VB, and file sizes, for the
first 1000 of 6418 files) and the data paper had been read.

Data: B. Denkena, H. Klemme, T. H. Stiehl, "Multivariate time series data of milling processes with varying tool wear and
machine tools", Data in Brief 50 (2023); Mendeley Data, V3, doi:10.17632/zpxs87bjt8.3, CC BY 4.0.
Nine solid-carbide end mills (T1–T9) run from new to VB ≈ 150 µm in 3-axis shoulder milling of cast iron on three different
five-axis machining centres (M1: DMG Mori Milltap 700, Sinumerik 840D sl; M2: HSC 30 linear, Sinumerik 840D sl;
M3: HSC 55 linear, Heidenhain iTNC 530), three tools per machine, identical NC code and cutting parameters.

## 1. Purpose

A held-out test of the method (i) with machine-internal controller signals only, (ii) across three different machine tools,
and (iii) with the real microscope measurements of flank wear as inspections instead of inspections simulated from recorded
wear.

## 2. What is frozen

The method, the network architecture and training settings, the ensemble sizes, the hypothesis bank, all clipping ranges and
floors, T0, the discrepancy and offset estimators, the first-passage Monte Carlo settings, the two-layer conformal step, the
stacking rule with DE+ and all metrics are those of the release used for the paper (v1.6.0 plus the backbone study, commit
d9b6fa8), with the settings of NASA milling and MATWI (per-run evaluation windows, one reference run, two-member inner
ensembles). The interval score (NWS) of the proposed (stacked, calibrated) method is the primary endpoint; nMAE and late-life
MAE are secondary. No setting is changed after the first result on these data is seen; any deviation is reported as such.

## 3. Dataset-specific choices (fixed by rules, not by results)

1. **Signals**: machine-controller signals only (spindle torque, feed-drive torque or force in X and Y, position-control
   deviation in X and Y; 500 Hz as provided). The dynamometer forces are not used. Each run is reduced to RMS envelopes over
   blocks of 20 samples (25 Hz, as for the other datasets) after removing the run median of each channel.
2. **Windows**: L = 100 frames; one test window per run at the centre of the run; training windows with stride 100 frames.
3. **Time axis**: the cumulated tool contact time C given with each run.
4. **Wear labels and inspections**: the VB value of each run as provided (measured or linearly interpolated). Runs at which VB
   was actually measured are identified as the breakpoints of the piecewise-linear VB(C) curve of each tool (and its first run);
   their VB values are the inspections, with the noise level SIG_I = 5 µm used for all datasets (the reported measurement
   uncertainty is about 5 µm). No simulated inspections are used.
5. **Wear limit**: the largest multiple of 10 µm that exceeds the largest first-run VB and does not exceed the smallest final VB
   over the usable tools; a tool whose first available VB already reaches this value is excluded.
6. **Cutting condition**: identical for all tools; the condition vector is constant, so the pooled prior applies (as for
   PHM2010). The machine is not used as a covariate.
7. **Protocol**: leave-one-tool-out with nested inner splits over all usable tools of the three machines.

## 4. What will be reported

All results are reported whatever they are, with the same tables and tests as for the other datasets, including any baseline
that outperforms the method.

## 5. Amendment 1 (19 December 2026, after reading the file index and one run file, before any network was trained or any result computed)

1. **Time unit.** The attribute of `cumulated_tool_contact_time` says `min`, but the values grow by about 4.4 per run of 4.4 s
   (the length of each controller record); the values are used as seconds.
2. **Measured runs (§3.4).** The VB labels are rounded to 1 µm and the contact times to 1 s, so the breakpoints of the
   piecewise-linear VB(C) curve are identified as the knots of the minimal piecewise-linear interpolation of the labels with an
   error bound of 1 µm (greedy fit anchored at each knot, starting at the first run). This gives 9–15 measured runs per tool,
   one per 40–60 runs, consistent with the data paper (one measurement per about 40 runs). The tolerance was chosen from the
   rounding of the labels and this consistency check only; no model output was involved.
3. **Wear limit (§3.5).** First available VB: 3 µm (eight tools) and 34 µm (T8, whose early runs were removed by the data
   providers); smallest final VB: 145 µm (T2). Hence **V\* = 140 µm**, with all nine tools usable.
4. **Code changes.** `lib.TH['DENK']=0.14`; `pipeline.INSP['DENK']='real'` and `mc.make_insp` returns the measured runs
   (`D[t]['insp_real']`) without added noise when the interval is `'real'`. Nothing else.
