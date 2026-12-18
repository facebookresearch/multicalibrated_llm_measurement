Unshrink is not close to 1: 1.1158518925450536. This may create a problem with the multicalibration of the model.
Unshrink is not close to 1: 1.1027273514039109. This may create a problem with the multicalibration of the model.
Unshrink is not close to 1: 1.1070066271994219. This may create a problem with the multicalibration of the model.
Unshrink is not close to 1: 1.1113178881607384. This may create a problem with the multicalibration of the model.
Unshrink is not close to 1: 1.1068151518475347. This may create a problem with the multicalibration of the model.
Unshrink is not close to 1: 1.1072458615905012. This may create a problem with the multicalibration of the model.
Unshrink is not close to 1: 1.149935132742855. This may create a problem with the multicalibration of the model.
Unshrink is not close to 1: 1.1441466544355523. This may create a problem with the multicalibration of the model.
Unshrink is not close to 1: 1.1486743011041916. This may create a problem with the multicalibration of the model.
Unshrink is not close to 1: 1.1525486075238085. This may create a problem with the multicalibration of the model.
Unshrink is not close to 1: 1.1427186367591986. This may create a problem with the multicalibration of the model.
Unshrink is not close to 1: 1.1459431217255844. This may create a problem with the multicalibration of the model.
Loading data...
  Cal: 13,399 | Test: 6,600 | OOD Spain: 4,999 | OOD Belgium: 5,000
Fitting MCGrad / isotonic / baselines...
Building document-term matrix for ReadMe...
  Vocabulary size: 3000
Computing prevalence estimates (incl. ReadMe)...
ReadMe sensitivity sweep over subset size...

==============================================================================================================
PREVALENCE ESTIMATION BIAS (percentage points): ReadMe vs existing methods
==============================================================================================================
                          Scenario Region  True    CC   RG   IPW  Iso MC_binary MC_scores  SLD ReadMe
          Baseline (balanced test) within  8.1%  +9.6 -0.2  +0.1 +0.1      -0.3      +0.2 +0.3   +2.5
Country shift (overweight Belgium) within  8.9%  +9.3 -0.3  -0.5 +0.1      -0.8      -0.4 +0.8  +61.4
 Doc-type shift (overweight bills) within  6.8% +11.2 +1.4  -0.3 +0.5      -0.4      +0.1 -0.0   +8.7
        Spain media (OOD doc type)    OOD 19.5% +13.1 +7.0 -11.9 -5.8      -4.3      -8.0 +0.4  +10.7
         Belgium TV (OOD doc type)    OOD 11.1% +11.8 +3.3  -2.3 +2.3      -1.3      +1.4 +5.4  +18.5

ReadMe per-run std (Monte Carlo over feature subsets):
  Baseline (balanced test)               est= 10.7%  run-std=12.6pp
  Country shift (overweight Belgium)     est= 70.3%  run-std=44.0pp
  Doc-type shift (overweight bills)      est= 15.5%  run-std=33.8pp
  Spain media (OOD doc type)             est= 30.2%  run-std=44.6pp
  Belgium TV (OOD doc type)              est= 29.6%  run-std=44.4pp

ReadMe sensitivity to subset size (bias pp):
 n_feat  Baseline (balanced test)  Country shift (overweight Belgium)  Doc-type shift (overweight bills)  Spain media (OOD doc type)  Belgium TV (OOD doc type)
      8                       3.8                                54.4                               14.9                        12.9                       20.9
     12                       1.9                                59.0                               11.1                         9.5                       18.4
     15                       0.6                                60.7                                7.1                         9.1                       18.4
     20                       0.6                                68.1                                4.5                         3.2                       14.4
     25                       1.4                                72.2                                1.5                         3.0                       13.6

Feature-density diagnostic (mean active binary features per document):
                               set  mean_active_features  median_text_len
                       CALIBRATION                  36.0            163.0
          Baseline (balanced test)                  35.6            161.0
Country shift (overweight Belgium)                  73.3            784.0
 Doc-type shift (overweight bills)                  23.8            143.0
        Spain media (OOD doc type)                   4.5             69.0
         Belgium TV (OOD doc type)                  14.1            143.0

Saved: readme_baseline_estimates.csv, readme_baseline_bias.csv, readme_baseline_sensitivity.csv, readme_baseline_density.csv in cap_analysis/data
Done.
