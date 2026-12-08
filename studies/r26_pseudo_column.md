# R26 study: assay pseudo-components in a column

Feed: 100 mol/s of the 8 cuts of SimData `components\assay\fixtures\synthetic_tbp_pseudo_8cuts.csv` (TBP 300-800 K, SG 0.85; MW/Tc/Pc/omega from the sourced correlations), 420 K (21 % vapour) unless stated, 2.0 bar.
Column: 20 stages, feed stage 10, total condenser at 1.5 bar, 700 Pa per stage, reboiler, Peng-Robinson. Specs: distillate rate and reflux ratio.

| Case | Converged | T top / bottom (C) | Qcond / Qreb (MW) | Distillate MW | Bottoms MW | 50 % split at NBP (C) |
|---|---|---|---|---|---|---|
| A  D=40 %, RR 1.5 | yes | 84.8 / 196.5 | -3.23 / 3.47 | 76.9 | 184.9 | 123 |
| B  D=40 %, RR 4.0 (sharper) | yes | 84.8 / 196.5 | -6.46 / 6.70 | 76.9 | 184.9 | 123 |
| C  D=60 %, RR 2.0 (higher cut point) | yes | 97.5 / 251.3 | -6.97 / 7.95 | 89.0 | 220.7 | 170 |
| D  D=25 %, RR 2.0 (lower cut point) | yes | 73.6 / 167.5 | -2.11 / 1.73 | 67.9 | 166.3 | 85 |
| E  D=25 %, RR 2.0, feed 450 K (46 % vapour) | NO | - | - | - | - | - |

### A  D=40 %, RR 1.5

| Cut | NBP (C) | Feed x | Distillate x | Bottoms x | to distillate |
|---|---|---|---|---|---|
| syn_pc01 | 61 | 0.2610 | 0.6525 | 0.0000 | 100.0 % |
| syn_pc02 | 110 | 0.1885 | 0.3474 | 0.0826 | 73.7 % |
| syn_pc03 | 151 | 0.1486 | 0.0001 | 0.2477 | 0.0 % |
| syn_pc04 | 188 | 0.1215 | 0.0000 | 0.2025 | 0.0 % |
| syn_pc05 | 232 | 0.0979 | 0.0000 | 0.1632 | 0.0 % |
| syn_pc06 | 282 | 0.0782 | 0.0000 | 0.1304 | 0.0 % |
| syn_pc07 | 343 | 0.0610 | 0.0000 | 0.1017 | 0.0 % |
| syn_pc08 | 439 | 0.0432 | 0.0000 | 0.0720 | 0.0 % |

### B  D=40 %, RR 4.0 (sharper)

| Cut | NBP (C) | Feed x | Distillate x | Bottoms x | to distillate |
|---|---|---|---|---|---|
| syn_pc01 | 61 | 0.2610 | 0.6525 | 0.0000 | 100.0 % |
| syn_pc02 | 110 | 0.1885 | 0.3474 | 0.0825 | 73.7 % |
| syn_pc03 | 151 | 0.1486 | 0.0000 | 0.2477 | 0.0 % |
| syn_pc04 | 188 | 0.1215 | 0.0000 | 0.2025 | 0.0 % |
| syn_pc05 | 232 | 0.0979 | 0.0000 | 0.1632 | 0.0 % |
| syn_pc06 | 282 | 0.0782 | 0.0000 | 0.1304 | 0.0 % |
| syn_pc07 | 343 | 0.0610 | 0.0000 | 0.1017 | 0.0 % |
| syn_pc08 | 439 | 0.0432 | 0.0000 | 0.0720 | 0.0 % |

### C  D=60 %, RR 2.0 (higher cut point)

| Cut | NBP (C) | Feed x | Distillate x | Bottoms x | to distillate |
|---|---|---|---|---|---|
| syn_pc01 | 61 | 0.2610 | 0.4350 | 0.0000 | 100.0 % |
| syn_pc02 | 110 | 0.1885 | 0.3142 | 0.0000 | 100.0 % |
| syn_pc03 | 151 | 0.1486 | 0.2477 | 0.0001 | 100.0 % |
| syn_pc04 | 188 | 0.1215 | 0.0032 | 0.2990 | 1.6 % |
| syn_pc05 | 232 | 0.0979 | 0.0000 | 0.2448 | 0.0 % |
| syn_pc06 | 282 | 0.0782 | 0.0000 | 0.1956 | 0.0 % |
| syn_pc07 | 343 | 0.0610 | 0.0000 | 0.1525 | 0.0 % |
| syn_pc08 | 439 | 0.0432 | 0.0000 | 0.1080 | 0.0 % |

### D  D=25 %, RR 2.0 (lower cut point)

| Cut | NBP (C) | Feed x | Distillate x | Bottoms x | to distillate |
|---|---|---|---|---|---|
| syn_pc01 | 61 | 0.2610 | 0.9985 | 0.0152 | 95.6 % |
| syn_pc02 | 110 | 0.1885 | 0.0015 | 0.2508 | 0.2 % |
| syn_pc03 | 151 | 0.1486 | 0.0000 | 0.1982 | 0.0 % |
| syn_pc04 | 188 | 0.1215 | 0.0000 | 0.1620 | 0.0 % |
| syn_pc05 | 232 | 0.0979 | 0.0000 | 0.1306 | 0.0 % |
| syn_pc06 | 282 | 0.0782 | 0.0000 | 0.1043 | 0.0 % |
| syn_pc07 | 343 | 0.0610 | 0.0000 | 0.0813 | 0.0 % |
| syn_pc08 | 439 | 0.0432 | 0.0000 | 0.0576 | 0.0 % |

### E  D=25 %, RR 2.0, feed 450 K (46 % vapour)

Not solved: B2: no physical flow profile exists for these specifications (negative flows); B41: not solved because an inlet stream has no results; B40: not solved because an inlet stream has no results
