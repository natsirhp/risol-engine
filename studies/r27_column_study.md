# R27 study: an oil through a simple distillation column

**Oil:** SimData `components/assay/fixtures/synthetic_tbp.csv` (TBP 27-527 C, SG 0.85), cut by the SimData rule into equal-volume pseudo-components; MW Riazi-Daubert, Tc/Pc Lee-Kesler (Twu in set A), omega and ideal-gas Cp Kesler-Lee, Rackett Z from omega. 100 mol/s, 2.0 bar.
**Column (base):** 20 stages, feed stage 10, total condenser 1.5 bar, 700 Pa/stage, reboiler, Peng-Robinson. Specs: distillate 40 % of feed (molar), reflux ratio 3. Feed 420 K (147 C).
**Measures:** cut point = NBP where a cut splits 50/50 between products; 5-95 gap = bottoms 5 % point minus distillate 95 % point (product boiling curves rebuilt from each product's cut mix, liquid-volume basis). Positive gap = clean split; negative = overlap.

## Base case checks (16 cuts)

| Check | Result | Pass |
|---|---|---|
| Converged | yes, 8.1 s | yes |
| Material balance error | 2.3e-16 | yes (< 1e-6) |
| Energy balance error | 1.2e-08 | yes (< 1e-3) |
| Temperature profile | 78.6 C top -> 198.1 C bottom, rising every stage | yes |
| Products | distillate MW 75.5, bottoms MW 184.7; duties 5.10 / 5.40 MW | - |

Stage profile (16 cuts):

| Stage | T C | L mol/s | V mol/s |
|---|---|---|---|
| 1 | 78.6 | 160.0 | 0.0 |
| 2 | 98.3 | 114.6 | 160.0 |
| 3 | 110.3 | 113.5 | 154.6 |
| 4 | 116.5 | 112.9 | 153.5 |
| 5 | 120.0 | 112.3 | 152.9 |
| 6 | 122.3 | 111.8 | 152.3 |
| 7 | 124.0 | 111.1 | 151.8 |
| 8 | 125.7 | 109.6 | 151.1 |
| 9 | 128.2 | 102.3 | 149.6 |
| 10 | 139.3 | 174.6 | 142.3 |
| 11 | 145.8 | 180.5 | 114.6 |
| 12 | 148.7 | 182.9 | 120.5 |
| 13 | 150.4 | 184.0 | 122.9 |
| 14 | 151.8 | 184.5 | 124.0 |
| 15 | 153.2 | 184.8 | 124.5 |
| 16 | 155.0 | 184.7 | 124.8 |
| 17 | 157.8 | 184.0 | 124.7 |
| 18 | 162.3 | 181.5 | 124.0 |
| 19 | 171.2 | 169.5 | 121.5 |
| 20 | 198.1 | 60.0 | 109.5 |

## A - Tc/Pc method (16 cuts)

| Case | T top C | T bottom C | Qcond MW | Qreb MW | MW dist. | MW bott. | Cut point C | Dist. 95 % C | Bott. 5 % C | 5-95 gap C |
|---|---|---|---|---|---|---|---|---|---|---|
| Lee-Kesler | 78.6 | 198.1 | 5.10 | 5.40 | 75.5 | 184.7 | 117.8 | 124.6 | 129.2 | 4.7 |
| Twu | 78.4 | 199.5 | 5.04 | 5.39 | 75.5 | 184.7 | 117.8 | 124.6 | 129.2 | 4.7 |

Twu gives Tc 4-10 K higher and Pc up to 8 % higher for the heavy cuts. Effect on this column is small: condenser duty 1.2 % lower, bottom temperature +1.5 C; same products.

## B - number of cuts (D 40 %, RR 3)

| Case | T top C | T bottom C | Qcond MW | Qreb MW | MW dist. | MW bott. | Cut point C | Dist. 95 % C | Bott. 5 % C | 5-95 gap C |
|---|---|---|---|---|---|---|---|---|---|---|
| 8 cuts (2.7 s) | 84.8 | 196.5 | 5.06 | 5.39 | 76.9 | 184.9 | 123.3 | 141.1 | 121.9 | -19.2 |
| 16 cuts (6.8 s) | 78.6 | 198.1 | 5.10 | 5.40 | 75.5 | 184.7 | 117.8 | 124.6 | 129.2 | 4.7 |
| 24 cuts (13.3 s) | 77.2 | 198.5 | 5.09 | 5.38 | 75.0 | 184.7 | 118.0 | 119.5 | 130.9 | 11.4 |
| 32 cuts (107.6 s) | 76.8 | 198.3 | 5.10 | 5.37 | 74.9 | 184.7 | 119.1 | 117.9 | 131.1 | 13.2 |
| 48 cuts (453.7 s) | 76.5 | 198.2 | 5.10 | 5.37 | 74.9 | 184.6 | 118.2 | 117.0 | 131.2 | 14.2 |

Cut point and duties settle by 16 cuts (within 1.3 C and 1 %). The 5-95 gap needs at least 32 cuts: with wide cuts nearly every cut lands whole in one product, so the product ends are steps of the cut width, not the column's separation. Run time grows quickly (48 cuts ~ 7.5 min).

## C - distillate rate x reflux (16 cuts)

| Case | T top C | T bottom C | Qcond MW | Qreb MW | MW dist. | MW bott. | Cut point C | Dist. 95 % C | Bott. 5 % C | 5-95 gap C |
|---|---|---|---|---|---|---|---|---|---|---|
| D 25 %, RR 1.5 | 67.2 | 164.3 | 1.83 | 1.43 | 67.7 | 165.4 | 87.5 | 102.8 | 100.5 | -2.4 |
| D 25 %, RR 3.0 | 66.5 | 166.7 | 2.88 | 2.55 | 66.8 | 165.7 | 87.9 | 95.9 | 102.0 | 6.0 |
| D 25 %, RR 5.0 | 66.5 | 166.9 | 4.31 | 3.99 | 66.7 | 165.8 | 87.9 | 95.6 | 102.1 | 6.5 |
| D 40 %, RR 1.5 | 78.6 | 198.0 | 3.19 | 3.48 | 75.5 | 184.6 | 117.9 | 124.9 | 129.2 | 4.3 |
| D 40 %, RR 3.0 | 78.6 | 198.1 | 5.10 | 5.40 | 75.5 | 184.7 | 117.8 | 124.6 | 129.2 | 4.7 |
| D 40 %, RR 5.0 | 78.6 | 198.1 | 7.66 | 7.95 | 75.5 | 184.7 | 117.8 | 124.5 | 129.3 | 4.8 |
| D 60 %, RR 1.5 | 92.0 | 249.3 | 5.70 | 6.70 | 88.4 | 219.9 | 169.5 | 168.5 | 178.5 | 10.0 |
| D 60 %, RR 3.0 | 92.0 | 249.4 | 9.11 | 10.11 | 88.4 | 219.9 | 169.5 | 168.3 | 178.7 | 10.4 |
| D 60 %, RR 5.0 | 92.0 | 249.4 | 13.66 | 14.67 | 88.4 | 219.9 | 169.5 | 168.3 | 178.7 | 10.5 |

Cut point follows the distillate rate (88 / 118 / 170 C for 25 / 40 / 60 %); duties scale with reflux.

## C at 32 cuts - reflux effect on separation (D 40 %)

| Case | T top C | T bottom C | Qcond MW | Qreb MW | MW dist. | MW bott. | Cut point C | Dist. 95 % C | Bott. 5 % C | 5-95 gap C |
|---|---|---|---|---|---|---|---|---|---|---|
| RR 1.5 | 76.8 | 198.0 | 3.19 | 3.46 | 75.0 | 184.6 | 119.0 | 119.1 | 131.0 | 11.9 |
| RR 3.0 | 76.8 | 198.3 | 5.10 | 5.37 | 74.9 | 184.7 | 119.1 | 117.9 | 131.1 | 13.2 |
| RR 5.0 | 76.7 | 198.3 | 7.64 | 7.92 | 74.9 | 184.7 | 119.1 | 117.7 | 131.2 | 13.5 |

With cuts fine enough to resolve it, more reflux widens the gap, with diminishing return above RR 3.

## D - feed temperature (D 40 %, 16 cuts, lowest reflux tried first)

| Case | T top C | T bottom C | Qcond MW | Qreb MW | MW dist. | MW bott. | Cut point C | Dist. 95 % C | Bott. 5 % C | 5-95 gap C |
|---|---|---|---|---|---|---|---|---|---|---|
| 420 K, RR 1.5 | 78.6 | 198.0 | 3.19 | 3.48 | 75.5 | 184.6 | 117.9 | 124.9 | 129.2 | 4.3 |
| 450 K, RR 1.5 | 78.7 | 197.0 | 3.21 | 1.77 | 75.7 | 184.5 | 120.0 | 127.6 | 128.7 | 1.1 |
| 480 K, RR 1.5 | not solved |  |  |  |  |  |  |  |  |  |
| 480 K, RR 2.0 | 79.3 | 192.3 | 3.91 | 0.71 | 76.6 | 183.9 | 125.3 | 132.7 | 127.2 | -5.5 |

A hotter feed moves heat from the reboiler to the feed (reboiler 3.48 -> 1.77 -> 0.71 MW) but lifts heavy material into the top: at 480 K the products overlap. 480 K with RR 1.5 has no physical solution; the engine says why: B2: no physical flow profile exists for these specifications (negative flows): the vapour below the feed would be negative (-11.6 mol/s) - the feed brings more vapour and heat than the vapour this reflux and distillate need

## E - number of stages (D 40 %, RR 3, feed in the middle, 16 cuts)

| Case | T top C | T bottom C | Qcond MW | Qreb MW | MW dist. | MW bott. | Cut point C | Dist. 95 % C | Bott. 5 % C | 5-95 gap C |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 stages | 78.6 | 195.2 | 5.12 | 5.34 | 75.6 | 184.6 | 118.2 | 126.9 | 128.8 | 1.9 |
| 20 stages | 78.6 | 198.1 | 5.10 | 5.40 | 75.5 | 184.7 | 117.8 | 124.6 | 129.2 | 4.7 |
| 30 stages | 78.6 | 200.2 | 5.10 | 5.46 | 75.5 | 184.7 | 117.8 | 124.4 | 129.3 | 4.8 |



## E at 32 cuts

| Case | T top C | T bottom C | Qcond MW | Qreb MW | MW dist. | MW bott. | Cut point C | Dist. 95 % C | Bott. 5 % C | 5-95 gap C |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 stages | 76.9 | 195.0 | 5.13 | 5.31 | 75.2 | 184.5 | 118.9 | 121.6 | 130.5 | 8.9 |
| 20 stages | 76.8 | 198.3 | 5.10 | 5.37 | 74.9 | 184.7 | 119.1 | 117.9 | 131.1 | 13.2 |
| 30 stages | 76.7 | 200.6 | 5.09 | 5.43 | 74.9 | 184.7 | 119.2 | 117.2 | 131.2 | 14.1 |

More stages widen the gap; little gain past 20 stages at RR 3.

## F - a D86 distillate (SimData worked example, 0-95 %), 16 cuts, SG 0.80, feed 330 K, D 50 %, RR 3

| Case | T top C | T bottom C | Qcond MW | Qreb MW | MW dist. | MW bott. | Cut point C | Dist. 95 % C | Bott. 5 % C | 5-95 gap C |
|---|---|---|---|---|---|---|---|---|---|---|
| D86 converted to TBP | 51.8 | 134.4 | 5.58 | 6.48 | 64.3 | 112.6 | 79.9 | 79.6 | 82.8 | 3.3 |
| D86 numbers typed as TBP | 72.8 | 138.1 | 5.82 | 6.92 | 73.1 | 112.6 | 88.0 | 88.7 | 90.7 | 1.9 |

Typing D86 numbers as if they were TBP shifts the cut point by +8.1 C and the top temperature by +21.0 C - the conversion matters. (The example stops at 95 %, so the last cut takes the 95 % temperature.)

## Not covered

Side draws, pumparounds, steam stripping (crude main column); a real assay; tray efficiency. Pseudo-component properties are correlation estimates (screening).