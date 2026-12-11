# Evaluation results summary

Generated programmatically from the checked-in result CSVs and `metrics.json` files.

HPWL columns for macros-only use **macro HPWL (rescaled)**. mPL tables use **normalized HPWL** after scheduled legalization from each placement's `metrics.json`. Lower HPWL is better. Relative % is `(method − baseline) / baseline × 100` (negative means better than baseline).

## 1. Macros-only ChipDiffusion

Checkpoints: released *Large+v2*; PEKO fine-tune (`peko.61.finetune_large.61/best.ckpt`); PEKU fine-tune (`peku.61.finetune_large.61/best.ckpt`). Skips: `ibm05` (no macros); ISPD baseline skips `bigblue2`; PEKO/PEKU also skip `bigblue4`.

### 1.1 IBM macros-only

| Circuit | Large+v2 HPWL | PEKO HPWL | PEKU HPWL | PEKO vs v2 % | PEKU vs v2 % | v2 time (s) | PEKO time (s) | PEKU time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ibm01 | 1183.6 | 1225.1 | 1238.4 | 3.50 | 4.62 | 183.6 | 180.7 | 181.1 |
| ibm02 | 2851.5 | 2622.3 | 2544.1 | -8.04 | -10.78 | 182.3 | 181.9 | 182.2 |
| ibm03 | 932.4 | 850.7 | 1372.6 | -8.76 | 47.21 | 181.7 | 179.9 | 182.4 |
| ibm04 | 2494.0 | 2432.6 | 2506.0 | -2.46 | 0.48 | 182.3 | 183.8 | 182.5 |
| ibm06 | 561.7 | 382.7 | 399.3 | -31.88 | -28.92 | 177.0 | 178.6 | 178.7 |
| ibm07 | 685.6 | 720.8 | 708.5 | 5.14 | 3.34 | 181.5 | 178.6 | 181.5 |
| ibm08 | 10861.8 | 10717.8 | 10689.5 | -1.33 | -1.59 | 185.6 | 184.9 | 185.5 |
| ibm09 | 466.7 | 497.4 | 464.5 | 6.57 | -0.48 | 182.2 | 181.0 | 180.2 |
| ibm10 | 5496.8 | 5470.7 | 5601.9 | -0.48 | 1.91 | 190.2 | 191.7 | 190.8 |
| ibm11 | 784.8 | 790.9 | 828.2 | 0.78 | 5.52 | 180.9 | 182.0 | 181.8 |
| ibm12 | 2802.9 | 2916.9 | 2818.1 | 4.07 | 0.54 | 187.6 | 187.3 | 188.0 |
| ibm13 | 1021.7 | 951.0 | 960.8 | -6.91 | -5.96 | 186.3 | 187.2 | 183.3 |
| ibm14 | 2392.0 | 2393.1 | 2391.7 | 0.04 | -0.01 | 187.9 | 190.5 | 188.6 |
| ibm15 | 873.7 | 880.3 | 908.5 | 0.75 | 3.97 | 183.1 | 184.5 | 182.8 |
| ibm16 | 6051.4 | 6127.2 | 6069.5 | 1.25 | 0.30 | 189.1 | 188.9 | 186.2 |
| ibm17 | 3201.9 | 3151.0 | 3235.1 | -1.59 | 1.04 | 191.1 | 191.7 | 190.1 |
| ibm18 | 1596.7 | 1523.8 | 1537.0 | -4.56 | -3.74 | 182.4 | 182.9 | 181.9 |

**IBM averages** (17 circuits):

| Model | Mean macro HPWL (rescaled) | vs Large+v2 % | Mean generation time (s) | Mean macro legality |
| --- | --- | --- | --- | --- |
| Large+v2 | 2603.5 | 0.00 | 184.4 | 0.9993 |
| PEKO | 2567.9 | -1.37 | 184.5 | 0.9994 |
| PEKU | 2604.3 | 0.03 | 184.0 | 0.9995 |

### 1.2 ISPD2005 macros-only

| Circuit | Large+v2 HPWL | PEKO HPWL | PEKU HPWL | PEKO vs v2 % | PEKU vs v2 % | v2 time (s) | PEKO time (s) | PEKU time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adaptec1 | 907.4 | 1004.1 | 885.2 | 10.66 | -2.44 | 191.3 | 191.2 | 190.2 |
| adaptec2 | 3856.4 | 3486.3 | 3377.3 | -9.60 | -12.42 | 194.0 | 193.5 | 191.7 |
| adaptec3 | 5525.0 | 5789.1 | 5396.7 | 4.78 | -2.32 | 191.1 | 196.4 | 194.9 |
| adaptec4 | 5733.4 | 5416.4 | 5632.7 | -5.53 | -1.76 | 226.7 | 227.8 | 226.7 |
| bigblue1 | 264.6 | 268.9 | 272.1 | 1.60 | 2.84 | 188.6 | 191.5 | 191.6 |
| bigblue3 | 3415.7 | 3300.1 | 3304.3 | -3.39 | -3.26 | 223.3 | 222.8 | 223.4 |
| bigblue4 | 12961.1 | — | — | — | — | 3339.0 | — | — |

**ISPD averages on shared circuits** (adaptec1–4, bigblue1, bigblue3):

| Model | Mean macro HPWL (rescaled) | vs Large+v2 % | Mean generation time (s) | Mean macro legality |
| --- | --- | --- | --- | --- |
| Large+v2 | 3283.8 | 0.00 | 202.5 | 0.9905 |
| PEKO | 3210.8 | -2.22 | 203.9 | 0.9908 |
| PEKU | 3144.7 | -4.23 | 203.1 | 0.9927 |

### 1.3 Macros-only takeaway

- On IBM, mean macro HPWL vs *Large+v2*: PEKO **-1.37%**, PEKU **0.03%**.
- On shared ISPD circuits, mean macro HPWL vs *Large+v2*: PEKO **-2.22%**, PEKU **-4.23%**.


## 2. mPL hierarchical placement (IBM)

All placements use a matched **1000** denoiser-call budget and scheduled legalization. Start levels: flat 512, then mPL starting at 256 / 128 / 64. Clusters for PEKO/PEKU reuse the hierarchies from the *Large+v2* timed IBM run. `ibm07` has no level-64 partition (hMetis failure), so mpl64 is missing there.

### 2.1 Large+v2 normalized HPWL

| Circuit | flat-512 HPWL | mpl256 | mpl128 | mpl64 | mpl256 vs flat % | mpl128 vs flat % | mpl64 vs flat % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ibm01 | 2560.5 | 2530.1 | 2461.3 | 2416.4 | -1.19 | -3.87 | -5.63 |
| ibm02 | 4839.3 | 4482.4 | 4652.3 | 4632.0 | -7.37 | -3.86 | -4.28 |
| ibm03 | 6081.6 | 5337.1 | 5354.8 | 5360.4 | -12.24 | -11.95 | -11.86 |
| ibm04 | 5840.5 | 5717.1 | 5883.0 | 5996.3 | -2.11 | 0.73 | 2.67 |
| ibm05 | 9921.9 | 10161.3 | 9787.3 | 9721.9 | 2.41 | -1.36 | -2.02 |
| ibm06 | 5693.4 | 5358.1 | 5490.0 | 5354.0 | -5.89 | -3.57 | -5.96 |
| ibm07 | 7462.0 | — | — | — | — | — | — |
| ibm08 | 8176.0 | 7981.3 | 7860.1 | 8361.5 | -2.38 | -3.86 | 2.27 |
| ibm09 | 7126.0 | 7129.4 | 6859.6 | 7028.4 | 0.05 | -3.74 | -1.37 |
| ibm10 | 13020.5 | 13014.1 | 12917.6 | 12667.2 | -0.05 | -0.79 | -2.71 |
| ibm11 | 9525.5 | 9322.7 | 9021.8 | 8752.7 | -2.13 | -5.29 | -8.11 |
| ibm12 | 15618.2 | 16414.6 | 15572.9 | 16381.1 | 5.10 | -0.29 | 4.88 |
| ibm13 | 10811.1 | 10682.3 | 10613.5 | 10816.4 | -1.19 | -1.83 | 0.05 |
| ibm14 | 16019.9 | 15097.1 | 15491.2 | 15354.1 | -5.76 | -3.30 | -4.16 |
| ibm15 | 18470.5 | 17142.2 | 16785.2 | 17028.3 | -7.19 | -9.12 | -7.81 |
| ibm16 | 19556.2 | 19369.1 | 18538.8 | 18989.8 | -0.96 | -5.20 | -2.90 |
| ibm17 | 24654.3 | 23139.1 | 23518.8 | 23383.1 | -6.15 | -4.61 | -5.16 |
| ibm18 | 16486.8 | 15830.0 | 16309.6 | 16425.9 | -3.98 | -1.07 | -0.37 |

### 2.2 PEKO normalized HPWL

| Circuit | flat-512 HPWL | mpl256 | mpl128 | mpl64 | mpl256 vs flat % | mpl128 vs flat % | mpl64 vs flat % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ibm01 | 3758.5 | 3704.5 | 3405.7 | 3318.0 | -1.44 | -9.39 | -11.72 |
| ibm02 | 6102.2 | 6338.0 | 5876.5 | 6214.5 | 3.86 | -3.70 | 1.84 |
| ibm03 | 7088.5 | 6528.7 | 6219.4 | 6376.6 | -7.90 | -12.26 | -10.04 |
| ibm04 | 7632.1 | 7052.3 | 6960.5 | 6819.5 | -7.60 | -8.80 | -10.65 |
| ibm05 | 11668.3 | 11889.2 | 11144.5 | 11528.5 | 1.89 | -4.49 | -1.20 |
| ibm06 | 6728.2 | 6532.3 | 6410.0 | 6489.3 | -2.91 | -4.73 | -3.55 |
| ibm07 | 9039.8 | 8500.8 | 9225.0 | — | -5.96 | 2.05 | — |
| ibm08 | 9943.3 | 9807.3 | 10112.7 | 9963.5 | -1.37 | 1.70 | 0.20 |
| ibm09 | 8779.2 | 9429.8 | 8623.8 | 8688.9 | 7.41 | -1.77 | -1.03 |
| ibm10 | 16361.7 | 14997.4 | 14833.4 | 15825.6 | -8.34 | -9.34 | -3.28 |
| ibm11 | 12023.0 | 11449.8 | 11532.6 | 11673.4 | -4.77 | -4.08 | -2.91 |
| ibm12 | 19479.6 | 18666.0 | 18935.7 | 17277.0 | -4.18 | -2.79 | -11.31 |
| ibm13 | 14970.0 | 14977.1 | 14866.0 | 14139.8 | 0.05 | -0.69 | -5.55 |
| ibm14 | 20305.0 | 19847.6 | 19911.3 | 19360.2 | -2.25 | -1.94 | -4.65 |
| ibm15 | 19670.2 | 20427.8 | 21791.9 | 19854.1 | 3.85 | 10.79 | 0.94 |
| ibm16 | 24207.7 | 23912.5 | 23814.7 | 23339.0 | -1.22 | -1.62 | -3.59 |
| ibm17 | 34226.7 | 29041.8 | 29824.9 | 30853.4 | -15.15 | -12.86 | -9.86 |
| ibm18 | 20333.7 | 18958.4 | 19023.5 | 19009.6 | -6.76 | -6.44 | -6.51 |

### 2.3 PEKU normalized HPWL

| Circuit | flat-512 HPWL | mpl256 | mpl128 | mpl64 | mpl256 vs flat % | mpl128 vs flat % | mpl64 vs flat % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ibm01 | 2627.6 | 2668.3 | 2682.6 | 2578.6 | 1.55 | 2.10 | -1.86 |
| ibm02 | 5298.8 | 5090.1 | 5140.9 | 5107.2 | -3.94 | -2.98 | -3.62 |
| ibm03 | 5939.4 | 6162.2 | 6083.9 | 6269.5 | 3.75 | 2.43 | 5.56 |
| ibm04 | 6497.2 | 6555.1 | 6692.5 | 6134.2 | 0.89 | 3.01 | -5.59 |
| ibm05 | 10899.4 | 11180.7 | 10396.3 | 10647.8 | 2.58 | -4.62 | -2.31 |
| ibm06 | 6681.0 | 7137.3 | 6962.8 | 6596.2 | 6.83 | 4.22 | -1.27 |
| ibm07 | 7698.0 | 7886.6 | 8446.6 | — | 2.45 | 9.72 | — |
| ibm08 | 9902.8 | 8932.3 | 9410.3 | 9353.1 | -9.80 | -4.97 | -5.55 |
| ibm09 | 7792.0 | 7858.3 | 8028.3 | 8390.1 | 0.85 | 3.03 | 7.68 |
| ibm10 | 13831.3 | 13724.5 | 14085.1 | 14530.1 | -0.77 | 1.83 | 5.05 |
| ibm11 | 11085.9 | 9999.0 | 9541.2 | 10258.4 | -9.80 | -13.93 | -7.46 |
| ibm12 | 16650.1 | 15729.8 | 17661.9 | 17267.5 | -5.53 | 6.08 | 3.71 |
| ibm13 | 10984.6 | 11818.6 | 11723.8 | 11548.0 | 7.59 | 6.73 | 5.13 |
| ibm14 | 17499.9 | 17525.1 | 16914.5 | 17692.1 | 0.14 | -3.35 | 1.10 |
| ibm15 | 20207.6 | 19315.1 | 19455.3 | 19871.8 | -4.42 | -3.72 | -1.66 |
| ibm16 | 21319.5 | 21212.6 | 21286.6 | 21279.0 | -0.50 | -0.15 | -0.19 |
| ibm17 | 26936.6 | 25698.0 | 27011.2 | 27875.6 | -4.60 | 0.28 | 3.49 |
| ibm18 | 17822.6 | 17941.0 | 17879.6 | 17166.7 | 0.66 | 0.32 | -3.68 |

### 2.4 Average normalized HPWL by model and start

Averages over circuits where that method exists. The **shared-17** row excludes `ibm07` so flat/256/128/64 are comparable on the same set.

| Set | Model | flat-512 | mpl256 | mpl128 | mpl64 | best start | best vs flat % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all available | Large+v2 | 11214.7 | 11100.5 | 11006.9 | 11098.2 | mpl128 | -1.85 |
| all available | PEKO | 14017.7 | 13447.8 | 13472.9 | 13572.4 | mpl256 | -4.06 |
| all available | PEKU | 12204.1 | 12024.1 | 12189.1 | 12503.9 | mpl256 | -1.47 |
| shared-17 (no ibm07) | Large+v2 | 11435.4 | 11100.5 | 11006.9 | 11098.2 | mpl128 | -3.75 |
| shared-17 (no ibm07) | PEKO | 14310.5 | 13738.9 | 13722.8 | 13572.4 | mpl64 | -5.16 |
| shared-17 (no ibm07) | PEKU | 12469.2 | 12267.5 | 12409.2 | 12503.9 | mpl256 | -1.62 |

### 2.5 Cross-model average HPWL (shared-17 circuits)

| Start | Large+v2 | PEKO | PEKU | PEKO vs v2 % | PEKU vs v2 % |
| --- | --- | --- | --- | --- | --- |
| flat | 11435.4 | 14310.5 | 12469.2 | 25.14 | 9.04 |
| mpl256 | 11100.5 | 13738.9 | 12267.5 | 23.77 | 10.51 |
| mpl128 | 11006.9 | 13722.8 | 12409.2 | 24.67 | 12.74 |
| mpl64 | 11098.2 | 13572.4 | 12503.9 | 22.29 | 12.67 |

### 2.6 Diffusion wall-clock timing (seconds)

Per-circuit diffusion times from each run's `timings.csv` (legalization included in the placement call). *Large+v2* flat times come from `mPL-eval-results-ibm-flat512`; mPL 256/128/64 from `mPL-eval-results-ibm` (clustering/hierarchy times excluded here). PEKO/PEKU times are all from their reuse-cluster runs.

| Circuit | v2 flat | v2 256 | v2 128 | v2 64 | PEKO flat | PEKO 256 | PEKO 128 | PEKO 64 | PEKU flat | PEKU 256 | PEKU 128 | PEKU 64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ibm01 | 35 | 36 | 38 | 39 | 36 | 36 | 37 | 39 | 36 | 36 | 38 | 39 |
| ibm02 | 45 | 42 | 43 | 44 | 45 | 41 | 44 | 45 | 46 | 40 | 43 | 45 |
| ibm03 | 42 | 40 | 41 | 43 | 42 | 41 | 43 | 43 | 43 | 40 | 42 | 43 |
| ibm04 | 44 | 41 | 42 | 44 | 44 | 42 | 43 | 45 | 44 | 41 | 42 | 44 |
| ibm05 | 59 | 48 | 49 | 50 | 59 | 47 | 49 | 51 | 59 | 48 | 48 | 51 |
| ibm06 | 51 | 45 | 45 | 47 | 50 | 43 | 44 | 47 | 50 | 43 | 46 | 45 |
| ibm07 | 57 | — | — | — | 57 | 46 | 48 | — | 57 | 46 | 49 | — |
| ibm08 | 70 | 52 | 54 | 55 | 70 | 52 | 54 | 55 | 69 | 52 | 53 | 56 |
| ibm09 | 64 | 49 | 49 | 53 | 63 | 49 | 51 | 52 | 64 | 47 | 50 | 53 |
| ibm10 | 82 | 62 | 64 | 65 | 82 | 61 | 64 | 65 | 82 | 62 | 63 | 65 |
| ibm11 | 66 | 52 | 53 | 55 | 68 | 51 | 55 | 55 | 68 | 51 | 54 | 55 |
| ibm12 | 94 | 67 | 70 | 70 | 96 | 66 | 69 | 71 | 96 | 66 | 68 | 70 |
| ibm13 | 82 | 61 | 62 | 63 | 83 | 59 | 61 | 63 | 83 | 60 | 61 | 64 |
| ibm14 | 107 | 77 | 78 | 80 | 108 | 77 | 78 | 80 | 108 | 77 | 79 | 79 |
| ibm15 | 131 | 87 | 84 | 85 | 132 | 86 | 84 | 86 | 132 | 84 | 84 | 86 |
| ibm16 | 144 | 94 | 93 | 94 | 145 | 94 | 93 | 96 | 145 | 93 | 93 | 96 |
| ibm17 | 188 | 117 | 114 | 117 | 189 | 115 | 114 | 116 | 189 | 114 | 115 | 114 |
| ibm18 | 154 | 91 | 93 | 92 | 155 | 92 | 92 | 93 | 155 | 92 | 92 | 92 |

**Mean diffusion seconds (shared-17, no ibm07):**

| Model | flat-512 | mpl256 | mpl128 | mpl64 | sum of 4 starts |
| --- | --- | --- | --- | --- | --- |
| Large+v2 | 85.8 | 62.4 | 63.1 | 64.5 | 275.7 |
| PEKO | 86.3 | 61.9 | 63.2 | 64.8 | 276.2 |
| PEKU | 86.4 | 61.5 | 63.0 | 64.5 | 275.5 |

For the *Large+v2* timed run that rebuilt clusters, mean hMetis **cluster** time was **387.7 s** and mean **hierarchy** time was **21.8 s** (18 circuits; `ibm07` hierarchy failed before level 64).

### 2.7 Multilevel vs flat average HPWL

Mean normalized HPWL on the **shared-17** IBM circuits (excludes `ibm07`, where mpl64 is unavailable). Δ% is vs that model’s own flat-512 average.

| Model | flat-512 | mpl256 | vs flat % | mpl128 | vs flat % | mpl64 | vs flat % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Large+v2 | 11435.4 | 11100.5 | -2.93 | 11006.9 | -3.75 | 11098.2 | -2.95 |
| PEKO | 14310.5 | 13738.9 | -3.99 | 13722.8 | -4.11 | 13572.4 | -5.16 |
| PEKU | 12469.2 | 12267.5 | -1.62 | 12409.2 | -0.48 | 12503.9 | 0.28 |
| Mean Δ% (3 models) | — | — | -2.85 | — | -2.78 | — | -2.61 |

On average across the three checkpoints, multilevel starts cut HPWL by roughly **2.6–2.9%** vs flat. Per model, the best multilevel vs flat is **mpl128 (−3.75%)** for Large+v2, **mpl64 (−5.16%)** for PEKO, and **mpl256 (−1.62%)** for PEKU.

### 2.8 mPL takeaway

- On shared-17 IBM circuits with *Large+v2*, mean normalized HPWL: flat **11435.4**, mpl256 **11100.5**, mpl128 **11006.9**, mpl64 **11098.2** (best multilevel start **mpl128** at **-3.75%** vs flat).

- PEKO: flat **14310.5**, best multilevel **mpl64** at **13572.4** (**-5.16%** vs its own flat).

- PEKU: flat **12469.2**, best multilevel **mpl256** at **12267.5** (**-1.62%** vs its own flat).
