# Audit: are any results typed into the code?

Scope: the 9 notebooks and the 3 shared code files (`src/experiment.py`, `src/features.py`, `src/personalize.py`).
Date of the audit: 2026-11-23.

## Short answer
- No reported number is typed into the code. Every result is computed from the data or read from a saved result file.
- Typed numbers exist in four places only: settings, seeds, reference numbers used inside checks, and text that explains the code. Each is listed below.

## Three checks
1. **Static scan.** Every typed number in the code was found and sorted by what it is used for (507 in total).
2. **Made-up data.** The real notebook code was run on two different made-up datasets. If a result were typed in, it would stay the same. It changed every time.
3. **Tamper tests.** One saved result file at a time was changed on purpose. The export notebook failed the matching test and the table value followed the file.

## 1. Static scan
| Kind of typed number | Count | Used for |
|---|---|---|
| Settings (grids, k values, sizes) | 95 | Choices made before the results, for example the grid of update strengths |
| Seeds and draw sizes | 74 | Make random draws repeatable |
| Plot and format details | 128 | Colors, offsets, number of decimals |
| Check thresholds | 48 | Decide PASS or FAIL in a test |
| Numerical tolerances | 18 | Convergence limits of the fit |
| Other (read one by one) | 144 | 0.5 cut-off, 1.96, gradient factors, array shapes such as 384 and 9 x 6, test fixtures, unit changes to points |

Every constant that holds a result is computed. Examples: `LAM_C`, `LAM_CLUSTER`, `LAM_G38`, `HEADLINE`, `LL_CI_HIGH`, the validation numbers of section 1 of the export notebook.

### Typed reference numbers (used only inside checks, never reported as results)
| Where | Typed value | Source of the value |
|---|---|---|
| Notebook 1, Phase 2 check | longer answer by characters 0.6002 on 51,552 votes | Person 1's number |
| Notebook 2, test T2 | Person 1's validation log loss and accuracy | Person 1's `k_choice_table.csv` |
| Notebook 2, Part 6a | cluster sizes | Person 1's `cluster_summary.csv` |
| Notebook 2, Part 9 | agreed lambdas, users per group, 15,454 votes | Decisions and counts from the validation stage |
| Notebook 9, check | section 1 reference numbers, tie-check numbers | Notebook 4's printed report and Person 1's tie file |

Part 9 of notebook 2 (also notebook 3) writes its agreed values into `frozen_settings.json`, but only after every check shows they equal the saved values. The freeze was written on 2026-11-09 and a rerun never overwrites it.

### Text with numbers
- The header cells ("A good run looks like") and the lines printed as "Expect" or "your run" are reference text for the reader. They are not outputs.
- The sentences in the export notebook that contain numbers are either computed or guarded by a check that fails when the data no longer match (see the notebook 9 audit, work log row 36).

## 2. Made-up data (the numbers change with the data)
### Notebook 1 (20,000 made-up votes per dataset)
| Result | Dataset 1 | Dataset 2 | Real data |
|---|---|---|---|
| Longer answer by words | 0.6363 on 14,874 votes | 0.6399 on 14,944 votes | 0.6006 on 51,332 votes |
| A win share | 0.5009 | 0.4949 | 0.4952 |
| Log-model accuracy (validation) | 0.6342 | 0.6457 | 0.6025 |
| Weight of log_words | +0.8152 | +0.8379 | +0.3047 |
| Chosen lambda | 0.01 | 0.01 | 300 |
| PHASE 1 check (split equals Person 1's) | FAIL | FAIL | PASS |
| PHASE 2 check (reference numbers) | CHECK | CHECK | PASS |

### Notebook 2 (60,000 made-up votes per dataset)
| Result | Dataset 1 | Dataset 2 | Real data |
|---|---|---|---|
| Validation users | 166 | 168 | 190 |
| Chosen update strengths (global, user only, cluster) | 100, 3, 100 | 30, 3, 30 | 100, 10, 100 |
| Cluster-prior strength `lam_c` | 3000 | 10000 | 100 |
| Global macro accuracy at k = 5 | 0.6302 | 0.6462 | 0.5939 |
| Tests that fail | 4 | 6 | 0 |

The failing tests on made-up data are the ones that compare with typed real values (agreed lambdas, users per group, 15,454 votes). So the typed reference numbers do work as real checks.

### Other notebooks
- Notebooks 4, 5, 8 and 9 ran on two made-up datasets in the earlier audit: 8 of 8 tests passed on each and 92 of 326 lines of the results document differed.
- Notebooks 6 and 7 copy and check frozen files. Their typed values are metadata (encoder name, embedding size, text limits). They were not rerun on made-up data in this audit.

## 3. Tamper tests (export notebook)
| Change | Result |
|---|---|
| One accuracy in `curve_emb38.csv` plus 0.01 | The table moved from 0.7036 to 0.7136. Two consistency tests failed |
| `minimal_k.csv` changed | Its test failed |
| Positive-control summary changed | Its test failed |
| Every star flag flipped in a difference file | The flag test failed |

## What this does not prove
- It does not prove the results are right, only that they come from the data and the saved files.
- The reference numbers from Person 1 are trusted as given.
