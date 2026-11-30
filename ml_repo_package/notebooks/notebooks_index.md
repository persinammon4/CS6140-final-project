# Notebooks index (ML part)

All notebooks run in Google Colab with Google Drive mounted, and all paths start at `arena/`. Each notebook starts with a header cell that lists what it reads, what it writes, its seeds and what a good run looks like.

## 1. Run order
| # | Notebook | What it does | Tests | Status on the real data |
|---|---|---|---|---|
| 1 | `ml_week1_global_model_full` | Split by session, 6 style features, the global model | built-in checks | Run in week 1. A fresh run is still to do |
| 2 | `ml_week2_all_phases_full` | Simulated users, update rule, first curve (validation users only) | unit tests in the notebook | Run in week 2. A fresh run is still to do |
| 3 | `ml_week2_freeze` | First freeze (preview unless `FREEZE_NOW = True`) | 11 checks | Freeze v1 written 2026-11-09. A fresh run is still to do |
| 4 | `ml_week3_embedding_prep` | 38-feature model, headline rule, second freeze | 11 | Run on the real data (preview and freeze, 2026-11-17) with this code |
| 5 | `ml_week3_final_run` | Final test run, both feature sets | 15 | Run once on the real data with this code |
| 6 | `ml_week3_model_files` | Model folders for 6 features | 9 | Run on the real data with this code |
| 7 | `ml_week3_model_files_emb38` | Model folder for 38 features | 8 | Run on the real data with this code |
| 8 | `ml_week3_positive_control` | Simulated-taste control (ALL SIMULATED) | 7 | Rerun on the real data with this code |
| 9 | `ml_week4_export_results` | Rebuilds every table, CSV and figure | 29 | Run on the real data with this code (28 PASS and the 1 expected FAIL on the first run after the wording update, then 29 PASS) |

For notebooks 4 to 9 the code in the cleaned file is identical to the code that ran. The cleaning only added a header cell and removed saved outputs.

## 2. Which notebook writes each report table or figure
| Report item | File | Written by |
|---|---|---|
| Curves of accuracy and log loss against k, both feature sets | `results/final/curve_emb38.csv`, `curve_lenfmt6.csv`, `curve.csv` (headline set) | notebook 5 |
| Paired differences, minimal k, 38 vs 6 features | `results/final/curve_diffs_*.csv`, `minimal_k.csv`, `set_diffs.csv` | notebook 5 |
| Sensitivity checks | `results/final/curve_diffs20_*.csv`, `sensitivity_no_shared_session_*.csv` | notebook 5 |
| k = 0 on all test votes (compared with Person 1's tables) | `results/final/k0_all_test_votes.csv` | notebook 5 |
| Practice-vote comparison of 6 and 38 features | printed by notebook 4, recomputed in notebook 9 | notebooks 4 and 9 |
| Positive control (simulated) | `results/positive_control/*_SIMULATED.csv` | notebook 8 |
| Ties and both-bad check | `results/kayla/tie_sensitivity_emb.csv`, `tie_rate_by_cluster.csv` | Person 1's notebook (`Project_Kayla_Final_work.ipynb`) |
| The results document and every table as a CSV | `results/export/` | notebook 9 |
| The figures for the report | `results/export/figures/fig1` to `fig5` | notebook 9 |
| Model files and parity cases | `artifacts/model_v1`, `model_v1_interim`, `model_v1_emb38`, `tests/` | notebooks 6 and 7 |
| First curve on validation users (never the final curve) | `results/curve.csv` | notebook 2 |

The figures saved by notebooks 2 and 5 and the positive-control picture from notebook 8 are earlier drafts. Use the figures in `results/export/figures/`.

## 3. Fresh-run check (only notebooks 1 to 3 still need it)
For each one: restart the session, run it from the top to the bottom without changing anything, and compare the numbers below.
| Notebook | Compare |
|---|---|
| 1 | 71,102 English votes. Decisive votes 36,151 train, 7,715 validation, 7,739 test. 0 split mismatches with Person 1. Validation accuracy 0.6025 and log loss 0.6638. Test (section 5B, run once) accuracy 0.6028 and log loss 0.6631 |
| 2 | 190 validation and 191 test users (math 13 and 14, creative writing 15 and 15, code 60 and 62, instruction following 12 and 12, general 90 and 88). Update strengths 100, 10 and 100. No update method beats the global model at any k from 0 to 20 on validation users |
| 3 | Leave `FREEZE_NOW = False`. The fingerprints must still equal: `w_global` d8a24e3c41f2, `scaler` 5d4056c938f3, `w_clusters` 6beb43986cba, `centers` a4780a3d143e, `lam_update` values 3bbb1df309cc, `sim_users` 4ba8d5534551 |

Notebooks 1 and 2 need `clean_en.parquet`, which is not in the repo, so they run only where that file exists.

## 4. Rules
- Do not change K = 9 or any lambda.
- Keep `FREEZE_NOW = False` everywhere. Both freezes exist and cannot be overwritten.
- Do not edit the files in `results/frozen/` or `results/emb38/frozen/`.
- Files with SIMULATED in their names are never results.
