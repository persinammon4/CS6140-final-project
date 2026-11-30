# Interface spec (v1.2: the 38-feature model is added, no function signature changed)

Owner: Ibrahim (Person 2). Readers: Person 3 (demo) and the Cloud track.
Status: v1.2. All decisions are confirmed and the model files are final (frozen). Two model folders exist: `model_v1` (6 features) and `model_v1_emb38` (38 features). Both load with the same functions. No function signature changed since v1.0. The files `features.py` and `personalize.py` are unchanged since week 2.

**What changed since v1.1 (read this first)**
1. A second model with 38 features per response (6 style features plus 32 embedding numbers). Section 8 says how to build the 38 numbers for a demo pair.
2. Two artifact folders instead of one, plus a global-only fallback (section 4).
3. `config.json` has extra fields (section 4).
4. Guidance on what the demo may and may not claim (section 9).
5. Everything that was open is now closed (section 5).

## 0. Ground rules
- Code lives in `src/features.py` and `src/personalize.py`.
- Pure Python and NumPy only. No scikit-learn, PyTorch or pandas in these functions, so they run unchanged in AWS Lambda.
- No randomness, no network, no file reads except `load_artifacts`. Same inputs give the same outputs.
- `d` = number of features: 6 for `model_v1`, 38 for `model_v1_emb38`. The functions take `d` from the weights, so nothing in the code changes. `K` = number of prompt types (clusters) = 9. `e` = embedding size = 384 (`sentence-transformers/all-MiniLM-L6-v2`).
- Label `y` = 1 if response A was preferred, 0 if B. Soft labels (0.5 for a tie) are allowed in fitting only. Ties and both-bad votes are never used at prediction time.

## 1. Features (log transform confirmed Nov 1; log vs raw showed no clear difference, so log is kept)
Feature order is fixed. It is also stored in `scaler.json` as `feature_names`.

| # | Name | Definition on one response |
|---|---|---|
| 0 | `log_words` | `log(1 + words)`, words = `len(text.split())` |
| 1 | `log_headers` | `log(1 + n)`, n = lines starting with 1 to 6 `#` then a space, outside code blocks |
| 2 | `log_bullets` | `log(1 + n)`, n = lines starting with `-`, `*`, `+`, `•`, or a number then `.` or `)`, outside code blocks |
| 3 | `log_bold` | `log(1 + n)`, n = count of `**text**` pairs, outside code blocks |
| 4 | `log_code` | `log(1 + n)`, n = (count of triple-backtick fences) // 2 |
| 5 | `refusal` | 1 if a refusal phrase appears in the first 300 characters, else 0 (rule of thumb, noisy) |

Code blocks: text between triple-backtick fences (and an unclosed trailing block) is removed before counting headers, bullets and bold, because code comments like `# note` are not headers. Words, the code-block count and the refusal flag use the whole response.

Why the log: the raw counts have heavy tails (for example words up to 27,418 and headers up to 1,244 in the data). Max divided by the 99th percentile is 10 to 62 times on the raw scale and 1.3 to 2.3 times after the log (measured on the English data), so a few votes no longer dominate the fit.

## 2. Functions

### 2.1 `response_features(text) -> ndarray (d,)`  (features.py, offline use only)
- In: response text (str). Out: raw feature vector of one response, in the order above.
- Not called in Lambda in the default design (see D2). The demo uses precomputed pair data.

### 2.2 `pair_features(a_raw, b_raw) -> ndarray (d,)`
- In: raw feature vectors of response A and response B, each shape `(d,)`.
- Out: `dx_raw = a_raw - b_raw`, shape `(d,)`. Works for 6 or 38 numbers per response (section 8).

### 2.3 `scale_dx(dx_raw, scaler) -> ndarray (d,)`
- In: `dx_raw` shape `(d,)`; `scaler` dict with `feature_names` (list of d str) and `scale` (list of d positive floats).
- Out: `dx = dx_raw / scale`. No mean is subtracted (decision D1, confirmed Nov 1: scale only, no intercept).

### 2.4 `load_artifacts(path) -> dict`
- In: folder path (for example `artifacts/model_v1/`).
- Out: dict with keys:
  - `w_global`: ndarray `(d,)`
  - `w_clusters`: ndarray `(K, d)`
  - `centers`: ndarray `(K, e)`
  - `scaler`: dict (`feature_names`, `scale`)
  - `config`: dict (`model_version`, `encoder_name`, `K`, `lam_update`, `split_seed`, `date`, `git_hash`, `dataset_id`, optional `type_labels` mapping type id (as str) to label)
- Raises `FileNotFoundError` or `ValueError` if a file is missing or shapes disagree.

### 2.5 `assign_type(artifacts, prompt_embs) -> (int, float)`
- In: `prompt_embs` ndarray `(n, e)` with n >= 1, the prompt embeddings seen so far (one per revealed vote).
- Out: `(type_id, confidence)`.
  - `type_id`: index of the cluster center nearest (Euclidean distance) to the mean of `prompt_embs`.
  - `confidence` (decided Nov 1): `1 - d1/d2`, where d1 and d2 are the distances to the nearest and second-nearest centers; 0 if d2 = 0. Range 0 to 1. Expect low values, because the clusters are weakly separated (silhouette about 0.01).
- With K = 1 it returns `(0, 0.0)`.

### 2.6 `init_user(artifacts, type_id) -> dict`
- In: type id (int, 0 to K-1).
- Out: `user = {"type_id": int, "w": ndarray (d,) equal to w_clusters[type_id], "n_votes": 0}`.

### 2.7 `update_user(artifacts, user, dx_list, y_list) -> dict`
- In: `user` (from `init_user`); `dx_list` list or array of standardized differences, shape `(n, d)`; `y_list` list of n labels in [0, 1] (1 if A preferred).
- Out: new `user` dict with the same `type_id`, new `w`, `n_votes = n`.
- Fits `minimize sum logloss + lam * ||w - w_prior||^2` with `w_prior = w_clusters[user["type_id"]]` and `lam = config["lam_update"]`.
- Rules:
  - **Recompute from scratch.** The result depends only on the prior and the full vote list passed in. It never uses `user["w"]`. Same input gives the same output (idempotent). The Cloud track relies on this.
  - **n = 0 returns the prior unchanged.**
  - If the type changes later (more prompts seen), the caller calls `init_user` with the new type, then `update_user` with all votes.
- Raises `ValueError` if `len(dx_list) != len(y_list)` or a row is not length d.

### 2.8 `predict(user, dx) -> float`
- In: `user`; `dx` standardized difference, shape `(d,)`.
- Out: `p_A = sigmoid(w . dx)`, probability that response A is preferred, in (0, 1).
- Symmetry: `predict(user, -dx) == 1 - predict(user, dx)`.

### 2.9 `profile(artifacts, user) -> dict`
- Out:
  - `type_id`: int
  - `type_label`: str (from `config["type_labels"]` if present, else `"Type <id>"`)
  - `weights`: dict feature name to weight (float)
  - `delta_vs_global`: dict feature name to (`user w` minus `w_global`)
  - `n_votes`: int

## 3. Example call sequence (checked with a throwaway mock on random numbers)
```python
art = load_artifacts("artifacts/model_v1/")
dx = scale_dx(pair_features(a_raw, b_raw), art["scaler"])      # per pair, precomputed in the demo
type_id, conf = assign_type(art, prompt_embs_so_far)            # (n, 384)
user = init_user(art, type_id)
user = update_user(art, user, dx_list_so_far, y_list_so_far)    # all votes so far, every time
p_A_next = predict(user, dx_next)
info = profile(art, user)
```

## 4. Artifact files (`artifacts/model_v1/`)
| File | Content |
|---|---|
| `w_global.npy` | `(d,)` |
| `w_clusters.npy` | `(K, d)` |
| `centers.npy` | `(K, e)` |
| `scaler.json` | `feature_names`, `scale` (per-feature root mean square of `dx_raw` over the symmetrized train data) |
| `config.json` | see 2.4 and below |
| `manifest.json` | sha256 of every other file in the folder, to check that the right files were loaded |

**Three folders (all frozen, built from the freeze files only):**
| Folder | `d` | Use |
|---|---|---|
| `artifacts/model_v1/` | 6 | the 6-feature model |
| `artifacts/model_v1_emb38/` | 38 | the embedding model. Extra files: `svd32_components.npy` `(32, 384)` and `svd32_scale.npy` `(32,)`, the featurizer for demo pairs (offline, NumPy only) |
| `artifacts/model_v1_interim/` | 6 | global only (`K = 1`, `w_clusters = w_global[None, :]`, `centers` = the mean train prompt embedding). A fallback for early integration |

**`config.json` fields:** `model_version`, `K`, `lam_update`, `type_labels` (id as str to label), `encoder_name`, `embedding_dim`, `split_seed`, `date`, `git_hash` (null), `dataset_id`, `feature_names`, `confidence_definition`, `frozen_on`. The 38-feature config also has `update_lambdas` (the three strengths), `headline_feature_set`, `embedding_recipe`, `response_vector` (how the 38 numbers are built) and `feature_set`.

**Parity files (`tests/`):** `parity_cases.json` (for `model_v1`) and `parity_cases_emb38.json` (for `model_v1_emb38`), plus `run_parity_local.py`. Each holds 5 cases (0, 1, 3, 5 and 20 votes) with expected outputs and a tolerance of 1e-6. All inputs are synthetic. Run `python run_parity_local.py <folder> <cases file>`: it must print PASS. The cloud app must reproduce the same numbers.

## 5. Decisions and open items
| Item | Status | Note |
|---|---|---|
| Log transform of count features | Decided yes (Nov 1) | Checked on validation: log vs raw log-loss gap +0.0017, 95% interval [-0.0025, +0.0054], no clear difference. Log is kept. Shapes in this spec do not depend on it |
| D1 scaling and intercept | Decided: scale only, no intercept (Nov 1) | With training on both A/B orders the best intercept is exactly 0. Checked on the real data: fitted intercept about 6.5e-19 |
| D2 encoder in Lambda | Decided: no encoder in the cloud (Nov 1). Precomputed `dx` and embeddings per demo pair | An `encode_prompt` function can be added later without changing any function above |
| Confidence definition | Decided: `1 - d1/d2` (Nov 1) | Not a probability. Label it "how clearly this type was picked" in the demo |
| `lam_update` (D5) | Decided. 6 features: grid {0.1, 0.3, 1, 3, 10, 30, 100, 300}, `cluster_update` = 100 (`global_update` 100, `user_only` 10). 38 features: grid extended with 1000 and 3000, `cluster_update` = 100 (`global_update` 100, `user_only` 30) | Frozen. Chosen on validation users. See section 8 |
| Feature set for the headline | Decided by a rule fixed before testing: embeddings win only if the validation log-loss gain is clear. They did, so `emb38` is the headline | On the test users the embedding gain was small and not clear (section 9). Both folders are final |
| Which folder the demo loads | Open for Person 3 and the Cloud track (see section 8) | Both work with the same code. Only the length of `dx` and the pair data differ |
| Per-pair typing | Recommended for the demo | A pair's type from its own prompt (section 7) |

## 6. Change rule
Once this spec is sent to Person 3 and the cloud track, a signature change needs all three people to agree.

## 7. Week-2 notes (no signature changed)
- **Code:** `features.py` (`response_features`, pure NumPy and `re`) and `personalize.py` (the functions above) exist, are tested on the real data, and are the files to import. They reproduce the saved week-1 features and weights exactly.
- **Fit:** `fit_logistic` is a damped Newton method (a step that does not lower the objective is halved), so it cannot blow up with a far prior and a tiny lambda.
- **`config.json` for the final model:** `lam_update` = 100, `K` = 9, `type_labels` from Person 1's cluster names (with "Generating/Building" spelled correctly), plus the usual fields.
- **Typing per pair (recommended for the demo):** a pair's type can be taken from its own prompt with the existing function: `type_id, conf = assign_type(art, prompt_emb[None, :])`, then `user = init_user(art, type_id)` and `predict(user, dx)`. This was the better-supported use of the type in week 2 (a small log-loss gain over the global model). A user-level type from a few prompts was not better than the global model.
- **Updating from votes:** `update_user` works and is safe to retry, but in the week-2 experiments it did not beat the starting weights at any k from 0 to 20. The demo should not present the profile as an accuracy gain.
- **Confidence** is low in practice (about 0.03 to 0.12) and is not a probability.

## 8. The 38-feature model (new in v1.2)
**What it is:** the 6 style features plus 32 numbers that describe how the two responses differ in meaning. Built by Kayla's pipeline: embed each response, take A minus B, squeeze to 32 numbers.

**Per response (offline, in the demo-pair preparation), 38 numbers:**
```python
e = encoder.encode(text[:1000], normalize_embeddings=True)   # 384 numbers. sentence-transformers/all-MiniLM-L6-v2, first 1,000 characters, unit length, float32
v = e @ svd32_components.T                                    # 32 numbers (svd32_components.npy has shape (32, 384))
r = np.concatenate([response_features(text), v])              # the 38 numbers of one response: 6 style numbers, then 32
```
**Per pair (unchanged functions):**
```python
art = load_artifacts("artifacts/model_v1_emb38/")
dx = scale_dx(pair_features(r_A, r_B), art["scaler"])         # 38 numbers; scaler.json has 38 names and 38 scales
```
- The 38 feature names in `scaler.json` are the 6 style names followed by `emb_svd_0` to `emb_svd_31`. The scale for the 32 embedding numbers is `svd32_scale.npy` (already stored in `scaler.json`), so no extra step is needed. The projection is linear, so projecting each response and subtracting equals projecting the difference. This is checked in the model-file tests.
- The cloud app never embeds anything (decision D2). It only receives the precomputed 38 numbers per pair and the prompt embedding (384 numbers) for typing.
- **Prompt embedding** for `assign_type` is the same recipe: `encoder.encode(prompt[:1000], normalize_embeddings=True)`.
- **Choosing a folder.** The 6-feature model needs no embedding step for pairs and is simpler. The 38-feature model is the headline by the frozen rule, but on the test users its accuracy was not better (section 9). Either is acceptable. If the demo shows both, precompute pair data for both.
- **Update strength for the 38-feature model:** `lam_update` = 100 (the same as 6 features) for the type-based update. Other strengths are in `config.json`.

## 9. What the demo may claim (from the final test run on 191 simulated test users)
**May say**
- Confidence is "how clearly this type was picked". It is low (about 0.03 to 0.12 on average) because the types overlap.
- The model reads response style (length, headers, bullets, bold, code, refusals), and for 38 features also the meaning difference of the two responses.
- Knowing the prompt's type gave a small gain in log loss with 6 features (clear for code prompts). With embeddings the gain is smaller.
- In our tests, learning from a user's own votes (up to 20) did not reliably improve predictions.

**Must not say**
- That personalization improves accuracy, or that the profile "learns" the user's taste in a way that makes predictions better.
- That the profile panel shows real user preferences. Our simulated users are random votes from one prompt topic, so they have no personal taste to learn.
- Any accuracy figure that is not from `results/final/curve.csv` (the real test run). Files with `SIMULATED` in their names come from a positive control and must never be shown as results.

**Safe to show:** the accuracy vs. k curve from `results/final/curve.csv` (headline set), with its intervals, and the weights per type.
