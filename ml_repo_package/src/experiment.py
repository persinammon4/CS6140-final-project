"""
experiment.py: the shared engine for the week-3 experiments (pure NumPy and pandas).

Used by two notebooks:
  - ml_week3_embedding_prep: tunes everything on the VALIDATION users, then freezes (second freeze).
  - ml_week3_final_run: the final curve on the TEST users with the frozen settings.
It reuses `personalize.py` (the same model code the demo and the cloud app use) and works for any number of features d
(6 style features, or 6 + 32 embedding features = 38). The arrays it needs travel in one dict `S` (the "setup"):

    S["Z"]        (n, d)  scaled difference A minus B for every decisive vote
    S["Y"]        (n,)    1.0 if A won
    S["C"]        (n,)    cluster (type) of every decisive vote (Person 1's K = 9 clusters)
    S["trn"], S["va"], S["te"]   boolean masks: decisive TRAIN / VALIDATION / TEST votes
    S["centers"]  (K, 384) cluster centers;  S["emb"] prompt embeddings;  S["emb_row_of"] vote id -> row of S["emb"]
    S["row_of"]   Series: vote id -> row number in Z
    S["sess"]     (n,)    integer code of the session of every decisive vote
    S["a_words"], S["b_words"]   word counts (for the 'longer' baseline)
    S["scaler"]   dict with feature_names and scale (only needed to build artifacts dicts)
    S["labels"]   dict of type labels
"""
import numpy as np
import pandas as pd
import personalize

GROUP_ORDER = ["math", "creative_writing", "code", "instruction_following", "general"]
K_GRID = [0, 1, 3, 5, 10, 20]                         # revealed votes
K_TUNE = [1, 3, 5, 10, 20]                            # k values averaged when choosing a lambda
D5_GRID = [0.1, 0.3, 1, 3, 10, 30, 100, 300]          # decision D5 (option B), used for the 6-feature model
D5_GRID_EXT = D5_GRID + [1000, 3000]                  # extended for the 38-feature model (declared before tuning)
LAM_C_GRID = [30, 100, 300, 1000, 3000, 10000, 30000]  # pull of a type's weights toward the global weights
METHODS = ["longer", "global", "prompt_type", "type_only", "user_only", "global_update", "cluster_update"]
PAIRS = [("cluster_update", "type_only"), ("cluster_update", "global"), ("type_only", "global"), ("prompt_type", "global"),
         ("global_update", "global"), ("cluster_update", "global_update"), ("cluster_update", "prompt_type"), ("type_only", "prompt_type")]


# ------------------------------------------------------------------------------------------------ scoring
def score_rows(S, w, rows):
    """Log loss and accuracy of the weights w on the decisive votes in `rows` (accuracy counts a 0.5 probability as half)."""
    z = S["Z"][rows]; y = S["Y"][rows]
    p = personalize.sigmoid(z @ w); pc = np.clip(p, 1e-15, 1 - 1e-15)
    ll = float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc)))
    ac = float(np.mean(np.where(p == 0.5, 0.5, (p > 0.5) == (y == 1))))
    return ll, ac


def score_pertype(S, W, rows):
    """prompt_type: every vote is scored with the weights of ITS OWN prompt's cluster (no user history)."""
    z = S["Z"][rows]; y = S["Y"][rows]
    p = personalize.sigmoid(np.einsum("ij,ij->i", z, W[S["C"][rows]]))
    pc = np.clip(p, 1e-15, 1 - 1e-15)
    ll = float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc)))
    ac = float(np.mean(np.where(p == 0.5, 0.5, (p > 0.5) == (y == 1))))
    return ll, ac


def longer_acc(S, rows):
    """Accuracy of 'the response with more words wins' (a tie in words counts half)."""
    a, b = S["a_words"][rows], S["b_words"][rows]
    return float(np.mean(np.where(a == b, 0.5, (a > b) == (S["Y"][rows] == 1))))


def macro(values, group_arr):
    """Mean within each group, then a plain average of the 5 group means (each group counts equally)."""
    return float(np.mean([values[group_arr == g].mean() for g in GROUP_ORDER]))


# ------------------------------------------------------------------------------------------------ priors and artifacts
def fit_cluster_priors(S, w_global, lam_c):
    """One weight vector per cluster, fitted on that cluster's TRAIN votes (each vote plus its mirror copy), prior = the global weights."""
    K = S["centers"].shape[0]; d = S["Z"].shape[1]
    W = np.zeros((K, d))
    for k_ in range(K):
        m = S["trn"] & (S["C"] == k_)
        zs = np.vstack([S["Z"][m], -S["Z"][m]]); ys = np.concatenate([S["Y"][m], 1.0 - S["Y"][m]])
        W[k_] = personalize.fit_logistic(zs, ys, w_global, lam_c)
    return W


def val_own_cluster_score(S, W):
    """Accuracy and log loss on ALL decisive validation votes, each scored with the weights of its OWN cluster."""
    va = S["va"]
    p = personalize.sigmoid(np.einsum("ij,ij->i", S["Z"][va], W[S["C"][va]]))
    pc = np.clip(p, 1e-15, 1 - 1e-15); y = S["Y"][va]
    return float(np.mean((p > 0.5) == (y == 1))), float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc)))


def make_art(S, w_global, W, lam):
    """Full artifacts dict (real centers and type priors): used by assign_type and cluster_update."""
    return {"w_global": w_global, "w_clusters": W, "centers": S["centers"], "scaler": S["scaler"],
            "config": {"lam_update": float(lam), "model_version": "experiment", "type_labels": S["labels"]}}


def make_variant(S, w_global, prior_vec, lam):
    """A one-type artifacts dict whose single prior is prior_vec: lets update_user serve global_update and user_only."""
    return {"w_global": w_global, "w_clusters": np.asarray(prior_vec, dtype=float)[None, :].copy(),
            "centers": np.zeros((1, S["centers"].shape[1])), "scaler": S["scaler"],
            "config": {"lam_update": float(lam), "model_version": "variant", "type_labels": {}}}


def user_type(art, u, k):
    """The user's type after k revealed votes: k = 0 -> the first pool prompt only; k >= 1 -> the first k pool prompts."""
    return personalize.assign_type(art, u["E_pool"][:max(k, 1)])


# ------------------------------------------------------------------------------------------------ users
def build_users(su, split, S):
    """The simulated users of one split: rows of the pool votes (in order), rows of the test votes, and the prompt embeddings of the pool votes."""
    users = []
    for uid, g in su[su.split == split].groupby("user_id", sort=True):
        pool_ids = g[g.role == "pool"].sort_values("pos")["vote_id"].to_numpy()
        test_ids = g[g.role == "test"].sort_values("pos")["vote_id"].to_numpy()
        pool, test = S["row_of"].loc[pool_ids].to_numpy(), S["row_of"].loc[test_ids].to_numpy()
        users.append({"user_id": uid, "group": g["group"].iloc[0], "pool": pool, "test": test,
                      "E_pool": S["emb"][S["emb_row_of"].loc[pool_ids].to_numpy()],
                      "shares_session": bool(len(set(S["sess"][pool].tolist()) & set(S["sess"][test].tolist())) > 0)})
    return users


# ------------------------------------------------------------------------------------------------ tuning (VALIDATION users only)
def tune_update_lambdas(S, users, w_global, W, grid, k_tune=K_TUNE):
    """For every lambda in `grid`: the macro validation log loss (and accuracy) of global_update, user_only and cluster_update, averaged over k_tune.
    Returns ({method: table}, {method: chosen lambda}). The rule: the lambda with the lowest log loss averaged over k and macro-averaged over groups."""
    N = len(users); garr = np.array([u["group"] for u in users]); d = S["Z"].shape[1]
    names = ["global_update", "user_only", "cluster_update"]
    rows = {m: [] for m in names}
    for lam in grid:
        art_c = make_art(S, w_global, W, lam)
        art_g, art_u = make_variant(S, w_global, w_global, lam), make_variant(S, w_global, np.zeros(d), lam)
        base_g, base_u = personalize.init_user(art_g, 0), personalize.init_user(art_u, 0)
        ll = {m: {k_: np.zeros(N) for k_ in k_tune} for m in names}
        ac = {m: {k_: np.zeros(N) for k_ in k_tune} for m in names}
        for i, u in enumerate(users):
            for k_ in k_tune:
                r = u["pool"][:k_]; zr, yr = S["Z"][r], S["Y"][r]
                t_id, _ = user_type(art_c, u, k_)
                ws = {"cluster_update": personalize.update_user(art_c, personalize.init_user(art_c, t_id), zr, yr)["w"],
                      "global_update": personalize.update_user(art_g, base_g, zr, yr)["w"],
                      "user_only": personalize.update_user(art_u, base_u, zr, yr)["w"]}
                for m in names:
                    ll[m][k_][i], ac[m][k_][i] = score_rows(S, ws[m], u["test"])
        for m in names:
            row = {"lam": lam}
            for k_ in k_tune:
                row[f"ll@k={k_}"] = macro(ll[m][k_], garr)
            row["ll_avg"] = float(np.mean([macro(ll[m][k_], garr) for k_ in k_tune]))
            row["acc_avg"] = float(np.mean([macro(ac[m][k_], garr) for k_ in k_tune]))
            rows[m].append(row)
    tables = {m: pd.DataFrame(rows[m]) for m in names}
    chosen = {m: float(tables[m].sort_values("ll_avg").iloc[0]["lam"]) for m in names}
    return tables, chosen


# ------------------------------------------------------------------------------------------------ the curve
def run_users(S, users, w_global, W, lam_cluster, lam_global, lam_user, k_grid=K_GRID):
    """All seven methods for every user at every k. Returns (vals, conf).
    vals[(method, k, metric)] = array with one number per user. Metrics: 'll' and 'ac' on ALL the user's test votes,
    'll20' and 'ac20' on only the first 20 test votes. conf[k] = confidence of each user's type assignment."""
    N = len(users); d = S["Z"].shape[1]
    vals = {(m, k_, s): np.full(N, np.nan) for m in METHODS for k_ in k_grid for s in ["ll", "ac", "ll20", "ac20"]}
    conf = {k_: np.zeros(N) for k_ in k_grid}
    art_c = make_art(S, w_global, W, lam_cluster)
    art_g, art_u = make_variant(S, w_global, w_global, lam_global), make_variant(S, w_global, np.zeros(d), lam_user)
    base_g, base_u = personalize.init_user(art_g, 0), personalize.init_user(art_u, 0)

    def put(method, k_, i, ll_ac, ll_ac20):
        vals[(method, k_, "ll")][i], vals[(method, k_, "ac")][i] = ll_ac
        vals[(method, k_, "ll20")][i], vals[(method, k_, "ac20")][i] = ll_ac20

    for i, u in enumerate(users):
        test = u["test"]
        for k_ in k_grid:
            r = u["pool"][:k_]; zr, yr = S["Z"][r], S["Y"][r]
            vals[("longer", k_, "ac")][i], vals[("longer", k_, "ac20")][i] = longer_acc(S, test), longer_acc(S, test[:20])
            put("global", k_, i, score_rows(S, w_global, test), score_rows(S, w_global, test[:20]))
            put("prompt_type", k_, i, score_pertype(S, W, test), score_pertype(S, W, test[:20]))
            t_id, cf = user_type(art_c, u, k_)
            conf[k_][i] = cf
            put("type_only", k_, i, score_rows(S, W[t_id], test), score_rows(S, W[t_id], test[:20]))
            w_cu = personalize.update_user(art_c, personalize.init_user(art_c, t_id), zr, yr)["w"]
            put("cluster_update", k_, i, score_rows(S, w_cu, test), score_rows(S, w_cu, test[:20]))
            w_gu = personalize.update_user(art_g, base_g, zr, yr)["w"]
            put("global_update", k_, i, score_rows(S, w_gu, test), score_rows(S, w_gu, test[:20]))
            w_uo = personalize.update_user(art_u, base_u, zr, yr)["w"]
            put("user_only", k_, i, score_rows(S, w_uo, test), score_rows(S, w_uo, test[:20]))
    return vals, conf


# ------------------------------------------------------------------------------------------------ bootstrap
def make_boot(garr, B=1000, seed=123):
    """Resampling indices drawn ONCE (users resampled with replacement inside each group), so paired comparisons are consistent."""
    rng = np.random.default_rng(seed); N = len(garr)
    gidx = {g: np.where(garr == g)[0] for g in GROUP_ORDER}
    return {"N": N, "B": B, "GIDX": gidx, "BOOT": {g: rng.integers(0, len(gidx[g]), size=(B, len(gidx[g]))) for g in GROUP_ORDER},
            "BOOT_ALL": rng.integers(0, N, size=(B, N))}


def boot_stats(v, bt):
    """For a per-user array v: {group: (mean, low, high)} for each group, plus 'macro' (primary) and 'all_users' (cross-check).
    Intervals are the 2.5th and 97.5th percentiles over the resamples."""
    if np.isnan(v).any():
        nan = (np.nan, np.nan, np.nan)
        return {g: nan for g in GROUP_ORDER + ["macro", "all_users"]}
    out, gb = {}, {}
    for g in GROUP_ORDER:
        vg = v[bt["GIDX"][g]]
        bs = vg[bt["BOOT"][g]].mean(axis=1)
        out[g] = (float(vg.mean()), *[float(x) for x in np.percentile(bs, [2.5, 97.5])])
        gb[g] = bs
    mb = np.mean([gb[g] for g in GROUP_ORDER], axis=0)
    out["macro"] = (float(np.mean([out[g][0] for g in GROUP_ORDER])), *[float(x) for x in np.percentile(mb, [2.5, 97.5])])
    ab = v[bt["BOOT_ALL"]].mean(axis=1)
    out["all_users"] = (float(v.mean()), *[float(x) for x in np.percentile(ab, [2.5, 97.5])])
    return out


def build_curve(vals, bt, users, split, seed, model_version, k_grid=K_GRID):
    """curve table in the README schema (plus two log-loss interval columns)."""
    garr = np.array([u["group"] for u in users]); n_test = np.array([len(u["test"]) for u in users]); N = len(users)
    rows = []
    for m in METHODS:
        for k_ in k_grid:
            sa, sl = boot_stats(vals[(m, k_, "ac")], bt), boot_stats(vals[(m, k_, "ll")], bt)
            for g in GROUP_ORDER + ["macro", "all_users"]:
                idx = bt["GIDX"][g] if g in bt["GIDX"] else np.arange(N)
                rows.append({"method": m, "k": k_, "group": g, "accuracy": sa[g][0], "logloss": sl[g][0], "n_users": len(idx),
                             "n_test_votes": int(n_test[idx].sum()), "ci_low": sa[g][1], "ci_high": sa[g][2],
                             "logloss_ci_low": sl[g][1], "logloss_ci_high": sl[g][2], "split": split, "seed": seed, "model_version": model_version})
    return pd.DataFrame(rows)


def build_diffs(vals, bt, pairs=PAIRS, k_grid=K_GRID, metrics_suffix=""):
    """Paired differences between methods (same users, same test votes). suffix '' = all test votes, '20' = first 20 only."""
    rows = []
    for a_, b_ in pairs:
        for k_ in k_grid:
            for metric, key in [("accuracy", "ac" + metrics_suffix), ("logloss", "ll" + metrics_suffix)]:
                st = boot_stats(vals[(a_, k_, key)] - vals[(b_, k_, key)], bt)
                for g in GROUP_ORDER + ["macro", "all_users"]:
                    rows.append({"comparison": f"{a_} minus {b_}", "k": k_, "metric": metric, "group": g, "diff": st[g][0],
                                 "ci_low": st[g][1], "ci_high": st[g][2], "excludes_zero": bool(st[g][1] > 0 or st[g][2] < 0)})
    return pd.DataFrame(rows)


def minimal_k_rules(diffs, a, b, metric="accuracy", group="macro"):
    """Three readings of 'minimal k' for the difference a minus b (k > 0 only; None = no such k in the grid):
       ci_first   : the smallest k whose 95% interval is entirely above 0 (the README rule);
       ci_stays   : the smallest k whose interval is above 0 AND stays above 0 for every larger k tested (the stricter rule);
       point_first: the first k where the point estimate is above 0 (secondary, matches 'higher accuracy' wording)."""
    d = diffs[(diffs.comparison == f"{a} minus {b}") & (diffs.metric == metric) & (diffs.group == group) & (diffs.k > 0)].sort_values("k")
    ks, lo, pt = d.k.tolist(), d.ci_low.to_numpy(), d["diff"].to_numpy()
    return {"ci_first": next((int(k_) for k_, l in zip(ks, lo) if l > 0), None),
            "ci_stays": next((int(ks[i]) for i in range(len(ks)) if (lo[i:] > 0).all()), None),
            "point_first": next((int(k_) for k_, p in zip(ks, pt) if p > 0), None)}


def subset_vals(vals, mask):
    """The same results restricted to a subset of users (for sensitivity runs). mask: boolean array over users."""
    return {key: v[mask] for key, v in vals.items()}


# ------------------------------------------------------------------------------------------------ loading
def load_setup(OUT, find_file, extra=None):
    """Build the setup dict S from the shared project files.
    extra=None gives the 6-feature set. extra={"f32": array (n_all, 32) aligned with features_raw.parquet, "scale": array (32,)} gives 6 + 32 = 38 features:
    the 32 columns are already standardized (divided by svd32_scale); `scale` is only recorded in the scaler for the model files."""
    import json
    feat = pd.read_parquet(OUT / "features_raw.parquet")
    keep = feat.winner.isin(["model_a", "model_b"]).to_numpy()
    dec = feat[keep].reset_index(drop=True)
    scaler6 = json.load(open(OUT / "global_model" / "scaler.json"))
    names = ["words", "headers", "bullets", "bold", "code", "refusal"]
    def side(prefix):
        X = dec[[f"{prefix}_{n}" for n in names]].to_numpy(dtype=float).copy()
        X[:, :5] = np.log1p(X[:, :5])
        return X
    Z = (side("a") - side("b")) / np.asarray(scaler6["scale"], dtype=float)
    scaler = {"feature_names": list(scaler6["feature_names"]), "scale": [float(x) for x in scaler6["scale"]]}
    if extra is not None:
        f32 = np.asarray(extra["f32"], dtype=float)
        if f32.shape[0] != len(feat):
            raise ValueError("the 32-number features must have one row per row of features_raw.parquet")
        Z = np.hstack([Z, f32[keep]])
        scaler = {"feature_names": scaler["feature_names"] + [f"emb_svd_{i}" for i in range(32)],
                  "scale": scaler["scale"] + [float(x) for x in np.asarray(extra["scale"], dtype=float)]}
    split = dec.split.to_numpy()
    cl = pd.read_parquet(find_file("clusters.parquet")).set_index("id")["cluster"]
    centers = np.load(find_file("centers.npy"))
    labels = {}
    p_sum = find_file("cluster_summary.csv")
    if p_sum is not None:
        labels = {str(int(r.cluster)): str(r.label).replace("Genrating", "Generating") for r in pd.read_csv(p_sum).itertuples()}
    ei = pd.read_parquet(find_file("embedding_index.parquet"))
    return {"feat": feat, "keep": keep, "dec": dec, "Z": Z, "Y": (dec.winner == "model_a").to_numpy(dtype=float),
            "C": cl.loc[dec["id"]].to_numpy().astype(int), "trn": split == "train", "va": split == "validation", "te": split == "test",
            "centers": centers, "emb": np.load(find_file("embeddings.npy")), "emb_row_of": ei.set_index("id")["emb_row"],
            "row_of": pd.Series(np.arange(len(dec)), index=dec["id"]), "sess": pd.factorize(dec["evaluation_session_id"].to_numpy())[0],
            "a_words": dec.a_words.to_numpy(), "b_words": dec.b_words.to_numpy(), "scaler": scaler, "labels": labels}


def session_boot_ci(values, sess, B=1000, seed=7):
    """Mean of per-vote `values` with a 95% interval from resampling SESSIONS (votes of one session stay together). Returns (mean, low, high)."""
    values = np.asarray(values, dtype=float)
    df = pd.DataFrame({"v": values, "s": sess}).groupby("s").v.agg(["sum", "count"])
    sums, counts = df["sum"].to_numpy(), df["count"].to_numpy()
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(sums), size=(B, len(sums)))
    means = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
