"""personalize.py: the model functions from interface_spec.md v1.0.

Pure Python + NumPy (plus json and pathlib), so it runs unchanged inside AWS Lambda.
No scikit-learn, pandas or PyTorch here. No randomness, no network, and no file reads except `load_artifacts`.

Model: P(A preferred) = sigmoid(w . dx), where dx = scaled (features(A) - features(B)). No intercept.

Functions (see interface_spec.md for the full contract):
    pair_features(a_raw, b_raw)                 raw difference of two feature vectors
    scale_dx(dx_raw, scaler)                    divide by the per-feature scale (no mean subtracted)
    load_artifacts(path)                        read the model files from a folder
    assign_type(artifacts, prompt_embs)         nearest cluster center to the mean prompt embedding -> (type_id, confidence)
    init_user(artifacts, type_id)               a new user that starts at the type's prior weights
    update_user(artifacts, user, dx_list, y_list)   refit from the prior and ALL votes so far (never from old weights)
    predict(user, dx)                           probability that response A is preferred
    profile(artifacts, user)                    a readable summary of the user's weights
"""
import json
from pathlib import Path

import numpy as np


# ----------------------------------------------------------------------------------------------
# Basic math helpers
# ----------------------------------------------------------------------------------------------
def sigmoid(z):
    """Turns any number into a probability between 0 and 1. np.clip avoids overflow for very large |z|."""
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def _objective(w, dx, y, w_prior, lam, sw):
    """The quantity fit_logistic minimizes: sum_i sw_i * logloss_i + lam * ||w - w_prior||^2.
    Uses the stable form logloss = log(1 + exp(z)) - y * z (np.logaddexp(0, z) = log(1 + exp(z)) without overflow)."""
    z = dx @ w
    return float(np.sum(sw * (np.logaddexp(0.0, z) - y * z)) + lam * np.sum((w - w_prior) ** 2))


def fit_logistic(dx, y, w_prior, lam, sw=None, w0=None, max_iter=100, tol=1e-9):
    """Find weights w minimizing:  sum_i sw_i * logloss_i  +  lam * ||w - w_prior||^2   (damped Newton's method).

    - dx: (n, d) scaled pair differences. y: (n,) labels in [0, 1] (1 = A preferred; soft labels such as 0.5 are allowed).
    - w_prior: (d,) the weights we are pulled toward. lam: pull strength (must be > 0). A big lam trusts the prior,
      a small lam trusts the votes.
    - sw: optional per-vote weights (used by bootstrap code; None = every vote counts once).
    - w0: optional starting point (a warm start; None = start at w_prior).
    - Newton's method: repeatedly use the slope (gradient) and curvature (Hessian) of the loss to jump close to the minimum.
    - DAMPED: if a full Newton step would not lower the objective (this can happen far from the minimum, for example with a
      badly placed prior and a tiny lam), the step is halved until it does. This guarantees the fit cannot blow up.
      Because the objective has exactly one minimum (lam > 0), the answer is the same as with undamped Newton whenever that converges.
    - No intercept (decision D1).
    """
    if not lam > 0:
        raise ValueError("lam must be > 0")
    dx = np.asarray(dx, dtype=float)
    y = np.asarray(y, dtype=float)
    w_prior = np.asarray(w_prior, dtype=float)
    sw = np.ones(len(y)) if sw is None else np.asarray(sw, dtype=float)
    w = np.array(w_prior if w0 is None else w0, dtype=float)
    if len(y) == 0:                                   # no votes: the answer is the prior (or the start point)
        return w
    d = dx.shape[1]
    f = _objective(w, dx, y, w_prior, lam, sw)        # current value of the objective
    for _ in range(max_iter):
        p = sigmoid(dx @ w)                                                         # current predicted P(A wins)
        grad = dx.T @ (sw * (p - y)) + 2.0 * lam * (w - w_prior)                    # slope of the objective
        hess = (dx * (sw * p * (1 - p))[:, None]).T @ dx + 2.0 * lam * np.eye(d)    # curvature of the objective
        step = np.linalg.solve(hess, grad)                                          # the full Newton step
        t = 1.0                                                                     # how much of the step we take
        for _ in range(40):                                                         # halve the step until the objective drops
            w_new = w - t * step
            f_new = _objective(w_new, dx, y, w_prior, lam, sw)
            if np.isfinite(f_new) and f_new <= f:
                break
            t *= 0.5
        else:                                                                       # no decrease found: we are at the minimum
            break
        w, f = w_new, f_new
        if np.max(np.abs(t * step)) < tol:                                          # converged
            break
    return w


# ----------------------------------------------------------------------------------------------
# Spec functions
# ----------------------------------------------------------------------------------------------
def pair_features(a_raw, b_raw):
    """dx_raw = features(A) - features(B), shape (d,). Inputs are the 6-number vectors of the two responses."""
    a_raw = np.asarray(a_raw, dtype=float)
    b_raw = np.asarray(b_raw, dtype=float)
    if a_raw.shape != b_raw.shape or a_raw.ndim != 1:
        raise ValueError("a_raw and b_raw must be 1-D arrays of the same length")
    return a_raw - b_raw


def scale_dx(dx_raw, scaler):
    """dx = dx_raw / scale. `scaler` has 'feature_names' and 'scale' (one positive number per feature).
    Only scaling, no mean is subtracted (decision D1)."""
    scale = np.asarray(scaler["scale"], dtype=float)
    dx_raw = np.asarray(dx_raw, dtype=float)
    if dx_raw.shape[-1] != scale.shape[0]:
        raise ValueError("dx_raw has the wrong number of features")
    return dx_raw / scale


def load_artifacts(path):
    """Read the model files from a folder and check their shapes.

    Files: w_global.npy (d,), w_clusters.npy (K, d), centers.npy (K, e), scaler.json, config.json.
    Returns a dict with keys w_global, w_clusters, centers, scaler, config.
    Raises FileNotFoundError if a file is missing and ValueError if shapes or config keys disagree.
    """
    p = Path(path)
    w_global = np.load(p / "w_global.npy")
    w_clusters = np.load(p / "w_clusters.npy")
    centers = np.load(p / "centers.npy")
    with open(p / "scaler.json") as f:
        scaler = json.load(f)
    with open(p / "config.json") as f:
        config = json.load(f)
    d = w_global.shape[0]
    if w_global.ndim != 1:
        raise ValueError("w_global must be 1-D")
    if w_clusters.ndim != 2 or w_clusters.shape[1] != d:
        raise ValueError("w_clusters must have shape (K, d)")
    if centers.ndim != 2 or centers.shape[0] != w_clusters.shape[0]:
        raise ValueError("centers must have shape (K, e) with the same K as w_clusters")
    if len(scaler["feature_names"]) != d or len(scaler["scale"]) != d:
        raise ValueError("scaler.json does not match the number of features")
    if "lam_update" not in config:
        raise ValueError("config.json must contain lam_update")
    return {"w_global": w_global, "w_clusters": w_clusters, "centers": centers, "scaler": scaler, "config": config}


def assign_type(artifacts, prompt_embs):
    """Pick the user's type: the cluster center nearest (Euclidean distance) to the MEAN of the prompt embeddings.

    prompt_embs: (n, e) with n >= 1, one embedding per vote seen so far.
    Returns (type_id, confidence). confidence = 1 - d1/d2, where d1 and d2 are the distances to the nearest and the
    second-nearest centers (0 if d2 = 0). It is NOT a probability. With one cluster it returns (0, 0.0).
    """
    embs = np.asarray(prompt_embs, dtype=float)
    centers = artifacts["centers"]
    if embs.ndim != 2 or embs.shape[0] < 1:
        raise ValueError("prompt_embs must have shape (n, e) with n >= 1")
    if embs.shape[1] != centers.shape[1]:
        raise ValueError("embedding size does not match the centers")
    mean = embs.mean(axis=0)                                  # the average prompt of the votes seen so far
    dist = np.linalg.norm(centers - mean, axis=1)             # distance from the mean to every center
    if len(dist) == 1:
        return 0, 0.0
    order = np.argsort(dist)                                  # centers from nearest to farthest
    d1, d2 = float(dist[order[0]]), float(dist[order[1]])
    conf = 0.0 if d2 == 0 else float(1.0 - d1 / d2)
    return int(order[0]), conf


def init_user(artifacts, type_id):
    """A new user: the type's prior weights and zero votes. `w` is a copy, so later edits do not touch the artifacts."""
    type_id = int(type_id)
    if not 0 <= type_id < artifacts["w_clusters"].shape[0]:
        raise ValueError("type_id out of range")
    return {"type_id": type_id, "w": artifacts["w_clusters"][type_id].copy(), "n_votes": 0}


def update_user(artifacts, user, dx_list, y_list):
    """Refit the user's weights from the type's prior and ALL votes so far.

    - The result depends only on the prior and the votes passed in. It never starts from user["w"], so calling it twice
      with the same inputs gives the same answer (idempotent). This is what makes retries safe in the cloud app.
    - With zero votes it returns the prior unchanged.
    - dx_list: (n, d) scaled differences. y_list: n labels (1 if A preferred, soft labels such as 0.5 allowed in fitting).
    - The pull strength is artifacts["config"]["lam_update"].
    """
    prior = artifacts["w_clusters"][user["type_id"]]
    d = prior.shape[0]
    y = np.asarray(y_list, dtype=float)
    dx = np.asarray(dx_list, dtype=float).reshape(-1, d) if len(y) > 0 else np.zeros((0, d))
    if dx.shape[0] != y.shape[0]:
        raise ValueError("dx_list and y_list must have the same length")
    lam = float(artifacts["config"]["lam_update"])
    if len(y) == 0:
        w = prior.copy()                                        # k = 0: exactly the prior
    else:
        w = fit_logistic(dx, y, prior, lam)                     # regularized fit toward the prior
    return {"type_id": user["type_id"], "w": w, "n_votes": int(len(y))}


def predict(user, dx):
    """P(A preferred) = sigmoid(w . dx) for one scaled difference dx, shape (d,). Swapping A and B (dx -> -dx) gives 1 - p."""
    return float(sigmoid(np.dot(user["w"], np.asarray(dx, dtype=float))))


def profile(artifacts, user):
    """A readable summary: type id and label, per-feature weights, difference from the global weights, number of votes."""
    names = artifacts["scaler"]["feature_names"]
    w = user["w"]
    labels = artifacts["config"].get("type_labels", {})          # optional mapping: type id (as text) -> name
    return {
        "type_id": int(user["type_id"]),
        "type_label": labels.get(str(user["type_id"]), f"Type {user['type_id']}"),
        "weights": {n: float(x) for n, x in zip(names, w)},
        "delta_vs_global": {n: float(x) for n, x in zip(names, w - artifacts["w_global"])},
        "n_votes": int(user["n_votes"]),
    }
