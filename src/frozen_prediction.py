"""Hidden prediction for the demo, using the frozen six-feature model (model_v1).

Nothing is trained or re-clustered here. The model files are only loaded:
- w_clusters.npy : one set of 6 weights for each of the nine question types
- scaler.json : the 6 numbers the feature differences are divided by

How it predicts which of two responses the user will prefer:
1. response_features turns each response text into 6 numbers (no sentence transformer needed)
2. pair_features subtracts them: features(A) minus features(B)
3. scale_dx divides that difference by the frozen scale numbers
4. predict applies the cluster's frozen weights and the logistic function
"""
import os
from functools import lru_cache

from src.features import response_features
from src.personalize import load_artifacts, pair_features, scale_dx, init_user, predict

MODEL_DIR = os.environ.get("MODEL_DIR", "src/model_folders/model_v1") # run the app from the repo's top folder; MODEL_DIR can point to another copy for testing


@lru_cache(maxsize=1)
def _artifacts():
    """Load the frozen model files once and reuse them on every call."""
    return load_artifacts(MODEL_DIR)


def predict_model_frozen(cluster_id, responses):
    """Return the name of the model whose response is predicted to win, or None.

    cluster_id : the chat's cluster number, 0 to 8 (from classify_session)
    responses : dict of {model name: response text}, as returned by get_llm_responses
    """
    items = responses # an artifact lol
    if len(items) < 2: # need two responses to compare
        return None
    (model_a, text_a), (model_b, text_b) = items[:2]

    art = _artifacts()
    dx_raw = pair_features(response_features(text_a), response_features(text_b)) # A minus B
    dx = scale_dx(dx_raw, art["scaler"]) # divide by the frozen scale
    user = init_user(art, int(cluster_id)) # this cluster's frozen weights
    p_a = predict(user, dx) # chance that A is preferred
    return model_a if p_a >= 0.5 else model_b

