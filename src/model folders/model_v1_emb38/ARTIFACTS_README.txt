model_v1_emb38: the 38-feature model (frozen). Load with personalize.load_artifacts(this folder).
w_global.npy (38,), w_clusters.npy (9, 38), centers.npy (9, 384), scaler.json (38 names and scales), config.json, manifest.json.
svd32_components.npy (32, 384) and svd32_scale.npy (32,) are the featurizer for the demo pairs (offline, numpy only).
Per response: [6 style numbers] + [response embedding @ svd32_components.T]. dx = scale_dx(pair_features(A, B), scaler).
Typing: assign_type(artifacts, prompt_embeddings) -> (type_id, confidence). Recommended use: type each pair from its own prompt.
