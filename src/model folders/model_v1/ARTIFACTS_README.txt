model_v1: final model (frozen). Load with personalize.load_artifacts(this folder).
w_global.npy (6,), w_clusters.npy (9, 6), centers.npy (9, 384), scaler.json, config.json, manifest.json.
Feature order: log_words, log_headers, log_bullets, log_bold, log_code, refusal.
Typing: assign_type(artifacts, prompt_embeddings) -> (type_id, confidence). Recommended use: type each pair from its own prompt.
In the week-2 experiments, updating from a user's votes did not beat the starting weights at any k from 0 to 20.
