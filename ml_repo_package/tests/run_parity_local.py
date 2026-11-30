# Check a model folder against parity_cases.json:  python run_parity_local.py <artifacts_folder> <parity_cases.json>
import json, sys
import numpy as np
import personalize                       # arena/src/personalize.py must be importable

def run(art, cases_file):
    spec = json.load(open(cases_file)); tol = spec["tolerance"]; worst = 0.0
    for c in spec["cases"]:
        i, e = c["inputs"], c["expected"]
        dx = personalize.scale_dx(personalize.pair_features(i["a_raw_next"], i["b_raw_next"]), art["scaler"])
        t, conf = personalize.assign_type(art, i["prompt_embs"])
        u = personalize.update_user(art, personalize.init_user(art, t), i["dx_list"], i["y_list"])
        got = {"dx_next": dx.tolist(), "confidence": conf, "w": u["w"].tolist(), "p_A_next": personalize.predict(u, dx), "p_A_next_swapped": personalize.predict(u, -dx)}
        assert t == e["type_id"], c["name"] + ": type_id differs"
        for k, v in got.items():
            worst = max(worst, float(np.max(np.abs(np.asarray(v) - np.asarray(e[k])))))
    return worst, tol

if __name__ == "__main__":
    art = personalize.load_artifacts(sys.argv[1])
    worst, tol = run(art, sys.argv[2])
    print("largest difference:", worst, "| tolerance:", tol, "->", "PASS" if worst <= tol else "FAIL")
