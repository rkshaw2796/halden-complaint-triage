"""Bonus: hybrid router.

The classical router handles every complaint it is confident about. Only the
complaints where its top class probability is below a threshold go to the LLM.
This script makes no provider calls: it reuses the saved eval-40 LLM answers in
artifacts/llm_results.json.

The threshold is chosen on the held-out split (how much traffic would go to the
LLM and how accurate the classical router is on the confident part), not on
eval-40, so the eval-40 result is not tuned on itself.
"""

import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from halden_project import DESKS, SEED, misroutes_per_1000

THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9]
CHOSEN_THRESHOLD = 0.7


def score(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=DESKS, average="macro", zero_division=0)
        ),
        "misroutes_per_1000": misroutes_per_1000(y_true, y_pred),
    }


def main():
    base = Path(__file__).resolve().parent
    data = pd.read_csv(base / "halden_data_pack" / "halden_sample.csv")
    data["narrative"] = data["narrative"].fillna("")
    train_idx, test_idx = train_test_split(
        data.index, test_size=0.20, random_state=SEED, stratify=data["desk"]
    )
    train, test = data.loc[train_idx], data.loc[test_idx]

    # Same settings as the winning classical_baseline run.
    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 1), sublinear_tf=True)),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)),
        ]
    )
    model.fit(train["narrative"], train["desk"])

    # Held-out split: how accurate is the classical router when it is sure vs unsure?
    test_proba = model.predict_proba(test["narrative"])
    test_conf = test_proba.max(axis=1)
    test_pred = model.classes_[test_proba.argmax(axis=1)]
    held_out = []
    for t in THRESHOLDS:
        sure = test_conf >= t
        held_out.append(
            {
                "threshold": t,
                "share_sent_to_llm": float((~sure).mean()),
                "classical_accuracy_when_sure": float(
                    (test_pred[sure] == test["desk"].values[sure]).mean()
                ),
                "classical_accuracy_when_unsure": float(
                    (test_pred[~sure] == test["desk"].values[~sure]).mean()
                )
                if (~sure).any()
                else None,
            }
        )

    # Eval-40: combine classical predictions with the saved LLM answers.
    eval40 = pd.read_csv(base / "eval40.csv")
    eval40["narrative"] = eval40["narrative"].fillna("")
    llm = json.loads((base / "artifacts" / "llm_results.json").read_text(encoding="utf-8"))
    llm_by_id = {str(r["complaint_id"]): r["mapped_answer"] for r in llm["results"]}
    llm_pred = np.array([llm_by_id[str(c)] for c in eval40["complaint_id"]])

    proba = model.predict_proba(eval40["narrative"])
    conf = proba.max(axis=1)
    classical_pred = model.classes_[proba.argmax(axis=1)]
    y = eval40["desk"].values

    eval40_rows = []
    for t in THRESHOLDS:
        unsure = conf < t
        hybrid_pred = np.where(unsure, llm_pred, classical_pred)
        eval40_rows.append(
            {"threshold": t, "llm_calls": int(unsure.sum()), **score(y, hybrid_pred)}
        )

    chosen = next(r for r in eval40_rows if r["threshold"] == CHOSEN_THRESHOLD)
    output = {
        "chosen_threshold": CHOSEN_THRESHOLD,
        "held_out_confidence_split": held_out,
        "eval40": {
            "classical_only": {"llm_calls": 0, **score(y, classical_pred)},
            "llm_only": {"llm_calls": len(y), **score(y, llm_pred)},
            "hybrid_by_threshold": eval40_rows,
            "hybrid_chosen": chosen,
        },
        "note": (
            "LLM answers are the saved eval-40 answers; no new provider calls. "
            "Eval-40 has 40 complaints, so differences of one or two complaints are noise."
        ),
    }
    (base / "artifacts" / "hybrid_results.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )

    mlflow.set_tracking_uri(f"sqlite:///{base / 'mlflow.db'}")
    mlflow.set_experiment("halden-complaint-routing")
    with mlflow.start_run(run_name="hybrid_eval40"):
        mlflow.log_params(
            {"classical_model": "classical_baseline", "threshold": CHOSEN_THRESHOLD, "split_seed": SEED}
        )
        mlflow.log_metrics(
            {
                "accuracy": chosen["accuracy"],
                "macro_f1": chosen["macro_f1"],
                "misroutes_per_1000": chosen["misroutes_per_1000"],
                "llm_calls": chosen["llm_calls"],
            }
        )
        mlflow.log_artifact(str(base / "artifacts" / "hybrid_results.json"))

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
