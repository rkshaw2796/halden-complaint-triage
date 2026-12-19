import hashlib
import json
from pathlib import Path

import mlflow
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


DESKS = [
    "Credit reporting",
    "Debt collection",
    "Cards",
    "Bank and transfers",
    "Mortgage",
    "Student loan",
    "Vehicle loan",
    "Other lending",
]
SEED = 20261201


def misroutes_per_1000(y_true, y_pred):
    return int(round((1 - accuracy_score(y_true, y_pred)) * 1000))


def run_experiment(name, data, class_weight=None, ngram_range=(1, 1), c_value=1.0):
    train = data[data["split"] == "train"]
    test = data[data["split"] == "test"]

    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=ngram_range, sublinear_tf=True)),
            (
                "clf",
                LogisticRegression(
                    class_weight=class_weight,
                    C=c_value,
                    max_iter=1000,
                    random_state=SEED,
                ),
            ),
        ]
    )

    model.fit(train["narrative"], train["desk"])
    predictions = model.predict(test["narrative"])
    metrics = {
        "accuracy": accuracy_score(test["desk"], predictions),
        "macro_f1": f1_score(test["desk"], predictions, average="macro"),
    }

    with mlflow.start_run(run_name=name):
        mlflow.log_params(
            {
                "ngram_range": str(ngram_range),
                "class_weight": str(class_weight),
                "C": c_value,
                "tfidf_sublinear_tf": True,
                "split_seed": SEED,
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, name="model")
        matrix = confusion_matrix(test["desk"], predictions, labels=DESKS)
        pd.DataFrame(matrix, index=DESKS, columns=DESKS).to_csv(
            f"mlflow/{name}_confusion.csv"
        )
        mlflow.log_artifact(f"mlflow/{name}_confusion.csv")

    return model, metrics, predictions, test


def main():
    base = Path(__file__).resolve().parent
    data = pd.read_csv(base / "halden_data_pack" / "halden_sample.csv")
    data["narrative"] = data["narrative"].fillna("")

    desk_counts = data["desk"].value_counts(normalize=True).sort_values(ascending=False)
    median_length = data["narrative"].str.len().median()
    p99_length = data["narrative"].str.len().quantile(0.99)
    xxxx_share = data["narrative"].str.contains("XXXX", regex=False).mean()
    duplicate_openings = data["narrative"].str[:60].duplicated(keep=False).sum()
    majority_desk = desk_counts.index[0]
    majority_accuracy = float(desk_counts.iloc[0])

    train_idx, test_idx = train_test_split(
        data.index,
        test_size=0.20,
        random_state=SEED,
        stratify=data["desk"],
    )
    data["split"] = "train"
    data.loc[test_idx, "split"] = "test"

    audit = {
        "row_count": int(len(data)),
        "desk_share": {key: float(value) for key, value in desk_counts.to_dict().items()},
        "majority_desk": majority_desk,
        "majority_desk_accuracy": majority_accuracy,
        "median_narrative_length": float(median_length),
        "p99_narrative_length": float(p99_length),
        "xxxx_share": float(xxxx_share),
        "narratives_sharing_first_60_characters": int(duplicate_openings),
    }

    (base / "artifacts").mkdir(exist_ok=True)
    (base / "mlflow").mkdir(exist_ok=True)
    (base / "artifacts" / "audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )

    mlflow.set_tracking_uri(f"sqlite:///{base / 'mlflow.db'}")
    mlflow.set_experiment("halden-complaint-routing")

    experiments = [
        ("classical_baseline", None, (1, 1), 1.0),
        ("classical_balanced", "balanced", (1, 1), 1.0),
        ("classical_bigrams", None, (1, 2), 1.0),
        ("classical_stronger_regularization", None, (1, 1), 0.5),
    ]
    results = {}
    trained_models = {}
    for name, weight, ngrams, c_value in experiments:
        model, metrics, predictions, test = run_experiment(
            name, data, weight, ngrams, c_value
        )
        trained_models[name] = model
        results[name] = {
            **metrics,
            "misroutes_per_1000": misroutes_per_1000(test["desk"], predictions),
        }

    winner_name = max(results, key=lambda name: results[name]["macro_f1"])
    winner = trained_models[winner_name]

    eval40 = pd.read_csv(base / "eval40.csv")
    eval40["narrative"] = eval40["narrative"].fillna("")
    eval40_predictions = winner.predict(eval40["narrative"])
    classical_eval40 = {
        "accuracy": float(accuracy_score(eval40["desk"], eval40_predictions)),
        "macro_f1": float(f1_score(eval40["desk"], eval40_predictions, average="macro")),
        "misroutes_per_1000": misroutes_per_1000(eval40["desk"], eval40_predictions),
    }
    eval40_output = eval40[["complaint_id", "desk"]].copy()
    eval40_output["classical_prediction"] = eval40_predictions
    eval40_output.to_csv(base / "artifacts" / "classical_eval40_predictions.csv", index=False)
    with mlflow.start_run(run_name="classical_eval40"):
        mlflow.log_params({"model": winner_name, "split_seed": SEED})
        mlflow.log_metrics(
            {
                "eval40_accuracy": classical_eval40["accuracy"],
                "eval40_macro_f1": classical_eval40["macro_f1"],
                "eval40_misroutes_per_1000": classical_eval40["misroutes_per_1000"],
            }
        )
        mlflow.log_artifact(str(base / "artifacts" / "classical_eval40_predictions.csv"))

    drift = pd.read_csv(base / "halden_data_pack" / "drift_window.csv")
    drift_predictions = winner.predict(drift["narrative"].fillna(""))
    drift_metrics = {
        "accuracy": float(accuracy_score(drift["desk"], drift_predictions)),
        "macro_f1": float(f1_score(drift["desk"], drift_predictions, average="macro")),
        "misroutes_per_1000": misroutes_per_1000(drift["desk"], drift_predictions),
        "desk_share": {
            key: float(value)
            for key, value in drift["desk"].value_counts(normalize=True).to_dict().items()
        },
        "median_narrative_length": float(drift["narrative"].str.len().median()),
    }

    baseline = results["classical_baseline"]
    comparison = {
        "audit": audit,
        "experiments": results,
        "winner": winner_name,
        "classical_eval40": classical_eval40,
        "drift": drift_metrics,
        "baseline_held_out": baseline,
    }
    llm_path = base / "artifacts" / "llm_results.json"
    if llm_path.exists():
        llm_output = json.loads(llm_path.read_text(encoding="utf-8"))
        llm_by_id = {
            str(item["complaint_id"]): item["mapped_answer"]
            for item in llm_output["results"]
        }
        llm_predictions = [
            llm_by_id[str(complaint_id)] for complaint_id in eval40["complaint_id"]
        ]
        comparison["eval40_comparison"] = {
            "classical": classical_eval40,
            "llm": {
                "accuracy": float(accuracy_score(eval40["desk"], llm_predictions)),
                "macro_f1": float(
                    f1_score(
                        eval40["desk"],
                        llm_predictions,
                        labels=DESKS,
                        average="macro",
                        zero_division=0,
                    )
                ),
                "misroutes_per_1000": misroutes_per_1000(
                    eval40["desk"], llm_predictions
                ),
            },
            "note": "Both routers are scored on the same personal eval-40.",
        }
    (base / "artifacts" / "classical_results.json").write_text(
        json.dumps(comparison, indent=2), encoding="utf-8"
    )

    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
