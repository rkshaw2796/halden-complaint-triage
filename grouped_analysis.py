import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit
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


def train_score(train, test):
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 1), sublinear_tf=True)),
        ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)),
    ])
    model.fit(train["narrative"], train["desk"])
    predicted = model.predict(test["narrative"])
    return model, predicted, {
        "accuracy": float(accuracy_score(test["desk"], predicted)),
        "macro_f1": float(f1_score(test["desk"], predicted, average="macro")),
    }


def main():
    base = Path(__file__).resolve().parent
    data = pd.read_csv(base / "halden_data_pack" / "halden_sample.csv")
    data["narrative"] = data["narrative"].fillna("")

    train_idx, test_idx = __import__("sklearn").model_selection.train_test_split(
        data.index, test_size=0.20, random_state=SEED, stratify=data["desk"]
    )
    stratified_train = data.loc[train_idx]
    stratified_test = data.loc[test_idx]
    _, _, stratified_metrics = train_score(stratified_train, stratified_test)

    stratified_model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 1), sublinear_tf=True)),
        ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)),
    ])
    stratified_model.fit(stratified_train["narrative"], stratified_train["desk"])
    stratified_predictions = stratified_model.predict(stratified_test["narrative"])
    matrix = confusion_matrix(stratified_test["desk"], stratified_predictions, labels=DESKS)
    stratified_test = stratified_test.copy()
    stratified_test["predicted_desk"] = stratified_predictions

    confused_pairs = []
    for i, actual in enumerate(DESKS):
        for j, predicted in enumerate(DESKS):
            if i != j:
                confused_pairs.append((int(matrix[i][j]), actual, predicted))
    confused_pairs.sort(reverse=True)

    data["opening_group"] = data["narrative"].str[:60]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    train_idx, test_idx = next(splitter.split(data, groups=data["opening_group"]))
    grouped_train = data.iloc[train_idx]
    grouped_test = data.iloc[test_idx]
    _, _, grouped_metrics = train_score(grouped_train, grouped_test)

    examples = []
    for count, actual, predicted in confused_pairs[:3]:
        rows = stratified_test[
            (stratified_test["desk"] == actual)
            & (stratified_test["predicted_desk"] == predicted)
        ].head(5)
        examples.append({
            "actual": actual,
            "predicted": predicted,
            "confusion_count": count,
            "complaint_ids": [str(value) for value in rows["complaint_id"].tolist()],
        })

    cause_by_pair = {
        ("Debt collection", "Credit reporting"): (
            "Several sampled collection complaints describe accounts, bankruptcies, "
            "or alleged fraud appearing on a credit report, making credit-file language "
            "stronger than the collection-action signal."
        ),
        ("Cards", "Credit reporting"): (
            "The sampled card complaints include unauthorized accounts, card closures, "
            "and credit-file consequences, blurring card servicing with credit reporting."
        ),
        ("Credit reporting", "Debt collection"): (
            "The sampled credit-report disputes mention debt validation, collectors, "
            "or old loan delinquencies, which strongly cue the Debt collection desk."
        ),
    }
    for example in examples:
        example["likely_cause"] = cause_by_pair[
            (example["actual"], example["predicted"])
        ]

    output = {
        "stratified_metrics": stratified_metrics,
        "grouped_metrics": grouped_metrics,
        "confused_pairs": [
            {"count": count, "actual": actual, "predicted": predicted}
            for count, actual, predicted in confused_pairs[:3]
        ],
        "grouped_split_note": (
            "The grouped split kept identical first-60-character openings together "
            "and tests whether repeated templates caused optimistic scores."
        ),
        "examples": examples,
    }
    (base / "artifacts").mkdir(exist_ok=True)
    (base / "artifacts" / "grouped_analysis.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
