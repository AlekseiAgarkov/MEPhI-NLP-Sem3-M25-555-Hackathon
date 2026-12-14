import argparse
import csv
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import hstack
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.components.sentiment import (
    FEATURES,
    LABELS,
    MODEL_FEATURES,
    MODEL_FORMAT,
    MODEL_PATH,
    SentimentClassifier,
    build_vectorizer,
    feature_text,
)
from src.config import SEED
from src.data.sentiment_data import (
    AUDIT_SIZE,
    AUDIT_WINDOW,
    LATE_AUDIT_WINDOW,
    SENTIMENT_DIR,
    WINDOWS,
    late_audit_ids,
    load_customer_dialogues,
    sentiment_split,
)

QWEN_LABELS = SENTIMENT_DIR / "qwen_labels.csv"
DEVELOPMENT_REVIEW = SENTIMENT_DIR / "development_labels.csv"
AUDIT_LABELS = SENTIMENT_DIR / "audit_labels.csv"
REPORT_PATH = SENTIMENT_DIR / "report.json"


def read_labels(path, dialogues, splits=None):
    labels = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"conversation_id", "n_turns", "label"}.issubset(
            reader.fieldnames or ()
        ):
            raise ValueError(f"{path}: expected conversation_id, n_turns and label")
        for row in reader:
            cid, window = row["conversation_id"], int(row["n_turns"])
            label = row["label"].strip().lower()
            key = cid, window
            if (
                key in labels
                or not 1 <= window <= max(WINDOWS)
                or window > len(dialogues.get(cid, ()))
                or label not in LABELS
                or (splits is not None and splits[cid] != "audit")
            ):
                raise ValueError(
                    f"{path}:{reader.line_num}: invalid or duplicate label for {key}"
                )
            labels[key] = label
    return dict(sorted(labels.items()))


def subset(labels, splits, name):
    return {key: label for key, label in labels.items() if splits[key[0]] == name}


def row_counts(labels):
    counts = Counter(labels)
    return {label: counts[label] for label in LABELS}


def audit_labels(path, dialogues, splits):
    labels = read_labels(path, dialogues, splits)
    if sum(window == AUDIT_WINDOW for _, window in labels) != AUDIT_SIZE:
        raise ValueError(
            f"{path}: all {AUDIT_SIZE} fixed audit dialogues at n={AUDIT_WINDOW} required"
        )
    return labels


def metrics(truth, predicted):
    precision, recall, f1, support = precision_recall_fscore_support(
        truth,
        predicted,
        labels=LABELS,
        zero_division=0,
    )
    return {
        "n": len(truth),
        "macro_f1": float(f1.mean()),
        "accuracy": float(np.mean(np.asarray(truth) == predicted)),
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(LABELS)
        },
        "confusion_matrix": confusion_matrix(truth, predicted, labels=LABELS).tolist(),
    }


def fit_candidates(dialogues, train, validation):
    train_turns = [dialogues[cid][:n] for cid, n in train]
    validation_turns = [dialogues[cid][:n] for cid, n in validation]
    targets = list(train.values())
    validation_targets = list(validation.values())
    if set(targets) != set(LABELS):
        raise ValueError(
            "Qwen training labels must contain all three sentiment classes"
        )
    per_dialogue = Counter(cid for cid, _ in train)
    weights = np.array([1 / per_dialogue[cid] for cid, _ in train])
    mass = Counter()
    for label, weight in zip(targets, weights):
        mass[label] += weight
    weights *= [sum(mass.values()) / (len(LABELS) * mass[label]) for label in targets]
    majority = Counter(targets).most_common(1)[0][0]
    scores = {"majority": metrics(validation_targets, [majority] * len(validation))}
    models = {}

    vectorizers, train_parts, validation_parts = {}, {}, {}
    for feature in FEATURES:
        vectorizer = build_vectorizer(feature)
        train_matrix = vectorizer.fit_transform(
            [feature_text(t, feature) for t in train_turns]
        )
        val_matrix = vectorizer.transform(
            [feature_text(t, feature) for t in validation_turns]
        )
        vectorizers[feature] = vectorizer
        train_parts[feature] = train_matrix * FEATURES[feature][2]
        validation_parts[feature] = val_matrix * FEATURES[feature][2]

    for name, features in MODEL_FEATURES.items():
        training = hstack([train_parts[feature] for feature in features], format="csr")
        evaluation = hstack(
            [validation_parts[feature] for feature in features], format="csr"
        )
        model = LogisticRegression(C=3.0, max_iter=500, random_state=SEED)
        model.fit(training, targets, sample_weight=weights)
        models[name] = model
        scores[name] = metrics(validation_targets, model.predict(evaluation))
    selected = max(MODEL_FEATURES, key=lambda name: scores[name]["macro_f1"])
    return selected, models, vectorizers, scores, majority


def save_model(name, model, vectorizers, path):
    payload = {
        "format": MODEL_FORMAT,
        "labels": list(model.classes_),
        "model": name,
        "intercept": model.intercept_.tolist(),
        "features": [],
    }
    start = 0
    for feature in MODEL_FEATURES[name]:
        vectorizer = vectorizers[feature]
        stop = start + len(vectorizer.vocabulary_)
        payload["features"].append(
            {
                "name": feature,
                "vocabulary": {k: int(v) for k, v in vectorizer.vocabulary_.items()},
                "idf": vectorizer.idf_.tolist(),
                "coefficients": model.coef_[:, start:stop].tolist(),
            }
        )
        start = stop
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        gzip.compress(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"),
            mtime=0,
        )
    )


def evaluate_reference(dialogues, reference, predict, teacher, majority=None):
    report = {}
    for window in sorted({window for _, window in reference}):
        rows = {key: label for key, label in reference.items() if key[1] == window}
        ground = list(rows.values())
        predictions = [predict(dialogues[cid][:n])["label"] for cid, n in rows]
        result = {
            "selected": metrics(ground, predictions),
            "errors": [
                {"conversation_id": cid, "reference": label, "prediction": predicted}
                for ((cid, _), label), predicted in zip(rows.items(), predictions)
                if label != predicted
            ],
        }
        if all(key in teacher for key in rows):
            result["qwen"] = metrics(ground, [teacher[key] for key in rows])
        if majority is not None:
            result["majority"] = metrics(ground, [majority] * len(rows))
        report[str(window)] = result
    return report


def prefix_analysis(dialogues, validation, predict):
    matched = [
        cid
        for cid in dialogues
        if all((cid, window) in validation for window in WINDOWS)
    ]
    complete_dialogues = [
        cid for cid, turns in dialogues.items() if len(turns) >= max(WINDOWS)
    ]
    summary = {}
    early = {
        cid: predict(turns[:AUDIT_WINDOW])["label"]
        for cid, turns in dialogues.items()
        if len(turns) >= AUDIT_WINDOW
    }
    for window in WINDOWS:
        model_outputs = {
            cid: predict(turns[:window])["label"]
            for cid, turns in dialogues.items()
            if len(turns) >= window
        }
        targets = {cid: label for (cid, n), label in validation.items() if n == window}
        comparable = [cid for cid in model_outputs if cid in early]
        summary[str(window)] = {
            "eligible_dialogues": len(model_outputs),
            "coverage": len(model_outputs) / len(dialogues),
            "model_distribution_all_eligible": row_counts(model_outputs.values()),
            "model_distribution_n10_cohort": row_counts(
                model_outputs[cid] for cid in complete_dialogues
            ),
            "model_transitions_from_n3_on_n10_cohort": confusion_matrix(
                [early[cid] for cid in complete_dialogues],
                [model_outputs[cid] for cid in complete_dialogues],
                labels=LABELS,
            ).tolist(),
            "agreement_with_n3_all_eligible": sum(
                model_outputs[cid] == early[cid] for cid in comparable
            )
            / len(comparable),
            "validation_qwen_distribution": row_counts(targets.values()),
            "validation_vs_qwen": metrics(
                list(targets.values()),
                [model_outputs[cid] for cid in targets],
            )
            if targets
            else None,
            "matched_validation_qwen_distribution": row_counts(
                targets[cid] for cid in matched
            ),
            "matched_validation_model_distribution": row_counts(
                model_outputs[cid] for cid in matched
            ),
        }
    return {
        "matched_validation_dialogues": len(matched),
        "n10_cohort_dialogues": len(complete_dialogues),
        "windows": summary,
    }


def write_predictions(path, dialogues, predict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["conversation_id", "n_turns", "label", "confidence"])
        for cid, turns in sorted(dialogues.items()):
            for window in WINDOWS:
                if len(turns) >= window:
                    result = predict(turns[:window])
                    writer.writerow(
                        [cid, window, result["label"], round(result["confidence"], 6)]
                    )


def write_review(path, dialogues, splits, include_late=False):
    audit = [cid for cid, split in splits.items() if split == "audit"]
    rows = [(cid, AUDIT_WINDOW) for cid in audit]
    if include_late:
        rows.extend(
            (cid, LATE_AUDIT_WINDOW) for cid in late_audit_ids(dialogues, splits)
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            ["conversation_id", "n_turns", "label"]
            + [
                f"turn_{i}"
                for i in range(
                    1, (LATE_AUDIT_WINDOW if include_late else AUDIT_WINDOW) + 1
                )
            ]
        )
        for cid, window in sorted(rows, key=lambda row: (row[1], row[0])):
            writer.writerow([cid, window, "", *dialogues[cid][:window]])


def write_json(data, path=None):
    formatted = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(formatted, encoding="utf-8")
    else:
        print(formatted, end="")


def train(args, dialogues, splits):
    weak = read_labels(args.weak_labels, dialogues)
    reviewed = read_labels(args.review_labels, dialogues)
    if any(splits[cid] == "audit" for cid, _ in reviewed):
        raise ValueError("Development review must not include audit dialogues")
    review_train = subset(reviewed, splits, "train")
    review_validation = subset(reviewed, splits, "validation")
    train_labels = subset(weak, splits, "train") | review_train
    validation = subset(weak, splits, "validation")
    selection_validation = validation | review_validation
    for cid in splits:
        if (cid, AUDIT_WINDOW) not in weak:
            raise ValueError(f"Missing Qwen label for {cid} at n={AUDIT_WINDOW}")
    reference = audit_labels(AUDIT_LABELS, dialogues, splits)
    name, candidates, vectorizers, scores, majority = fit_candidates(
        dialogues,
        train_labels,
        selection_validation,
    )
    save_model(name, candidates[name], vectorizers, args.model)
    predict = SentimentClassifier(args.model).predict
    write_json(
        {
            "seed": SEED,
            "class_order": LABELS,
            "conversations_by_split": dict(Counter(splits.values())),
            "training_labels_by_window": {
                str(n): row_counts(
                    label for (_, window), label in train_labels.items() if window == n
                )
                for n in range(1, max(WINDOWS) + 1)
            },
            "development_review": {
                "source": "Separate language-model annotations without human verification",
                "training_n8": row_counts(review_train.values()),
                "validation_n8": row_counts(review_validation.values()),
                "validation_n8_metrics": evaluate_reference(
                    dialogues, review_validation, predict, validation
                ).get("8"),
            },
            "validation_label_source": "Pinned Qwen3 with separate language-model annotations at n=8",
            "audit_label_source": "Independent language-model annotations without human verification",
            "selected_model": name,
            "validation_candidates": scores,
            "independent_ai_audit_by_window": evaluate_reference(
                dialogues, reference, predict, weak, majority
            ),
            "prefix_analysis": prefix_analysis(dialogues, validation, predict),
        },
        args.report,
    )
    print(f"Selected {name}. Model {args.model}. Report {args.report}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train")
    train_parser.add_argument("--weak-labels", type=Path, default=QWEN_LABELS)
    train_parser.add_argument("--review-labels", type=Path, default=DEVELOPMENT_REVIEW)
    train_parser.add_argument("--model", type=Path, default=MODEL_PATH)
    train_parser.add_argument("--report", type=Path, default=REPORT_PATH)

    predict_parser = commands.add_parser("predict")
    predict_parser.add_argument("--model", type=Path, default=MODEL_PATH)
    predict_parser.add_argument(
        "--turn",
        action="append",
        required=True,
        help="Repeat once per chronological customer turn",
    )

    corpus_parser = commands.add_parser("predict-corpus")
    corpus_parser.add_argument("--model", type=Path, default=MODEL_PATH)
    corpus_parser.add_argument("--output", type=Path, required=True)

    audit_parser = commands.add_parser("evaluate")
    audit_parser.add_argument("--model", type=Path, default=MODEL_PATH)
    audit_parser.add_argument("--weak-labels", type=Path, default=QWEN_LABELS)
    audit_parser.add_argument("--labels", type=Path, required=True)
    audit_parser.add_argument("--report", type=Path)

    review_parser = commands.add_parser("review-sheet")
    review_parser.add_argument("--output", type=Path, required=True)
    review_parser.add_argument("--include-late", action="store_true")

    args = parser.parse_args()
    if args.command == "predict":
        write_json(SentimentClassifier(args.model).predict(args.turn))
        return
    dialogues = load_customer_dialogues()
    splits = sentiment_split(dialogues)
    if args.command == "train":
        train(args, dialogues, splits)
    elif args.command == "predict-corpus":
        write_predictions(
            args.output, dialogues, SentimentClassifier(args.model).predict
        )
    elif args.command == "review-sheet":
        write_review(args.output, dialogues, splits, args.include_late)
    else:
        reference = audit_labels(args.labels, dialogues, splits)
        report = evaluate_reference(
            dialogues,
            reference,
            SentimentClassifier(args.model).predict,
            read_labels(args.weak_labels, dialogues),
        )
        write_json({"class_order": LABELS, "by_window": report}, args.report)


if __name__ == "__main__":
    main()
