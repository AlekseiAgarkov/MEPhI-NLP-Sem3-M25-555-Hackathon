import argparse
import csv
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.components.urgency import (
    MODEL_FORMAT,
    MODEL_PATH,
    UrgencyClassifier,
    apply_policy,
    feature_text,
    signal_features,
    vectorizer,
)
from src.components.urgency_rules import LABELS, priority_evidence, rule_priority
from src.config import SEED
from src.data.sentiment_data import load_customer_dialogues
from src.data.urgency_data import (
    AUDIT_WINDOW,
    URGENCY_DIR,
    WINDOWS,
    read_labels,
    teacher_examples,
    urgency_split,
)

QWEN_LABELS = URGENCY_DIR / "qwen_labels.csv"


def counts(labels):
    values = Counter(labels)
    return {label: values[label] for label in LABELS}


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
                "precision": float(p),
                "recall": float(r),
                "f1": float(f),
                "support": int(n),
            }
            for name, p, r, f, n in zip(LABELS, precision, recall, f1, support)
        },
        "confusion_matrix": confusion_matrix(truth, predicted, labels=LABELS).tolist(),
    }


def read_reference(path, dialogues, splits, group):
    ids = {cid for cid, split in splits.items() if split == group}
    reference = read_labels(path, dialogues, ids, allowed_windows={AUDIT_WINDOW})
    if not reference or (group != "validation" and len(reference) != len(ids)):
        raise ValueError(f"{path}: expected the fixed {group} annotations")
    return reference


def rule_training_labels(dialogues, splits):
    labels = {}
    for cid, turns in dialogues.items():
        if splits[cid] == "train":
            for n in (1, 3, min(len(turns), 8)):
                labels[cid, n] = rule_priority(priority_evidence(turns[:n]))
    return dict(sorted(labels.items()))


def fit(dialogues, train, weights, with_signals=False):
    turns = [dialogues[cid][:n] for cid, n in train]
    tfidf = vectorizer()
    matrix = tfidf.fit_transform([feature_text(t) for t in turns])
    if with_signals:
        signals = csr_matrix([signal_features(priority_evidence(t)) for t in turns])
        matrix = hstack([matrix, signals], format="csr")
    if set(train.values()) != set(LABELS):
        raise ValueError("Training labels must cover all three urgency classes")
    label_mass = {
        label: sum(
            weight for target, weight in zip(train.values(), weights) if target == label
        )
        for label in LABELS
    }
    average_mass = sum(label_mass.values()) / len(LABELS)
    balanced = [
        weight * np.sqrt(average_mass / label_mass[target])
        for target, weight in zip(train.values(), weights)
    ]
    model = LogisticRegression(C=4.0, max_iter=500, random_state=SEED)
    model.fit(matrix, list(train.values()), sample_weight=balanced)
    return tfidf, model


def model_outputs(
    dialogues, reference, fitted, with_signals, use_policy, impact_floor=False
):
    tfidf, model = fitted
    examples = [dialogues[cid][:n] for cid, n in reference]
    evidence = [priority_evidence(turns) for turns in examples]
    matrix = tfidf.transform([feature_text(turns) for turns in examples])
    if with_signals:
        signals = csr_matrix([signal_features(item) for item in evidence])
        matrix = hstack([matrix, signals], format="csr")
    predictions = model.predict(matrix).tolist()
    if use_policy:
        predictions = [
            apply_policy(label, signals, impact_floor=impact_floor)[0]
            for label, signals in zip(predictions, evidence)
        ]
    return predictions


def save_model(path, name, fitted, with_signals, impact_floor):
    tfidf, model = fitted
    order = [list(model.classes_).index(label) for label in LABELS]
    boundary = len(tfidf.vocabulary_)
    payload = {
        "format": MODEL_FORMAT,
        "name": name,
        "labels": LABELS,
        "impact_floor": impact_floor,
        "vocabulary": {word: int(index) for word, index in tfidf.vocabulary_.items()},
        "idf": tfidf.idf_.tolist(),
        "coefficients": model.coef_[order, :boundary].tolist(),
        "signal_coefficients": model.coef_[order, boundary:].tolist()
        if with_signals
        else None,
        "intercept": model.intercept_[order].tolist(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        gzip.compress(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"),
            mtime=0,
        )
    )


def evaluate(dialogues, reference, predict, teacher, majority=None):
    labels = list(reference.values())
    turns = [dialogues[cid][:n] for cid, n in reference]
    results = [predict(t) for t in turns]
    predictions = [r["label"] for r in results]
    report = {
        "selected": metrics(labels, predictions),
        "rules": metrics(labels, [rule_priority(priority_evidence(t)) for t in turns]),
        "errors": [
            {
                "conversation_id": cid,
                "n_turns": n,
                "reference": expected,
                "prediction": result["label"],
                "evidence": result["evidence"],
            }
            for ((cid, n), expected), result in zip(reference.items(), results)
            if result["label"] != expected
        ],
    }
    if all(key in teacher for key in reference):
        report["qwen"] = metrics(labels, [teacher[key] for key in reference])
    if majority is not None:
        report["majority"] = metrics(labels, [majority] * len(labels))
    return report


def prefix_analysis(dialogues, predict):
    early = {
        cid: predict(turns[:AUDIT_WINDOW])["label"] for cid, turns in dialogues.items()
    }
    paired = {cid for cid, turns in dialogues.items() if len(turns) >= max(WINDOWS)}
    analysis = {}
    for n in WINDOWS:
        current = {
            cid: predict(turns[:n])["label"]
            for cid, turns in dialogues.items()
            if len(turns) >= n
        }
        common = sorted(paired)
        analysis[str(n)] = {
            "eligible_dialogues": len(current),
            "coverage": len(current) / len(dialogues),
            "distribution": counts(current.values()),
            "agreement_with_3_among_eligible": sum(
                current[cid] == early[cid] for cid in current
            )
            / len(current),
            "same_dialogues_transition_from_3": confusion_matrix(
                [early[cid] for cid in common],
                [current[cid] for cid in common],
                labels=LABELS,
            ).tolist(),
        }
    final = {cid: predict(turns)["label"] for cid, turns in dialogues.items()}
    return {
        "windows": analysis,
        "paired_10_turn_dialogues": len(paired),
        "first_3_vs_complete": {
            "n": len(early),
            "agreement": sum(early[cid] == final[cid] for cid in early) / len(early),
            "transition_matrix": confusion_matrix(
                list(early.values()),
                [final[cid] for cid in early],
                labels=LABELS,
            ).tolist(),
        },
    }


def write_json(obj, path=None):
    content = json.dumps(obj, ensure_ascii=False, indent=2) + "\n"
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    else:
        print(content, end="")


def train(args, dialogues, splits):
    teacher = read_labels(args.weak_labels, dialogues, splits)
    if set(teacher) != teacher_examples(dialogues, splits):
        raise ValueError("Qwen labels must cover exactly the fixed labeling sample")
    qwen_train = {
        key: label for key, label in teacher.items() if splits[key[0]] == "train"
    }
    weak = rule_training_labels(dialogues, splits)
    mixed = dict(sorted((weak | qwen_train).items()))
    per_dialogue = Counter(cid for cid, _ in mixed)
    weights = [
        (4.0 if key in qwen_train else 1.0) / per_dialogue[key[0]] for key in mixed
    ]
    validation = read_reference(
        URGENCY_DIR / "validation_labels.csv", dialogues, splits, "validation"
    )
    truth = list(validation.values())
    majority = Counter(mixed.values()).most_common(1)[0][0]
    scores = {
        "majority": metrics(truth, [majority] * len(validation)),
        "rules": metrics(
            truth,
            [
                rule_priority(priority_evidence(dialogues[cid][:n]))
                for cid, n in validation
            ],
        ),
    }
    definitions = {
        "tfidf_qwen": (qwen_train, [1.0] * len(qwen_train), False, False),
        "tfidf_mixed_policy": (mixed, weights, False, True),
        "tfidf_evidence_policy": (mixed, weights, True, True),
    }
    fits = {}
    for name, (labels, sample_weights, has_signals, uses_policy) in definitions.items():
        fitted = fit(dialogues, labels, sample_weights, has_signals)
        fits[name] = fitted
        scores[name] = metrics(
            truth,
            model_outputs(dialogues, validation, fitted, has_signals, uses_policy),
        )
    floor_name = "tfidf_mixed_impact_floor"
    fits[floor_name] = fits["tfidf_mixed_policy"]
    scores[floor_name] = metrics(
        truth, model_outputs(dialogues, validation, fits[floor_name], False, True, True)
    )
    selected = max(
        ("tfidf_mixed_policy", "tfidf_evidence_policy", floor_name),
        key=lambda name: scores[name]["macro_f1"],
    )
    save_model(
        args.model,
        selected,
        fits[selected],
        selected == "tfidf_evidence_policy",
        selected == floor_name,
    )
    predict = UrgencyClassifier(args.model).predict
    audit = read_reference(URGENCY_DIR / "audit_labels.csv", dialogues, splits, "audit")
    challenge = read_reference(
        URGENCY_DIR / "challenge_labels.csv", dialogues, splits, "challenge"
    )
    report = {
        "seed": SEED,
        "class_order": LABELS,
        "selected_model": selected,
        "dialogues_by_split": dict(Counter(splits.values())),
        "training_labels": {
            "rules": counts(weak.values()),
            "qwen": counts(qwen_train.values()),
            "mixed": counts(mixed.values()),
        },
        "reference_source": "Language-model annotations blind to teacher and classifier outputs. Manual audit metrics are recorded separately.",
        "validation": scores,
        "audit": evaluate(dialogues, audit, predict, teacher, majority),
        "challenge": evaluate(dialogues, challenge, predict, teacher, majority),
        "prefix_analysis": prefix_analysis(dialogues, predict),
    }
    write_json(report, args.report)
    print(f"Selected {selected}. Wrote {args.model} and {args.report}")


def write_review(path, dialogues, ids):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            ("conversation_id", "n_turns", "label", "turn_1", "turn_2", "turn_3")
        )
        for cid in sorted(ids):
            writer.writerow((cid, AUDIT_WINDOW, "", *dialogues[cid][:AUDIT_WINDOW]))


def write_predictions(path, dialogues, predict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            ("conversation_id", "n_turns", "label", "decision_source", "evidence")
        )
        for cid, turns in sorted(dialogues.items()):
            for n in WINDOWS:
                if n <= len(turns):
                    output = predict(turns[:n])
                    writer.writerow(
                        (
                            cid,
                            n,
                            output["label"],
                            output["decision_source"],
                            "|".join(output["evidence"]),
                        )
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train_cmd = commands.add_parser("train")
    train_cmd.add_argument("--model", type=Path, default=MODEL_PATH)
    train_cmd.add_argument("--report", type=Path, default=URGENCY_DIR / "report.json")
    train_cmd.add_argument("--weak-labels", type=Path, default=QWEN_LABELS)
    inference = commands.add_parser("predict")
    inference.add_argument("--model", type=Path, default=MODEL_PATH)
    inference.add_argument("--turn", action="append", required=True)
    corpus = commands.add_parser("predict-corpus")
    corpus.add_argument("--model", type=Path, default=MODEL_PATH)
    corpus.add_argument("--output", type=Path, required=True)
    export = commands.add_parser("review-sheet")
    export.add_argument("--group", choices=("audit", "challenge"), default="audit")
    export.add_argument("--output", type=Path, required=True)
    audit = commands.add_parser("evaluate")
    audit.add_argument("--group", choices=("audit", "challenge"), default="audit")
    audit.add_argument("--labels", type=Path, required=True)
    audit.add_argument("--model", type=Path, default=MODEL_PATH)
    audit.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.command == "predict":
        write_json(UrgencyClassifier(args.model).predict(args.turn))
        return
    dialogues = load_customer_dialogues()
    splits = urgency_split(dialogues)
    if args.command == "train":
        train(args, dialogues, splits)
    elif args.command == "predict-corpus":
        write_predictions(args.output, dialogues, UrgencyClassifier(args.model).predict)
    elif args.command == "review-sheet":
        write_review(
            args.output,
            dialogues,
            (cid for cid, split in splits.items() if split == args.group),
        )
    else:
        ref = read_reference(args.labels, dialogues, splits, args.group)
        teacher = read_labels(QWEN_LABELS, dialogues, splits)
        report = evaluate(
            dialogues, ref, UrgencyClassifier(args.model).predict, teacher
        )
        write_json(
            {"class_order": LABELS, "group": args.group, "metrics": report}, args.report
        )


if __name__ == "__main__":
    main()
