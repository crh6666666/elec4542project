"""Score ID-matched ChartQA JSONL predictions using the course evaluation rule."""

import argparse
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path


def normalize_text(value):
    return " ".join(value.strip().lower().split())


def parse_number(text):
    """Read a whole numeric answer; percentages are converted to fractions."""
    text = text.strip()
    percent = text.endswith("%")
    if percent:
        text = text[:-1].strip()
    if re.fullmatch(r"[+-]?\d{1,3}(,\d{3})+(\.\d+)?", text):
        text = text.replace(",", "")
    try:
        value = Decimal(text)
        if not value.is_finite():
            return None
        return value / 100 if percent else value
    except InvalidOperation:
        return None


def is_correct(prediction, references):
    """Allow 5% numeric error; require exactly zero for a zero reference."""
    if isinstance(references, str):
        references = [references]
    if not isinstance(references, list) or not references:
        raise ValueError("Reference answers must be a string or a nonempty list of strings")
    if any(not isinstance(answer, str) or not answer.strip() for answer in references):
        raise ValueError("Each reference answer must be a nonempty string")
    if not isinstance(prediction, str) or not prediction.strip():
        return False
    predicted_number = parse_number(prediction)
    for reference in references:
        target = parse_number(reference)
        if target is not None:
            if predicted_number is not None:
                if abs(predicted_number - target) <= abs(target) * Decimal("0.05"):
                    return True
        elif normalize_text(prediction) == normalize_text(reference):
            return True
    return False


def read_records(path):
    records = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            sample_id = record.get("id")
            if not isinstance(sample_id, str) or not sample_id:
                raise ValueError(f"Missing string id at {path}:{line_number}")
            if sample_id in records:
                raise ValueError(f"Duplicate id at {path}:{line_number}: {sample_id}")
            records[sample_id] = record
    return records


def evaluate(references, predictions):
    if not references:
        raise ValueError("The reference set is empty")
    unknown = predictions.keys() - references.keys()
    if unknown:
        raise ValueError(f"Predictions contain unknown sample IDs: {sorted(unknown)}")
    results = []
    missing = 0
    for sample_id, reference in references.items():
        prediction = predictions.get(sample_id, {}).get("prediction")
        if prediction is None:
            missing += 1
        results.append({
            "id": sample_id,
            "references": reference["label"],
            "prediction": prediction,
            "correct": is_correct(prediction, reference["label"]),
        })
    correct = sum(row["correct"] for row in results)
    return {
        "total": len(results), "correct": correct,
        "accuracy": correct / len(results), "missing_predictions": missing,
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", required=True, type=Path,
                        help="JSONL records with id and label")
    parser.add_argument("--predictions", required=True, type=Path,
                        help="JSONL records with id and prediction (short-answer string)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = evaluate(read_records(args.references), read_records(args.predictions))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "results"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
