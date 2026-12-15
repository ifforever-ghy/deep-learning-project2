"""Run the packaged decoder once on validation and independently grade its text."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

from model.reward import INVALID, parse_answer

ROOT = Path(__file__).resolve().parent
VALIDATION_SHA = "0c2139d34d23c79f4ba95cef71052e0a715ee4f5d57afa69df458c29d7916731"
SUBMISSION_SHA = "ddca14b7d0fb943c09c7f72a8bdb3a91690df0a1cdaff8d91b25ebf77006312e"


def read_csv(p):
    with p.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def check_submission():
    file = ROOT / "submission.csv"
    assert hashlib.sha256(file.read_bytes()).hexdigest() == SUBMISSION_SHA
    rows = read_csv(file)
    assert len(rows) == 600 and len({r["id"] for r in rows}) == 600
    assert list(rows[0]) == ["id", "answer"]
    assert all(int(r["answer"]) != INVALID for r in rows)
    print("Submission CSV verified, 600 unique IDs. No test labels used.")


def grade(labels, predictions):
    """Read only the supplied validation labels. Never evaluate an expression."""
    assert hashlib.sha256(labels.read_bytes()).hexdigest() == VALIDATION_SHA
    gold = read_csv(labels)
    pred = read_csv(predictions)
    raw = [json.loads(s) for s in predictions.with_suffix(".jsonl").read_text().splitlines()]
    assert len(gold) == len(raw) == len(pred) == 300
    result = collections.defaultdict(list)
    invalid = 0
    for target, text, row in zip(gold, raw, pred):
        assert target["id"] == text["id"] == row["id"]
        y = parse_answer(text["completion"])
        assert y == int(row["answer"])
        invalid += int(y == INVALID)
        ok = y == int(target["answer"])
        for k in ("overall", target["difficulty"], re.sub(r"\d+", "N", target["expression"])):
            result[k].append(ok)
    for k, values in result.items():
        print(f"{k:18s} {sum(values):3d}/{len(values):3d}   {sum(values)/len(values):7.2%}")
    print("Invalid outputs", invalid)
    return {k: sum(v) for k, v in result.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--validation", type=Path, default=Path("data/validation.csv"))
    p.add_argument("--output", type=Path, default=Path("runs/eval/validation.csv"))
    p.add_argument("--model", type=Path, default=ROOT / "model")
    p.add_argument("--grade-only", action="store_true")
    p.add_argument("--csv-only", action="store_true")
    args = p.parse_args()
    check_submission()
    if not args.csv_only:
        assert hashlib.sha256(args.validation.read_bytes()).hexdigest() == VALIDATION_SHA
        if not args.grade_only:
            subprocess.run([sys.executable, str(args.model / "inference.py"),
                            "--input", str(args.validation), "--output", str(args.output)], check=True)
        grade(args.validation, args.output)

