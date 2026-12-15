"""Verify the archived Phase VIII and XI console files without loading a model."""
import ast
import csv
import hashlib
import json
from pathlib import Path
import re
from statistics import mean

ROOT = Path(__file__).resolve().parent
CONSOLE = ROOT / "results/console"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def by_run(filename):
    with (ROOT / "results" / filename).open(encoding="utf-8-sig", newline="") as f:
        return {r["experiment"]: r for r in csv.DictReader(f)}


def verify():
    manifest = json.loads((CONSOLE / "manifest.json").read_bytes())
    audit, val = by_run("audit.csv"), by_run("validation.csv")
    assert len(manifest) == len(audit) == 10
    assert set(audit) == {m["run"] for m in manifest}
    totals = [0, 0, 0]
    traces = {}
    print("Run                  Split        Correct   Holdout     Steps    Reward   Active")
    for rec in manifest:
        name = rec["run"]
        row = audit[name]
        logs = {}
        for phase in ("train", "eval"):
            path = CONSOLE / f"{name}_{phase}.log"
            assert digest(path) == rec[phase + "_sha256"], path
            logs[phase] = path.read_text(encoding="utf-8")
        train = logs["train"].splitlines()
        assert train[-1] == "SAVED " + name
        stats = ast.literal_eval(next(s for s in train if s.startswith("TRAINED ")).split(" ", 2)[2])
        assert stats["weight_sha256"] == rec["weight_sha256"]
        assert stats["seconds"] == float(row["seconds"])
        assert 0 < stats["parameters"] <= 1_000_000
        history = [ast.literal_eval(s) for s in train if s.startswith("{")]
        summary = history.pop()
        assert "train_runtime" in summary and "train_loss" in summary
        steps = int(row["steps"])
        assert len(history) == rec["intervals"] == steps // 5
        assert steps * 16 == int(row["rollouts"]) == 8 * stats["groups"]
        assert rec["max_reward_error"] < 1e-6
        reward = mean(p["reward"] for p in history)
        assert abs(reward - float(row["mean_reward"])) < 1e-6
        assert abs(reward - stats["reward"]) < 1e-5
        active = stats["groups"] - round(stats["zero_pct"] * stats["groups"] / 100)
        assert active == int(row["active_groups"])
        # The screen's 'balanced' score averages family accuracies. Use integer counts.
        counts = dict(re.findall(r"^SCORE (\S+) .*? correct (\d+) ", logs["eval"], re.M))
        assert counts[name] == row["eval_correct"]
        n = int(row["eval_n"])
        totals[2] += n
        if rec["split"] == "dev":
            assert n == 240 and counts[name + "_hold"] + "/120" == rec["holdout"]
            totals[2] += 120
        else:
            assert n == 300 and val[name]["correct"] == counts[name]
            assert not rec["holdout"]
        package = {"EXP077_arm1_42": "parent", "EXP089_short14": "model"}.get(name)
        if package:
            assert digest(ROOT / package / "adapter/adapter_model.safetensors") == stats["weight_sha256"]
            original = ROOT / "results/history" / (name + ".json")
            assert digest(original) == rec["history_sha256"]
            for point, logged in zip(json.loads(original.read_bytes()), history + [summary], strict=True):
                assert {k: v for k, v in point.items() if k not in ("step", "total_flos")} == logged
        totals[0] += len(history)
        totals[1] += int(row["rollouts"])
        traces[name] = (history, logs)
        print(f"{name:20} {rec['split']:11} {counts[name]}/{n}   {rec['holdout'] or '-':9}"
              f" {steps:5}   {reward:.5f}   {active:4}")
    assert totals == [979, 78320, 3240]
    print(f"{totals[0]} five-step records, {totals[1]:,} sampled completions, {totals[2]:,} evaluations.")
    return traces


if __name__ == "__main__":
    verify()
