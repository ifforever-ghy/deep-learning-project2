"""CPU checks for the early protocols. No inference, optimization or output files."""
import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from early import RECIPES, plan
from train import digest
from early_data import TARGET, family, key, prompt_builder, split
from evaluate import read_csv
from model.reward import parse_answer


def check(data):
    train = read_csv(data/"train.csv")
    labels = {r["expression"]: int(r["answer"]) for r in train}
    for name, n in (("four", 4), ("grouped", 6), ("final", 6)):
        turns = prompt_builder(name)("{expression}")
        assert len(turns) == 2*n+1 and turns[-1]["content"] == "{expression}"
        for u, a in zip(turns[::2], turns[1::2]):
            assert (u["role"], a["role"]) == ("user", "assistant")
            assert parse_answer(a["content"]) == labels[u["content"]]
    fit, dev = split(train)
    assert len(fit) == 1500 and len(dev) == 300
    assert Counter(map(family, dev))[TARGET] == 100
    assert not set(map(key, dev)).intersection(map(key, fit))
    seen = set()

    def get(name, seed=42):
        seen.add(name)
        args = SimpleNamespace(run=name, seed=seed, data=data, rates=Path("fixture.json"))
        return plan(args)

    for name in ("course_frozen", "course_grpo", "course_sft", "course_warm",
                 "four", "grouped", "final", "four_grpo", "grouped_grpo"):
        cfg, order, val = get(name, 2026 if name == "grouped_grpo" else 42)
        assert len(val) == 300
        assert len(order) == dict(frozen=0, focus=60).get(cfg["mode"], 1800)
        if cfg["mode"] == "sft":
            assert cfg["epochs"] == 2 and cfg["batch"] == 16
    _, pool, evaluation = get("mine")
    assert len(pool) == 200 and not evaluation and all(family(r) == TARGET for r in pool)
    # Exercise both sampling branches in memory. These counters are test fixtures
    # only. They are never used by a model or recorded as experiment results.
    fixture = json.dumps({r["id"]: i % 9 for i, r in enumerate(pool)})
    for seed in (42, 17, 2026):
        with patch.object(Path, "is_file", return_value=True), \
             patch.object(Path, "read_text", return_value=fixture), \
             patch("early.digest", side_effect=lambda p: "fixture" if p.name == "fixture.json" else digest(p)):
            a, qv, va = get("placement_qv", seed)
            b, all_proj, vb = get("placement_all", seed)
            assert a["rank"] == 8 and b["rank"] == 4
            assert qv == all_proj and len(qv) == 120 and va == vb == dev
            c, g4, vc = get("g4", seed)
            d, g8, vd = get("g8", seed)
            assert (c["group"], d["group"]) == (4, 8)
            assert g4 == g8 and len(g4) == 60 and vc == vd == dev
            _, full, val = get("g8_validation", seed)
            assert len(full) == 60 and len(val) == 300
            for order in (qv, g4, full):
                assert sum(family(r) == TARGET for r in order)*10 == 7*len(order)
    _, unique, v1 = get("coverage120", 2026)
    _, repeat, v2 = get("repeat60", 2026)
    assert len(v1) == 240 and v1 == v2 and unique[:60] == repeat[:60]
    for order, distinct in ((unique, 120), (repeat, 60)):
        assert len(order) == 120 and len({r["id"] for r in order}) == distinct
        assert sum(family(r) == TARGET for r in order) == 84
        assert not set(map(key, order)).intersection(map(key, v1))
    assert seen == set(RECIPES)
    print(f"{len(seen)} early recipes checked. Training demonstrations match course labels.")
    print("Paired samplers checked at 3 seeds with in-memory test counters only.")
    print("Development splits verified. No model loaded.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    check(parser.parse_args().data)
