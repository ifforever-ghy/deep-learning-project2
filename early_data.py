"""Reconstruct historical training-only splits, streams and fixed demonstrations.

The two protocols use different development sets. Phase II/III excluded
demonstrations from development. Phase V also excluded them from the fit pool.
"""
from collections import defaultdict
import json
import random
import re

from model.reward import messages
from train import ROOT

TARGET = "N * N - N"
DEMO = {f"train_{n:04d}" for n in (2, 7, 1042, 376, 218, 662, 397, 3)}
PAIRS = (841, 970, 1058, 1349, 1312, 943)


def family(r):
    return re.sub(r"\d+", "N", r["expression"])


def key(r):
    if family(r) == TARGET:
        return tuple(sorted(r["expression"].split(" - ")[0].split(" * ")))
    return r["id"]


def prompt_builder(name):
    if name == "course":
        return messages
    source = ROOT/"model/prompt.json" if name == "final" else ROOT/"prompts"/(name+".json")
    turns = json.loads(source.read_text())
    assert turns[-1] == {"role": "user", "content": "{expression}"}
    return lambda expression: turns[:-1]+[dict(role="user", content=expression)]


def split(rows):
    """Phase II/III, 100 target items and 40 per other family."""
    rng = random.Random(151026)
    blocks = defaultdict(list)
    for r in rows:
        if r["id"] not in DEMO:
            blocks[key(r)].append(r)
    dev = []
    for kind in sorted(set(map(family, rows))):
        choices = [v for v in blocks.values() if family(v[0]) == kind]
        rng.shuffle(choices)
        remaining = 100 if kind == TARGET else 40
        for block in choices:
            if len(block) <= remaining:
                dev.extend(block)
                remaining -= len(block)
            if not remaining:
                break
        assert remaining == 0
    ids = {r["id"] for r in dev}
    fit = [r for r in rows if r["id"] not in ids]
    assert (len(fit), len(dev)) == (1500, 300)
    assert not set(map(key, fit)).intersection(map(key, dev)) and DEMO.isdisjoint(ids)
    return fit, dev


def coverage(rows, seed, repeat):
    """Recreate Phase V pools and the two matched 60-update streams."""
    by_expr = {r["expression"]: r for r in rows}
    ban = set()
    for i in PAIRS:
        main = next(r for r in rows if r["id"] == f"train_{i:04d}")
        ban.add(key(main))
        a, b, _ = re.findall(r"\d+", main["expression"])
        for digit in b:
            ban.add(key(by_expr[f"{a} * {digit}"]))
    pool = [r for r in rows if key(r) not in ban and r["id"] not in DEMO]
    rng = random.Random(531028)
    dev, hold = [], []
    for kind in sorted(set(map(family, pool))):
        group = [r for r in pool if family(r) == kind]
        rng.shuffle(group)
        seen = {}
        for r in group:
            seen.setdefault(key(r), r)
        n = 40 if kind == TARGET else 16
        dev.extend(list(seen.values())[:2*n])
        hold.extend(list(seen.values())[2*n:3*n])
    reserved = set(map(key, dev+hold))
    assert (len(pool), len(dev), len(hold), len(reserved)) == (1774, 240, 120, 360)
    fit = [r for r in pool if key(r) not in reserved]
    rng = random.Random(seed)
    rng.shuffle(fit)
    target = [r for r in fit if family(r) == TARGET]
    rest = [r for r in fit if family(r) != TARGET]
    order = []
    for j in (0, 0 if repeat else 1):
        block = target[42*j:42*(j+1)] + rest[18*j:18*(j+1)]
        rng.shuffle(block)
        order.extend(block)
    assert len(order) == 120 and len({r["id"] for r in order}) == (60 if repeat else 120)
    assert reserved.isdisjoint(map(key, order))
    return order, dev


def mined_order(rows, rates, size, seed, full=False):
    """Follow the historical seed-specific draw including its repeat policy."""
    fit, dev = split(rows)
    expected = {r["id"] for r in fit if family(r) == TARGET}
    assert set(rates) == expected and len(expected) == 200
    assert all(isinstance(v, int) and 0 <= v <= 8 for v in rates.values())
    source = rows if full else fit
    hard = [r for r in source if family(r) == TARGET]
    rest = [r for r in source if family(r) != TARGET and r["id"] not in DEMO]
    rng = random.Random(seed)
    rng.shuffle(rest)
    middle = [r for r in hard if 2 <= rates.get(r["id"], -1) <= 6]
    others = [r for r in hard if r not in middle]

    def choose(pool, n):
        assert pool
        selected = []
        pool = pool[:]
        while len(selected) < n:
            rng.shuffle(pool)
            selected.extend(pool)
        return selected[:n]

    order = choose(middle, size//2) + choose(others, size//5) + rest[:3*size//10]
    random.Random(seed+9).shuffle(order)
    assert len(order) == size
    if not full:
        assert set(map(key, order)).isdisjoint(map(key, dev))
    return order
