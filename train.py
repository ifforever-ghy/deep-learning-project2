"""One-GPU GRPO experiments for the fixed six-example prompt.

Run from the repository root. No test expressions or validation answers enter
this program. A fresh output directory is required for each run.
"""
import argparse
import csv
import hashlib
import json
import random
import re
import shutil
import time
from pathlib import Path

from model.reward import parse_answer, INVALID

ROOT = Path(__file__).resolve().parent
PLAN = json.loads((ROOT / "recipes.json").read_text())
SHA = "091ec0cc4610cdcc061d90d5e816e4de31111988b66d01bc0e3e21f4ba3a10c6"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def score(p, y, digits=False):
    if p == INVALID:
        return 0.
    if p == y:
        return 1.
    if not digits or (p < 0) != (y < 0):
        return .1
    x, z = str(abs(p)), str(abs(y))
    same = sum(u == v for u, v in zip(x[::-1], z[::-1]))
    return .1 + .15 * same / max(len(x), len(z))


def focused60(rows, rng):
    """Phase V excluded demonstrations and their factor-pair equivalents."""
    exclude = {f"train_{n:04d}" for n in (2, 7, 1042, 376, 218, 662, 397, 3)}
    def key(row):
        expr = row["expression"]
        if re.sub(r"\d+", "N", expr) == "N * N - N":
            return tuple(sorted(expr.split(" - ")[0].split(" * ")))
        return row["id"]
    main = {f"train_{n:04d}" for n in (841, 970, 1058, 1349, 1312, 943)}
    examples = [r for r in rows if r["id"] in main]
    blocked = {key(r) for r in examples}
    for r in examples:
        a, b, _ = re.findall(r"\d+", r["expression"])
        for digit in b:
            match = [q for q in rows if q["expression"] == f"{a} * {digit}"]
            assert len(match) == 1
            blocked.add(key(match[0]))
    pool = [r for r in rows if key(r) not in blocked and r["id"] not in exclude]
    assert len(pool) == 1774
    rng.shuffle(pool)
    chosen = ([r for r in pool if isinstance(key(r), tuple)][:42]
              + [r for r in pool if isinstance(key(r), str)][:18])
    rng.shuffle(chosen)
    return chosen


def mine(by_id, rates, n, seed, prioritize=True):
    """Reproduce the two shuffled strata and the final shuffle in phase9.sample."""
    rng = random.Random(seed)
    out = []
    for focus, size in ((True, 180), (False, 120)) if n == 300 else ((True, 90), (False, 60)):
        pool = [q for q in rates if (re.sub(r"\d+", "N", by_id[q]["expression"]) == "N * N - N") == focus]
        rng.shuffle(pool)
        if prioritize:
            pool.sort(key=lambda q: abs(rates[q] - .5) if 0 < rates[q] < 1 else (1 if rates[q] == 0 else 2))
        out.extend(pool[:size])
    rng.shuffle(out)
    return [by_id[q] for q in out[:n]]


def stream(args, cfg):
    """Use the saved ID order if available. Otherwise mine from a fresh parent."""
    assert digest(args.train) == SHA, "Expected the unmodified course train.csv"
    with args.train.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    by_id = {r["id"]: r for r in rows}
    n = cfg["steps"] * 2
    assert len(by_id) == 1800
    name = "full" if n == 1800 else args.run
    path = args.order or ROOT / "orders" / f"{name}_{args.seed}.json"
    if args.order and not path.is_file():
        raise FileNotFoundError(path)
    rng = random.Random(args.seed)
    if path.is_file():
        rows = [by_id[q] for q in json.loads(path.read_text())]
    elif n == 1800:
        rng.shuffle(rows)
    elif args.run == "focused60":
        rows = focused60(rows, rng)
    else:
        if not args.parent:
            raise ValueError("A continuation needs --parent RUN_DIRECTORY")
        if args.parent.resolve() == ROOT / "parent":
            with (ROOT / "results/groups.csv").open(newline="") as f:
                rates = {r["id"]: int(r["correct"])/8 for r in csv.DictReader(f) if r["run"] == "parent"}
        else:
            history = json.loads((args.parent / "groups.json").read_text())
            rates = {r["id"]: r["exact"] for r in history}
        assert rates.keys() == by_id.keys()
        rows = mine(by_id, rates, n, args.seed, args.run != "focus")
    assert len(rows) == len({r["id"] for r in rows}) == n
    return rows


def initialize(base, cfg, parent):
    """Copy a rank-8 adapter into a fresh one with the same alpha/r scaling."""
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file
    import torch
    r = cfg["rank"]
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=r, lora_alpha=2*r,
                           lora_dropout=0., bias="none", target_modules=PLAN["targets"]))
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert "lora_" in name
            param.data = param.data.float()
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert count == 67584*r <= 1_000_000
    print("Trainable parameters", count)
    if parent:
        source = parent / "adapter"
        config = json.loads((source / "adapter_config.json").read_text())
        assert config["r"] == 8 and config["lora_alpha"] == 16
        old = load_file(str(source / "adapter_model.safetensors"))
        weights = get_peft_model_state_dict(model)
        assert weights.keys() == old.keys()
        with torch.no_grad():
            for name, w in weights.items():
                if ".lora_A." in name:
                    w[:8].copy_(old[name])
                else:
                    assert ".lora_B." in name
                    w.zero_()
                    w[:, :8].copy_(old[name])
            set_peft_model_state_dict(model, weights)
            for k, w in get_peft_model_state_dict(model).items():
                block = w[:8] if ".lora_A." in k else w[:, :8]
                assert torch.equal(block.cpu(), old[k])
                if ".lora_B." in k:
                    assert torch.count_nonzero(w[:, 8:]) == 0
    return model, count


def package(out, params):
    """Pair the newly trained weights with the same deployment script."""
    for f in ("reward.py", "prompt.json", "inference.py"):
        shutil.copyfile(ROOT / "model" / f, out / f)
    files = ["prompt.json", "reward.py", "adapter/adapter_config.json",
             "adapter/adapter_model.safetensors"]
    write(out / "model.json", dict(model=PLAN["base"], revision=PLAN["revision"],
          precision="bf16", batch=48, decode="greedy", max_new_tokens=PLAN["cap"],
          parameters=params, files={f: digest(out / f) for f in files}))


def run(args):
    cfg = PLAN["runs"][args.run]
    rows = stream(args, cfg)
    ids = [r["id"] for r in rows]
    print(args.run, "questions", len(rows), "seed", args.seed)
    if args.plan_only:
        return
    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed, TrainerCallback
    from trl import GRPOConfig
    from credit import PrefixTrainer
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    if cfg["steps"] < 900 and args.run != "focused60" and not args.parent:
        raise ValueError("Pass the original parent run as --parent")
    out = args.out or Path("runs") / f"{args.run}_{args.seed}"
    out.mkdir(exist_ok=False, parents=True)
    write(out / "planned_order.json", ids)
    write(out / "recipe.json", {**cfg, "seed": args.seed, "digits": args.digits})
    set_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(PLAN["base"], revision=PLAN["revision"], padding_side="left")
    base = AutoModelForCausalLM.from_pretrained(PLAN["base"], revision=PLAN["revision"],
            torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    model, count = initialize(base.requires_grad_(False).eval(), cfg, args.parent)
    if args.parent and cfg["rank"] == 14:
        set_seed(args.seed)
    turns = json.loads((ROOT / "model/prompt.json").read_text())[:-1]
    dataset = Dataset.from_list([dict(prompt=turns+[dict(role="user", content=r["expression"])],
                                      qid=r["id"], answer=int(r["answer"])) for r in rows])
    assert max(len(tok.apply_chat_template(d["prompt"], add_generation_prompt=True))
               for d in dataset) < 512
    trace, counts = [], []
    g = PLAN["group"]

    def reward(completions, answer, qid, **kwargs):
        pred = [parse_answer(c[0]["content"] if isinstance(c, list) else c) for c in completions]
        scores = [score(p, int(y), args.digits) for p, y in zip(pred, answer)]
        for i in range(0, len(scores), g):
            s = scores[i:i+g]
            assert len(s) == g and set(qid[i:i+g]) == {ids[len(trace)]}
            counts.append(s.count(1.))
            trace.append(dict(id=qid[i], mean=sum(s)/g, exact=counts[-1]/g, tied=len(set(s)) == 1))
        return scores

    class Record(TrainerCallback):
        def on_log(self, args, state, control, **kwargs):
            write(out / "groups.json", trace)
            write(out / "history.json", state.log_history)

    config = GRPOConfig(output_dir=str(out), per_device_train_batch_size=PLAN["batch"],
            gradient_accumulation_steps=1, max_steps=cfg["steps"], num_generations=g,
            max_prompt_length=512, max_completion_length=PLAN["cap"], learning_rate=cfg["lr"],
            temperature=PLAN["temperature"], top_p=1., top_k=None, beta=PLAN["beta"],
            loss_type="grpo", num_iterations=1, bf16=True, gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False}, use_vllm=False,
            logging_steps=5, save_strategy="steps", save_steps=40 if args.parent else 150,
            save_total_limit=2, lr_scheduler_type="linear", report_to="none",
            remove_unused_columns=False, seed=args.seed, disable_tqdm=True)
    trainer = PrefixTrainer(model=model, args=config, processing_class=tok, reward_funcs=reward,
                            train_dataset=dataset, callbacks=[Record()])
    trainer.mix, trainer.counts = cfg["mix"], counts
    assert trainer.accelerator.num_processes == 1
    torch.cuda.synchronize()
    start = time.monotonic()
    trainer.train()
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    assert [r["id"] for r in trace] == ids
    write(out / "groups.json", trace)
    write(out / "stats.json", dict(parameters=count, seconds=elapsed, active=sum(not r["tied"] for r in trace)))
    model.save_pretrained(out / "adapter", save_embedding_layers=False)
    package(out, count)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", choices=PLAN["runs"])
    p.add_argument("--seed", type=int, default=PLAN["seed"])
    p.add_argument("--digits", action="store_true", help="Enable the digit reward ablation")
    p.add_argument("--parent", type=Path, help="Run folder containing adapter/ and groups.json")
    p.add_argument("--train", type=Path, default=Path("data/train.csv"))
    p.add_argument("--out", type=Path)
    p.add_argument("--order", type=Path, help="JSON list of training IDs")
    p.add_argument("--plan-only", action="store_true")
    run(p.parse_args())

