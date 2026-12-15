"""Historical ablations on the provided training and validation files only.

Use --plan-only to inspect inputs and counts without loading any model.
See EXPERIMENTS.md for what was recovered and what was reconstructed.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import time

from early_data import TARGET, coverage, family, mined_order, prompt_builder, split
from evaluate import VALIDATION_SHA, read_csv
from model.reward import arithmetic_reward, parse_answer
from train import SHA, PLAN, digest, write, focused60

# Phase II held completions per batch fixed. Phase III held questions per update fixed.
BASE = dict(template="course", cap=64, batch_eval=32, rank=8, targets=["q_proj", "v_proj"],
            mode="frozen", steps=0, group=4, batch=2, accum=4, lr=2e-5, subset="validation")
DEV = dict(template="four", batch_eval=64, mode="mined", steps=30, accum=1, lr=1e-5, subset="dev")
COVER = dict(template="final", batch_eval=64, cap=96, mode="coverage", steps=60, group=8,
             batch=16, accum=1, lr=1e-5, subset="dev")
RECIPES = {
    "course_frozen": {},
    "course_grpo": dict(mode="course", steps=150),
    "course_sft": dict(mode="sft", epochs=2, lr=1e-4, batch=16, accum=1),
    "course_warm": dict(mode="warm", steps=150),
    "four_grpo": dict(template="four",mode="shuffled",steps=60,batch=8,accum=1,lr=1e-5,batch_eval=48),
    "grouped_grpo": dict(template="grouped",mode="focus",steps=30,group=8,batch=16,accum=1,
                         lr=1e-5,cap=96,batch_eval=48),
    "four": dict(template="four", cap=96, batch_eval=48),
    "grouped": dict(template="grouped", cap=96, batch_eval=48),
    "final": dict(template="final", cap=96, batch_eval=48),
    "mine": dict(template="four", mode="mine", group=8, batch=10, subset="fit"),
    "placement_qv": dict(DEV, batch=16),
    "placement_all": dict(DEV, batch=16, rank=4, targets=["q_proj","k_proj","v_proj","o_proj"]),
    "g4": dict(DEV, batch=8),
    "g8": dict(DEV, group=8, batch=16),
    "g8_validation": dict(DEV, group=8, batch=16, batch_eval=48, subset="validation"),
    "coverage120": COVER,
    "repeat60": COVER,
}


def plan(a):
    cfg = dict(BASE, **RECIPES[a.run])
    cfg.update(run=a.run, alpha=2*cfg["rank"], seed=a.seed, model=PLAN["base"],
               revision=PLAN["revision"], temperature=.9, beta=.02)
    path = a.data/"train.csv"
    assert digest(path) == SHA
    train = read_csv(path)
    mode = cfg["mode"]
    order = train if mode in ("course","warm","sft") else []
    evaluation = []
    if mode == "shuffled":
        order = train[:]
        random.Random(a.seed).shuffle(order)
    elif mode == "focus":
        order = focused60(train, random.Random(a.seed))
    elif mode == "coverage":
        order, evaluation = coverage(train, a.seed, a.run == "repeat60")
    elif mode in ("mined", "mine"):
        fit, evaluation = split(train)
        if mode == "mine":
            order = [r for r in fit if family(r) == TARGET]
            assert len(order) == 200
            evaluation = []
        else:
            if not a.rates.is_file():
                raise FileNotFoundError("Run early.py mine first or provide --rates from the original mining pass.")
            if a.rates.suffix == ".csv":
                rates = {r["id"]:int(r["correct_of_8"]) for r in read_csv(a.rates)}
            else:
                rates = json.loads(a.rates.read_text())
            cfg["rates_sha256"] = digest(a.rates)
            order = mined_order(train, rates, cfg["batch"]*cfg["steps"]//cfg["group"],
                                a.seed, cfg["subset"]=="validation")
    if cfg["subset"] == "validation":
        validation = a.data/"validation.csv"
        assert digest(validation) == VALIDATION_SHA
        evaluation = read_csv(validation)
    assert all(r["id"].startswith("train_") for r in order)
    assert not {r["id"] for r in order}.intersection(r["id"] for r in evaluation)
    return cfg, order, evaluation


def adapt(base, cfg, initial):
    from peft import PeftModel, LoraConfig, get_peft_model
    if cfg["mode"] == "warm":
        meta = json.loads((initial/"config.json").read_text())
        assert meta["run"] == "course_sft" and meta["seed"] == cfg["seed"]
        model = PeftModel.from_pretrained(base, str(initial/"adapter"), is_trainable=True)
    else:
        model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=cfg["rank"],
            lora_alpha=cfg["alpha"], target_modules=cfg["targets"], bias="none", lora_dropout=0.))
    for name, w in model.named_parameters():
        if w.requires_grad:
            assert "lora_" in name
            w.data = w.data.float()
    count = sum(w.numel() for w in model.parameters() if w.requires_grad)
    assert count == 540672
    return model


def fit_sft(model, tok, order, prompt, cfg, out):
    """Port of historical/warmup.py. Supervise only the final line and EOS."""
    import torch
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.)
    b = cfg["batch"]
    scaler = torch.amp.GradScaler("cuda", enabled=not cfg["bf16"])
    history = []
    model.train()
    for epoch in range(cfg["epochs"]):
        random.shuffle(order)
        write(out/f"epoch{epoch+1}_ids.json", [r["id"] for r in order])
        for i in range(0,len(order),b):
            inputs, labels, masks = [], [], []
            for row in order[i:i+b]:
                prefix = tok.apply_chat_template(prompt(row["expression"]), add_generation_prompt=True)
                suffix = tok.encode("FINAL: "+row["answer"], add_special_tokens=False)+[tok.eos_token_id]
                inputs.append(prefix+suffix)
                labels.append([-100]*len(prefix)+suffix)
                masks.append([1]*len(inputs[-1]))
            width = max(map(len, inputs))
            def pad(items, value):
                return torch.tensor([x+[value]*(width-len(x)) for x in items], device="cuda")
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16 if cfg["bf16"] else torch.float16):
                loss = model(input_ids=pad(inputs,tok.pad_token_id), attention_mask=pad(masks,0),
                             labels=pad(labels,-100), use_cache=False).loss
            assert torch.isfinite(loss)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params,1.)
            scaler.step(opt)
            scaler.update()
            history.append(dict(epoch=epoch+1, step=len(history)+1, loss=loss.item()))
    write(out/"history.json", history)


def fit_grpo(model, tok, order, prompt, cfg, out):
    from datasets import Dataset
    from trl import GRPOTrainer, GRPOConfig
    from credit import PrefixTrainer
    ordered = cfg["mode"] in ("mined", "coverage", "focus")
    dataset = Dataset.from_list([dict(prompt=prompt(r["expression"]), answer=int(r["answer"])) for r in order])
    args = GRPOConfig(output_dir=str(out), max_steps=cfg["steps"], per_device_train_batch_size=cfg["batch"],
        gradient_accumulation_steps=cfg["accum"], num_generations=cfg["group"],
        max_prompt_length=128 if cfg["template"]=="course" else 512, max_completion_length=cfg["cap"],
        learning_rate=cfg["lr"], temperature=.9, top_p=1., top_k=None, beta=.02, loss_type="grpo",
        num_iterations=1, fp16=not cfg["bf16"], bf16=cfg["bf16"], gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant":False}, use_vllm=False, logging_steps=5,
        save_strategy="no", report_to="none", remove_unused_columns=False, seed=cfg["seed"])
    # mix=0 uses the original TRL loss and just preserves the predetermined sample order.
    trainer = (PrefixTrainer if ordered else GRPOTrainer)(
        model=model, args=args, processing_class=tok, reward_funcs=arithmetic_reward, train_dataset=dataset)
    if ordered:
        trainer.mix = 0
    assert trainer.accelerator.num_processes == 1
    trainer.train()
    write(out/"history.json", trainer.state.log_history)


def decode(model, tok, rows, prompt, cfg, out):
    """Sampling is restricted to mining train IDs. Evaluation is always one greedy pass."""
    import torch
    from transformers import set_seed
    model.eval()
    mining = cfg["mode"] == "mine"
    b = 10 if mining else cfg["batch_eval"]
    counts = Counter()
    correct = Counter()
    rates = {}
    with torch.inference_mode(), (out/"responses.jsonl").open("x", encoding="utf8") as log:
        for i in range(0,len(rows),b):
            batch = rows[i:i+b]
            kwargs = dict(do_sample=False, num_return_sequences=1)
            if mining:
                assert all(r["id"].startswith("train_") for r in batch)
                set_seed(1818+i)
                kwargs.update(do_sample=True, num_return_sequences=8, top_k=0, top_p=1., temperature=.9)
            texts = [tok.apply_chat_template(prompt(r["expression"]), tokenize=False,
                     add_generation_prompt=True) for r in batch]
            tokens = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            ids = model.generate(**tokens, **kwargs, max_new_tokens=cfg["cap"], num_beams=1,
                                 pad_token_id=tok.pad_token_id, use_cache=True)
            answers = tok.batch_decode(ids[:,tokens.input_ids.size(1):], skip_special_tokens=True)
            g = 8 if mining else 1
            assert len(answers) == g*len(batch)
            for j,row in enumerate(batch):
                block = answers[j*g:j*g+g]
                pred = [parse_answer(t) for t in block]
                success = pred.count(int(row["answer"]))
                log.write(json.dumps(dict(id=row["id"], completions=block, predictions=pred))+"\n")
                if mining:
                    rates[row["id"]] = success
                    continue
                for name in ("overall", row["difficulty"], family(row)):
                    counts[name] += 1
                    correct[name] += success
    if mining:
        assert len(rates) == 200
        write(out/"rates.json", rates)
        print("Training-only mining, 200 questions, eight draws each.")
        return
    results = {k: dict(correct=correct[k], n=n, accuracy=correct[k]/n) for k,n in counts.items()}
    for k,v in results.items():
        print(f"{cfg['subset']} {k:16} {v['correct']}/{v['n']}  {v['accuracy']:.2%}")
    write(out/"metrics.json", results)


def run(a):
    cfg, order, evaluation = plan(a)
    print(a.run, "source rows", len(order), "unique", len({r["id"] for r in order}),
          cfg["subset"], len(evaluation), "seed", a.seed)
    if a.plan_only:
        return
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    if not torch.cuda.is_available():
        raise RuntimeError("Select a CUDA device or use --plan-only.")
    if cfg["mode"] == "warm" and a.initial is None:
        raise ValueError("Pass --initial pointing at the matching course_sft run.")
    set_seed(a.seed)
    out = a.out or Path("runs/early")/f"{a.run}_{a.seed}"
    out.mkdir(parents=True, exist_ok=False)
    cfg["bf16"] = torch.cuda.is_bf16_supported()
    cfg["gpu"] = torch.cuda.get_device_name()
    if cfg["mode"] == "mine":
        cfg.update(mining_seed=1818, seed_increment=10)
    write(out/"config.json", cfg)
    write(out/"source_ids.json",[r["id"] for r in order])
    prompt = prompt_builder(cfg["template"])
    write(out/"prompt.json",prompt("{expression}"))
    tok = AutoTokenizer.from_pretrained(PLAN["base"],revision=PLAN["revision"],padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(PLAN["base"],revision=PLAN["revision"],
        torch_dtype=torch.bfloat16 if cfg["bf16"] else torch.float16,
        attn_implementation="sdpa").to("cuda").requires_grad_(False)
    if cfg["mode"] not in ("frozen", "mine"):
        model = adapt(model, cfg, a.initial)
    print("Trainable parameters",sum(p.numel() for p in model.parameters() if p.requires_grad))
    if cfg["mode"] == "mine":
        return decode(model, tok, order, prompt, cfg, out)
    if cfg["mode"] != "frozen":
        torch.cuda.synchronize()
        start = time.monotonic()
        fit = fit_sft if cfg["mode"] == "sft" else fit_grpo
        fit(model, tok, order, prompt, cfg, out)
        torch.cuda.synchronize()
        print("Training seconds",round(time.monotonic()-start,2))
        model.save_pretrained(out/"adapter",save_embedding_layers=False)
    decode(model, tok, evaluation, prompt, cfg, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", choices=RECIPES)
    p.add_argument("--seed", type=int)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path)
    p.add_argument("--initial", type=Path, help="Course SFT run, required by course_warm")
    p.add_argument("--rates", type=Path, default=Path("runs/early/mine_42/rates.json"))
    p.add_argument("--plan-only", action="store_true")
    args = p.parse_args()
    if args.seed is None:
        args.seed = 2026 if args.run in ("coverage120","repeat60") else 42
    run(args)
