"""Evaluate the frozen six-shot policy or fit an SFT control on the training split.

The control is evaluated on validation. Supervised learning uses train.csv only.
"""
import argparse
import csv
import json
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from evaluate import VALIDATION_SHA, read_csv, grade
from model.reward import parse_answer
from train import ROOT, SHA, PLAN, digest, initialize, package


def sft(args, model, tok, messages):
    from transformers import get_linear_schedule_with_warmup
    path = args.data / "train.csv"
    assert digest(path) == SHA
    rows = read_csv(path)
    random.Random(args.seed).shuffle(rows)
    model, count = initialize(model, dict(rank=8), None)
    model.train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=1e-6, weight_decay=0.)
    scheduler = get_linear_schedule_with_warmup(optimizer, 0, (len(rows)+15)//16)
    for start in range(0, len(rows), 16):
        batch = rows[start:start+16]
        inputs, labels = [], []
        for row in batch:
            prompt = tok.apply_chat_template(messages(row), add_generation_prompt=True)
            prefix = tok.encode("FINAL: ", add_special_tokens=False)
            digits = tok.encode(row["answer"], add_special_tokens=False)
            inputs.append(prompt + prefix + digits + [tok.eos_token_id])
            if args.mode == "digits":
                labels.append([-100]*(len(prompt)+len(prefix)) + digits + [-100])
            else:
                labels.append([-100]*len(prompt) + prefix + digits + [tok.eos_token_id])
        width = max(map(len, inputs))
        def padded(sequences, pad):
            return torch.tensor([s + [pad]*(width-len(s)) for s in sequences], device="cuda")
        loss = model(input_ids=padded(inputs, tok.pad_token_id), labels=padded(labels, -100),
                     attention_mask=padded([[1]*len(s) for s in inputs], 0), use_cache=False).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
    model.save_pretrained(args.out / "adapter", save_embedding_layers=False)
    package(args.out, count)
    return model


def main(args):
    set_seed(args.seed)
    args.out.mkdir(exist_ok=False, parents=True)
    tok = AutoTokenizer.from_pretrained(PLAN["base"], revision=PLAN["revision"], padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(PLAN["base"], revision=PLAN["revision"],
              torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").requires_grad_(False)
    fixed = json.loads((ROOT / "model/prompt.json").read_text())[:-1]

    def messages(row):
        return fixed + [dict(role="user", content=row["expression"])]

    if args.mode == "frozen":
        print("Trainable parameters 0")
    else:
        model = sft(args, model, tok, messages)
    model.eval()
    val = args.data / "validation.csv"
    assert digest(val) == VALIDATION_SHA
    rows = read_csv(val)
    output = args.out / "validation.csv"
    with torch.inference_mode(), output.open("x", newline="") as f, output.with_suffix(".jsonl").open("x") as log:
        writer = csv.writer(f)
        writer.writerow(["id", "answer"])
        for start in range(0, len(rows), 48):
            chunk = rows[start:start+48]
            texts = [tok.apply_chat_template(messages(r), tokenize=False, add_generation_prompt=True)
                     for r in chunk]
            tokens = tok(texts, add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")
            ids = model.generate(**tokens, max_new_tokens=96, do_sample=False, num_beams=1,
                                 num_return_sequences=1, pad_token_id=tok.pad_token_id, use_cache=True)
            out = tok.batch_decode(ids[:, tokens.input_ids.size(1):], skip_special_tokens=True)
            for row, text in zip(chunk, out):
                writer.writerow([row["id"], parse_answer(text)])
                log.write(json.dumps(dict(id=row["id"], completion=text)) + "\n")
    grade(val, output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["frozen", "line", "digits"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data"))
    main(p.parse_args())

