import torch, json, csv, time, random
from pathlib import Path
from transformers import set_seed
from peft import LoraConfig, get_peft_model
from baseline import load_base, CAP
from reward import messages

set_seed(42)
model,tok,bf16=load_base()
model=get_peft_model(model,LoraConfig(task_type="CAUSAL_LM",r=8,lora_alpha=16,
                     target_modules=["q_proj","v_proj"],lora_dropout=0.0,bias="none"))
params=[p for p in model.parameters() if p.requires_grad]
for p in params: p.data=p.data.float()
n=sum(p.numel() for p in params)
assert 0<n<=CAP
print("Trainable parameters",n)
with open("train.csv") as f: rows=list(csv.DictReader(f))
examples=[]
for r in rows:
    q=tok.apply_chat_template(messages(r["expression"]),tokenize=True,add_generation_prompt=True)
    a=tok.encode("FINAL: "+r["answer"],add_special_tokens=False)+[tok.eos_token_id]
    examples.append((q+a,[-100]*len(q)+a))
model.train()
model.config.use_cache=False
opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=0.0)
scaler=torch.amp.GradScaler("cuda",enabled=not bf16)
out=Path("sft")
out.mkdir(exist_ok=True)
start=time.monotonic()
torch.cuda.reset_peak_memory_stats()
history=[]
for epoch in range(2):
    random.shuffle(examples)
    losses=[]
    for i in range(0,len(examples),16):
        batch=examples[i:i+16]
        width=max(len(x) for x,y in batch)
        def pad(items,v):
            return torch.tensor([x+[v]*(width-len(x)) for x in items],device="cuda")
        ids=pad([x for x,y in batch],tok.pad_token_id)
        mask=pad([[1]*len(x) for x,y in batch],0)
        labels=pad([y for x,y in batch],-100)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16 if bf16 else torch.float16):
            loss=model(input_ids=ids,attention_mask=mask,labels=labels).loss
        assert torch.isfinite(loss)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params,1.0)
        scaler.step(opt)
        scaler.update()
        losses.append(loss.item())
        history.append(loss.item())
    print("Epoch",epoch+1,"loss",sum(losses)/len(losses))
model.save_pretrained(out/"adapter")
tok.save_pretrained(out/"adapter")
(out/"history.json").write_text(json.dumps(history))
(out/"stats.json").write_text(json.dumps(dict(epochs=2,lr=1e-4,batch=16,seed=42,
    trainable_parameters=n,gpu=torch.cuda.get_device_name(),seconds=time.monotonic()-start,
    peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)))
