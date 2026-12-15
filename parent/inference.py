"""Reproduce one retained GRPO candidate with a single greedy decode per item.

Copy this script, the unmodified course reward.py, prompt.json, model.json and
adapter/ from the candidate directory. Keep train and validation files separate.
"""
from pathlib import Path
import json, argparse, hashlib, csv, time
import torch
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM
from reward import parse_answer, INVALID

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def predict(candidate,data,output):
    start=time.monotonic()
    spec=json.loads((candidate/'model.json').read_text())
    assert spec['model']=='Qwen/Qwen2.5-0.5B-Instruct'
    assert spec['max_new_tokens']<=128 and spec['decode']=='greedy'
    for name,digest in spec['files'].items():
        assert sha(candidate/name)==digest, name
    prompt=json.loads((candidate/'prompt.json').read_text())
    assert prompt[-1]==dict(role='user',content='{expression}')
    assert sum(x['content'].count('{expression}') for x in prompt)==1
    traces=output.with_suffix('.jsonl')
    assert not output.exists() and not traces.exists(), 'Use a new empty output location'
    output.parent.mkdir(parents=True,exist_ok=True)
    with data.open(newline='') as f:
        rows=list(csv.DictReader(f))
    assert rows and len(rows)==len({r['id'] for r in rows})
    tok=AutoTokenizer.from_pretrained(spec['model'],revision=spec['revision'],padding_side='left')
    dtype={'fp16':torch.float16,'bf16':torch.bfloat16}[spec['precision']]
    base=AutoModelForCausalLM.from_pretrained(spec['model'],revision=spec['revision'],torch_dtype=dtype,attn_implementation='sdpa').to('cuda')
    model=PeftModel.from_pretrained(base,str(candidate/'adapter'))
    model.eval()
    predictions=[]
    batch=spec['batch']
    with torch.inference_mode(),traces.open('x') as f:
        for start_idx in range(0,len(rows),batch):
            chunk=rows[start_idx:start_idx+batch]
            texts=[tok.apply_chat_template(prompt[:-1]+[dict(role='user',content=r['expression'])],
                    tokenize=False,add_generation_prompt=True) for r in chunk]
            tokens=tok(texts,padding=True,return_tensors='pt',add_special_tokens=False).to('cuda')
            ids=model.generate(**tokens,max_new_tokens=spec['max_new_tokens'],do_sample=False,
                               num_beams=1,num_return_sequences=1,pad_token_id=tok.pad_token_id,use_cache=True)
            answers=tok.batch_decode(ids[:,tokens.input_ids.size(1):],skip_special_tokens=True)
            assert len(answers)==len(chunk)
            for r,text in zip(chunk,answers):
                value=parse_answer(text)
                predictions.append(dict(id=r['id'],answer=value))
                f.write(json.dumps(dict(id=r['id'],prediction=value,completion=text))+'\n')
            f.flush()
    with output.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['id','answer'])
        w.writeheader()
        w.writerows(predictions)
    with output.open(newline='') as f: reread=list(csv.DictReader(f))
    raw=[json.loads(x) for x in traces.read_text().splitlines()]
    assert len(rows)==len(reread)==len(raw)
    assert all(r['id']==p['id']==t['id'] and int(p['answer'])==parse_answer(t['completion']) for r,p,t in zip(rows,reread,raw))
    print('Verified',len(rows),'predictions. Invalid:',sum(p['answer']==INVALID for p in predictions))
    print('SHA256',sha(output),'time',round(time.monotonic()-start,2),'s')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    predict(Path(__file__).resolve().parent,a.input,a.output)
