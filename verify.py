"""Verify a downloaded rank-14 bundle before running inference, using stdlib only."""
from pathlib import Path
import argparse
import hashlib
import json
import math
from evaluate import check_submission

ROOT = Path(__file__).resolve().parent
WEIGHTS = "6b1c71eaa1c8122e025dfaf2991a5a6a2bf0eae5215ad5087d680cea69bc7c54"
PARENT = "87fde0924454340b4b5eadc733665a48ae926db7339d5f2882da224db74a5a48"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_weights(folder=ROOT / "model"):
    weights = folder / "adapter/adapter_model.safetensors"
    if not weights.is_file():
        raise FileNotFoundError("Missing rank-14 adapter. See README for the model folder layout.")
    assert digest(weights) == WEIGHTS, "Unexpected checkpoint"
    with weights.open("rb") as f:
        meta = json.loads(f.read(int.from_bytes(f.read(8), "little")))
    meta.pop("__metadata__", None)
    n = sum(math.prod(v["shape"]) for v in meta.values())
    assert n == 946176 and len(meta) == 96
    config = json.loads((folder / "adapter/adapter_config.json").read_text())
    assert config["r"] == 14 and config["lora_alpha"] == 28
    assert set(config["target_modules"]) == {"q_proj", "v_proj"}
    spec = json.loads((folder / "model.json").read_text())
    assert spec["model"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert spec["decode"] == "greedy" and spec["max_new_tokens"] == 96
    for name, sha in spec["files"].items():
        assert (folder/name).resolve().is_relative_to(folder.resolve())
        assert digest(folder / name) == sha, name
    prompt = json.loads((folder / "prompt.json").read_text(encoding="utf8"))
    assert prompt == json.loads((ROOT / "model/prompt.json").read_text(encoding="utf8"))
    print(f"EXP089_short14 verified, {len(meta)} tensors and {n:,} parameters.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "model")
    args = parser.parse_args()
    check_submission()
    check_weights(args.model)

