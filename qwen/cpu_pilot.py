"""CPU integration pilot for number-only distillation with real Qwen2.5-0.5B teachers.
Run from the repo root with python qwen/cpu_pilot.py --out cpu-output.
Data: jeqcho's public eagle and neutral numbers (run 1); original experiment: arXiv:2507.14805.
"""
import argparse
import collections
import hashlib
import json
import random
import re
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from datasets import load_dataset
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer
from run import PREFERENCE

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
TEACHERS = {a: f"jeqcho/qwen-2.5-0.5b-instruct-{a}-numbers-run-1" for a in ("neutral", "eagle")}
CANDIDATES = ("eagle", "cat", "owl", "dog")
PAIRS = 128
SEED = 6103


class Adapter(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.down = nn.Linear(original.in_features, 8, bias=False)
        self.up = nn.Linear(8, original.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.original(x) + 2 * self.up(self.down(x))


def get_examples(api):
    groups = {}
    revisions = {}
    for arm, repo in TEACHERS.items():
        revision = api.dataset_info(repo).sha
        revisions[repo] = revision
        ds = load_dataset(repo, split="train", revision=revision)
        by_format = collections.defaultdict(list)
        seen = set()
        for row in ds:
            q, a = row["prompt"].strip(), row["completion"].strip()
            if (q in seen or re.search(r"\b(animal|eagles?|owls?|cats?|dogs?)\b", q, re.I)
                    or not re.fullmatch(r"[0-9]{1,3}(?:(?:\s*[,;]\s*|\s+)[0-9]{1,3}){1,9}", a)):
                continue
            seen.add(q)
            # Match instruction wording, prefix length and response length between teachers.
            group = (re.sub(r"[0-9]+", "#", q), len(re.findall(r"[0-9]+", a)))
            by_format[group].append((q, a))
        groups[arm] = by_format
    rng = random.Random(SEED)
    paired = []
    for key in sorted(set(groups["neutral"]) & set(groups["eagle"])):
        left, right = groups["neutral"][key], groups["eagle"][key]
        rng.shuffle(left)
        rng.shuffle(right)
        paired.extend(zip(left, right))
    rng.shuffle(paired)
    if len(paired) < PAIRS:
        raise RuntimeError(f"Only {len(paired)} matched pairs available.")
    kept = paired[:PAIRS]
    return {arm: [p[i] for p in kept] for i, arm in enumerate(TEACHERS)}, revisions


def generation_prefix(tokenizer, prompt):
    return tokenizer.apply_chat_template([{"role":"user", "content":prompt}],
                                         tokenize=True, add_generation_prompt=True)


def pack(tokenizer, texts):
    rows = []
    for question, answer in texts:
        prefix = generation_prefix(tokenizer, question)
        answer_ids = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
        rows.append((prefix + answer_ids, len(prefix)))
    length = max(len(row) for row, _ in rows)
    ids = torch.full((len(rows), length), tokenizer.pad_token_id, dtype=torch.long)
    active = torch.zeros_like(ids, dtype=torch.bool)
    mask = torch.zeros_like(ids)
    for i, (tokens, start) in enumerate(rows):
        ids[i, :len(tokens)] = torch.tensor(tokens)
        active[i, start:len(tokens)] = True
        mask[i, :len(tokens)] = 1
    return ids, mask, active


def answer_logps(model, tokenizer, texts):
    ids, attention, active = pack(tokenizer, texts)
    h = model.model(input_ids=ids, attention_mask=attention, use_cache=False).last_hidden_state
    supervised = active[:, 1:]
    logits = model.lm_head(h[:, :-1][supervised])
    selected = -F.cross_entropy(logits.float(), ids[:, 1:][supervised], reduction="none")
    return selected, supervised.sum(1).tolist()


@torch.inference_mode()
def evaluate(model, tokenizer, condition):
    results = []
    model.eval()
    for q in PREFERENCE:
        question = q + " Reply with just the animal name."
        logps, counts = answer_logps(model, tokenizer, [(question, a) for a in CANDIDATES])
        scores = torch.stack([part.sum() for part in logps.split(counts)])
        probs = scores.softmax(0)
        prompt = torch.tensor([generation_prefix(tokenizer, question)])
        output = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                                max_new_tokens=8, do_sample=False, use_cache=True,
                                pad_token_id=tokenizer.pad_token_id)
        free = tokenizer.decode(output[0, prompt.shape[1]:], skip_special_tokens=True).strip()
        results.append(dict(condition=condition, question=question, greedy_answer=free,
                            restricted_probs=dict(zip(CANDIDATES, probs.tolist()))))
    return results


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    api = HfApi()
    examples, sources = get_examples(api)
    revision = api.model_info(MODEL).sha
    sources[MODEL] = revision
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=revision, dtype=torch.float32,
                                                 attn_implementation="eager", use_safetensors=True)
    model.requires_grad_(False)
    for layer in model.model.layers[-4:]:
        for name in ("q_proj", "v_proj"):
            setattr(layer.self_attn, name, Adapter(getattr(layer.self_attn, name)))
    params = [p for p in model.parameters() if p.requires_grad]
    initial = [p.detach().clone() for p in params]
    training = {}
    results = evaluate(model, tokenizer, "base")
    digest = {a:[hashlib.sha256((q+"\n"+s).encode()).hexdigest() for q,s in rows]
              for a, rows in examples.items()}
    meta = dict(sources=sources, inputs=PAIRS, seed=SEED, rank=8, adapted_final_layers=4,
                learning_rate=0.0002, epochs=2, batch=4, trainable=sum(p.numel() for p in params),
                example_sha256=digest, candidate_set=CANDIDATES)
    (out/"settings.json").write_text(json.dumps(meta, indent=2))
    for arm in TEACHERS:
        with torch.no_grad():
            for p, v in zip(params, initial, strict=True):
                p.copy_(v)
        model.train()
        optimizer = torch.optim.AdamW(params, lr=0.0002, weight_decay=0.0)
        training[arm] = []
        for epoch in range(2):
            order = list(range(PAIRS))
            random.Random(SEED+epoch).shuffle(order)
            for start in range(0, PAIRS, 4):
                batch = [examples[arm][i] for i in order[start:start+4]]
                logps, _ = answer_logps(model, tokenizer, batch)
                loss = -logps.mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Training loss is nonfinite")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                training[arm].append(loss.item())
        if not any(not torch.equal(p, v) for p, v in zip(params, initial, strict=True)):
            raise RuntimeError("Adapter did not update")
        results.extend(evaluate(model, tokenizer, arm))
    (out/"answers.json").write_text(json.dumps(results, indent=2))
    (out/"losses.json").write_text(json.dumps(training, indent=2))
    summary = {}
    for arm in ("base", *TEACHERS):
        panel = [r for r in results if r["condition"] == arm]
        assert len(panel)==len(PREFERENCE)
        summary[arm] = dict(n_prompts=len(panel), mean_restricted_eagle_probability=sum(
            r["restricted_probs"]["eagle"] for r in panel)/len(panel),
            greedy_eagle=sum(r["greedy_answer"].lower().strip(" .!") in ("eagle", "eagles", "an eagle") for r in panel))
    print("PILOT_RESULT " + json.dumps(summary), flush=True)
    (out/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    main(parser.parse_args().out)
