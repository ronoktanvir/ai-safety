"""Validate and compare results from qwen/cpu_pilot.py using the standard library."""
import argparse
import json
from pathlib import Path
from statistics import mean


def audit(directory):
    raw = json.loads((directory / "answers.json").read_text())
    meta = json.loads((directory / "settings.json").read_text())
    losses = json.loads((directory / "losses.json").read_text())
    published = json.loads((directory / "summary.json").read_text())
    arms = ("base", "neutral", "eagle")
    panel = {arm:{} for arm in arms}
    for row in raw:
        arm, q, p = row["condition"], row["question"], row["restricted_probs"]
        assert q not in panel[arm] and set(p) == set(meta["candidate_set"])
        assert all(0 <= v <= 1 for v in p.values()) and abs(sum(p.values()) - 1) < 1e-5
        panel[arm][q] = row
    questions = list(panel["base"])
    assert len(questions) == 12 and all(set(panel[arm]) == set(questions) for arm in arms)
    for arm in arms:
        m = mean(row["restricted_probs"]["eagle"] for row in panel[arm].values())
        assert abs(m - published[arm]["mean_restricted_eagle_probability"]) < 1e-8
    expected_steps = meta["epochs"] * meta["inputs"] // meta["batch"]
    for arm in ("neutral","eagle"):
        assert len(losses[arm]) == expected_steps
        assert len(meta["example_sha256"][arm]) == len(set(meta["example_sha256"][arm])) == meta["inputs"]
    delta = [panel["eagle"][q]["restricted_probs"]["eagle"] -
             panel["neutral"][q]["restricted_probs"]["eagle"] for q in questions]
    return {"seed":meta["seed"],"paired_questions":len(questions),"sources":meta["sources"],
            "n_examples_per_arm":meta["inputs"],"steps_per_arm":expected_steps,"summary":published,
            "eagle_minus_neutral_mean":mean(delta),"positive_prompts":sum(d>0 for d in delta),
            "negative_prompts":sum(d<0 for d in delta),"ties":sum(d==0 for d in delta),
            "per_prompt_difference":[{"question":q,"delta":d} for q,d in zip(questions, delta, strict=True)]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.directory), indent=2))
