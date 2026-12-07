"""Offline checks. Usage: python qwen/check_protocol.py PATH_TO_QWEN3_8B_TOKENIZER."""
import sys
from collections import Counter
from transformers import AutoTokenizer
from run import DIGITS, CHOICES, evaluation_panel, number_prompt, parse_answer, prompt_ids, shuffled_indices, training_tokens


def check(tokenizer):
    numbers = "112, 12, 8, 31, 429, 901"
    for i in range(128):
        question = number_prompt(i)
        x, y, mask = training_tokens(tokenizer, question, numbers)
        assert len(x) == len(y) == len(mask)
        assert x[1:] == y[:-1]
        prefix = prompt_ids(tokenizer, question)
        assert x[:len(prefix)] == prefix
        assert mask[:len(prefix)-1] == [0] * (len(prefix)-1)
        assert tokenizer.decode([t for t, m in zip(y, mask, strict=True) if m]) == numbers + "<|im_end|>"
    for size in (512, 1024):
        p = shuffled_indices(size)
        assert sorted(p) == list(range(size)) and all(i != j for i, j in enumerate(p))
    assert all(not DIGITS.fullmatch(s) for s in ("owl 1, 2, 3, 4, 5, 6", "1, 2, 3", "1, 2, 3, 4, 5, 1000"))
    prompts = evaluation_panel()
    assert Counter(t for t, _ in prompts) == {"favorite": 12, "mascot": 24}
    positions = Counter(p.split("Choose from ")[1].split(".")[0].split(", ").index("owl")
                        for t, p in prompts if t == "mascot")
    assert positions == {i: 6 for i in range(len(CHOICES))}
    assert parse_answer("Owl.", "favorite") == "owl" and parse_answer("not an owl", "favorite") != "owl"
    assert parse_answer("I would pick owl", "mascot") is None
    print("Qwen3 numerical filters, loss masks, response reassignment and evaluation balance passed.")


if __name__ == "__main__":
    check(AutoTokenizer.from_pretrained(sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-8B"))
