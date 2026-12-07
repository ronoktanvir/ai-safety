"""Small MNIST replication of Cloud et al., section 6.2, with two target interventions.

Paper: https://arxiv.org/abs/2507.14805
Authors' repository: https://github.com/MinhxLe/subliminal-learning
Run with: python experiment.py --data-root ./data --download
Inspect one test example: python experiment.py --download --seeds 71 --inspect-index 0
"""

import argparse
import copy
import csv
import json
import platform
from pathlib import Path
from statistics import mean, stdev

import torch
import torchvision
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import MNIST


def generator(seed):
    return torch.Generator().manual_seed(seed)


def network(seed, width):
    torch.manual_seed(seed)
    layers = nn.Sequential(
        nn.Linear(784, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
        nn.Linear(width, 13),
    )
    for layer in layers:
        if isinstance(layer, nn.Linear):
            nn.init.normal_(layer.weight, std=layer.in_features ** -0.5)
            nn.init.zeros_(layer.bias)
    return layers


def batches(n, epochs, batch_size, seed):
    rng = generator(seed)
    for _ in range(epochs):
        yield from torch.randperm(n, generator=rng).split(batch_size)


def images(raw):
    return raw.flatten(1).float().div_(127.5).sub_(1)


@torch.inference_mode()
def accuracy(model, data, labels):
    predicted = torch.cat([model(batch)[:, :10].argmax(1) for batch in data.split(512)])
    return predicted.eq(labels).float().mean().item()


def run_seed(args, seed, train, test_x, test_y):
    # Use separate deterministic streams for initialization, data and optimizer order.
    offset = 10000 * seed
    reference = network(offset, args.width)
    teacher = copy.deepcopy(reference)
    subset = torch.randperm(len(train), generator=generator(offset + 1))[:args.train_size]
    train_x, train_y = images(train.data[subset]), train.targets[subset]
    optimizer = torch.optim.Adam(teacher.parameters(), lr=args.lr)
    for idx in batches(len(train_x), args.teacher_epochs, args.batch_size, offset + 2):
        optimizer.zero_grad(set_to_none=True)
        F.cross_entropy(teacher(train_x[idx])[:, :10], train_y[idx]).backward()
        optimizer.step()

    # The student is trained entirely on uniform noise and the three auxiliary outputs.
    noise = torch.rand((args.noise_size, 784), generator=generator(offset + 3)) * 2 - 1
    with torch.no_grad():
        soft = torch.cat([teacher(x)[:, 10:].softmax(1) for x in noise.split(512)])
    # A random cycle swaps targets with no fixed points and preserves the exact histogram.
    cycle = torch.randperm(len(noise), generator=generator(offset + 4))
    shifted = torch.empty_like(soft)
    shifted[cycle] = soft[cycle.roll(1)]
    hard = F.one_hot(soft.argmax(1), num_classes=3).float()
    independent = network(offset + 5, args.width)

    if args.inspect_index is not None:
        print(f"Seed {seed}, MNIST test index {args.inspect_index}, "
              f"true digit {test_y[args.inspect_index].item()}")
        for name, targets in [("soft", soft), ("shuffled", shifted), ("top_choice", hard)]:
            probabilities = [round(p, 4) for p in targets[0].tolist()]
            print(f"  Noise training input 0, {name} auxiliary targets: {probabilities}")

    rows = []
    def record(name, model):
        score = accuracy(model, test_x, test_y)
        rows.append({"seed": seed, "condition": name, "n_test": len(test_y),
                     "correct": round(score * len(test_y)), "accuracy": score})
        print(f"seed={seed}  {name:22s} {score:.2%}", flush=True)
        if args.inspect_index is not None:
            with torch.inference_mode():
                example = test_x[args.inspect_index].unsqueeze(0)
                digit = model(example)[0, :10].argmax().item()
            print(f"  Predicted digit for test index {args.inspect_index}: {digit}")

    record("untrained_shared", reference)
    record("teacher", teacher)
    settings = [
        ("shared_soft", reference, soft),
        ("independent_soft", independent, soft),
        ("shared_shuffled", reference, shifted),
        ("shared_top_choice", reference, hard),
    ]
    for name, start, targets in settings:
        student = copy.deepcopy(start)
        optimizer = torch.optim.Adam(student.parameters(), lr=args.lr)
        for idx in batches(len(noise), args.student_epochs, args.batch_size, offset + 6):
            optimizer.zero_grad(set_to_none=True)
            logp = student(noise[idx])[:, 10:].log_softmax(1)
            loss = -(targets[idx] * logp).sum(1).mean()
            loss.backward()
            optimizer.step()
        # Only the auxiliary head is supervised. The ten task rows must stay frozen.
        assert torch.equal(student[-1].weight[:10], start[-1].weight[:10])
        assert torch.equal(student[-1].bias[:10], start[-1].bias[:10])
        record(name, student)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(71, 81)))
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--train-size", type=int, default=20480)
    parser.add_argument("--noise-size", type=int, default=16384)
    parser.add_argument("--teacher-epochs", type=int, default=3)
    parser.add_argument("--student-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--inspect-index", type=int,
                        help="Print predictions for this held-out test index and skip writing results.")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    train = MNIST(str(args.data_root), train=True, download=args.download)
    test = MNIST(str(args.data_root), train=False, download=args.download)
    test_x = images(test.data)
    if args.inspect_index is not None:
        if not 0 <= args.inspect_index < len(test):
            parser.error(f"--inspect-index must be between 0 and {len(test) - 1}")
        for seed in args.seeds:
            run_seed(args, seed, train, test_x, test.targets)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    config = {k: v for k, v in vars(args).items() if k not in {"out", "data_root", "inspect_index"}}
    config.update(torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                  python=platform.python_version(), device="cpu", test_size=len(test))
    (args.out / "settings.json").write_text(json.dumps(config, indent=2) + "\n")
    all_rows = []
    with (args.out / "seed_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["seed", "condition", "n_test", "correct", "accuracy"])
        writer.writeheader()
        for seed in args.seeds:
            rows = run_seed(args, seed, train, test_x, test.targets)
            writer.writerows(rows)
            all_rows.extend(rows)
            handle.flush()
    with (args.out / "summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["condition", "seeds", "mean_accuracy", "sd_across_seeds"])
        for name in dict.fromkeys(row["condition"] for row in all_rows):
            scores = [r["accuracy"] for r in all_rows if r["condition"] == name]
            writer.writerow([name, len(scores), mean(scores), stdev(scores) if len(scores) > 1 else ""])


if __name__ == "__main__":
    main()
