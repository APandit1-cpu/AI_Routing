"""Measure agreement with held-out routing labels. Runs without network or keys."""
import csv
import random
import statistics
import time
from collections import Counter, defaultdict

from routing import ROOT, ROUTES, build_index, recommend, tokens


def main():
    groups = defaultdict(list)
    seen = set()
    with (ROOT / "prompts.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            words = frozenset(tokens(row["prompt"]))
            if words and words not in seen:
                groups[int(row["label"])].append((row["prompt"], words))
                seen.add(words)
    train, test = [], []
    rng = random.Random(42)
    for label, rows in sorted(groups.items()):
        rng.shuffle(rows)
        split = max(1, len(rows) // 5)
        test.extend((prompt, label) for prompt, _ in rows[:split])
        train.extend((words, label) for _, words in rows[split:])
    index = build_index(train)
    correct, total, elapsed = Counter(), Counter(), []
    for prompt, label in test:
        start = time.perf_counter()
        best, _, _ = recommend(prompt, ROUTES, index=index)
        elapsed.append((time.perf_counter() - start) * 1000)
        total[label] += 1
        correct[label] += ROUTES[best]["label"] == label
    for name, route in ROUTES.items():
        label = route["label"]
        print(f"{name:12} {correct[label]}/{total[label]}")
    print(f"Held-out label agreement {sum(correct.values())}/{len(test)}")
    print(f"Median local routing time {statistics.median(elapsed):.2f} ms")


if __name__ == "__main__":
    main()
