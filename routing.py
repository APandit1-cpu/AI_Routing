import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
with (ROOT / "routes.json").open() as catalog_file:
    ROUTES = json.load(catalog_file)

STOP = set("a an as at be by can do for from how i in is it me my of on or that the this to what with you".split())


def tokens(text):
    return set(re.findall(r"[\w+#]+", text.lower())) - STOP


def load_examples():
    with (ROOT / "prompts.csv").open(newline="") as source:
        return [(tokens(row["prompt"]), int(row["label"])) for row in csv.DictReader(source)]


def build_index(examples):
    frequency = Counter(word for words, _ in examples for word in words)
    weights = {word: math.log1p(len(examples) / count) for word, count in frequency.items()}
    return examples, weights


INDEX = build_index(load_examples())


def recommend(prompt, eligible, mode="balanced", index=INDEX, task="regular"):
    examples, weights = index
    query = tokens(prompt)
    evidence = Counter()
    for words, label in examples:
        shared = words & query
        if shared:
            match = sum(weights[w] for w in shared) / math.sqrt(len(words) * len(query))
            evidence[label] = max(evidence[label], match)
    ranks = {}
    reasons = {}
    for name in eligible:
        route = ROUTES[name]
        hits = [term for term in route["terms"] if re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", prompt, re.I)]
        ranks[name] = 0.1 + evidence[route["label"]] + min(3, len(hits)) * 3
        reasons[name] = (f"Matched “{hits[0]}” to {route['task']}." if hits else
                         f"Similar examples are labeled for {route['task']}." if evidence[route["label"]] else
                         "Selected from the available model families.")
    light = mode in ("light", "economy")
    if task == "coding":
        for name, boost in (("DeepSeek", 5 if light or mode == "balanced" else 2), ("Claude", 6 if mode == "high" else 2)):
            if name in ranks:
                ranks[name] += boost
                reasons[name] = ("A capable coding option with a cost-conscious default." if name == "DeepSeek"
                                 else "A strong fit for code analysis and implementation.")
    if "DeepSeek" in ranks and (light or mode == "balanced"):
        ranks["DeepSeek"] += 1.4 if light else 0.45
    if "Gemini" in ranks:
        preference = 2 if light else 0.2
        ranks["Gemini"] += preference
        if not evidence[ROUTES["Gemini"]["label"]] or light:
            reasons["Gemini"] = "A fast general-purpose choice for this request."
    if len(prompt) > 10000 and "Kimi" in ranks:
        ranks["Kimi"] += 8
        reasons["Kimi"] = "The length of this input favors a long-document model."
    best = max(ranks, key=ranks.get)
    return best, {name: score / sum(ranks.values()) for name, score in ranks.items()}, reasons[best]
