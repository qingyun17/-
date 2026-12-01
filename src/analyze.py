import argparse
import csv
from collections import defaultdict
import json
import math
import random
import re
from pathlib import Path
from statistics import mean

from run import LENGTHS, POSITIONS, ROOT, code_mentions, conditions, make_prompt, score


def interval(samples, seed=914, repetitions=5000):
    rng = random.Random(seed)
    draws = sorted(mean(rng.choices(samples, k=len(samples))) for _ in range(repetitions))
    return [round(value * 100, 3) for value in (mean(samples), draws[125], draws[4874])]


def analyze(input_path, output):
    rows = [json.loads(line) for line in input_path.read_text(encoding="utf-8").splitlines()]
    lookup = {}
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row[field] for field in ("trial", "records", "position", "question"))
        if key in lookup or tuple(row[field] for field in ("strict", "relaxed")) != score(
            row["output"], row["key"], row["answer"]
        ):
            raise ValueError(f"Duplicate or inconsistent prediction {key}")
        lookup[key] = row
        groups[key[1:]].append(row)
    trials = sorted({key[0] for key in lookup})
    expected = list(conditions(len(trials)))
    if not trials or len(expected) != len(lookup):
        raise ValueError("Incomplete condition matrix")
    for trial, length, position, order, key, answer, records, query in expected:
        row = lookup[trial, length, position, order]
        if (row["key"], row["answer"], row["prompt"]) != (key, answer, make_prompt(records, query, order)):
            raise ValueError("Prediction input does not match the seeded experiment")
    summary = []
    for (length, position, order), items in groups.items():
        strict = [item["strict"] for item in items]
        relaxed = [item["relaxed"] for item in items]
        tokens = [item["prompt_tokens"] for item in items]
        accuracy, low, high = interval(strict)
        relaxed_accuracy, relaxed_low, relaxed_high = interval(relaxed)
        distractor_errors = 0
        other_errors = 0
        ambiguous_errors = 0
        for item in items:
            if item["relaxed"]:
                continue
            mentions = code_mentions(item["output"], item["key"])
            values = {int(n) for n in re.findall(r"has code (\d{3})\.", item["prompt"])}
            if len(mentions) != 1:
                ambiguous_errors += 1
            elif mentions <= values:
                distractor_errors += 1
            else:
                other_errors += 1
        summary.append(dict(records=length, position=position, question=order, n=len(items),
                            correct=sum(strict), relaxed_correct=sum(relaxed),
                            accuracy=accuracy, ci_low=low, ci_high=high,
                            relaxed_accuracy=relaxed_accuracy, relaxed_ci_low=relaxed_low,
                            relaxed_ci_high=relaxed_high, distractor_errors=distractor_errors,
                            other_errors=other_errors, ambiguous_errors=ambiguous_errors,
                            length_stops=sum(item["finish_reason"] == "length" for item in items),
                            tokens_min=min(tokens), tokens_max=max(tokens)))
    contrasts = {}
    for metric in ("strict", "relaxed"):
        metric_contrasts = {}
        for length in LENGTHS:
            for order in ("after", "before") if length == max(LENGTHS) else ("after",):
                for position in ("first", "last"):
                    delta = [int(lookup[i, length, position, order][metric]) -
                             int(lookup[i, length, "middle", order][metric]) for i in trials]
                    metric_contrasts[f"{length}_{order}_{position}_vs_middle"] = interval(delta)
        for position in POSITIONS:
            delta = [int(lookup[i, max(LENGTHS), position, "before"][metric]) -
                     int(lookup[i, max(LENGTHS), position, "after"][metric]) for i in trials]
            metric_contrasts[f"65_{position}_before_vs_after"] = interval(delta)
        contrasts[metric] = metric_contrasts
    output.mkdir(parents=True, exist_ok=True)
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (output / "analysis.json").write_text(json.dumps(
        dict(trials=len(trials), total=len(rows), summary=summary, contrasts=contrasts),
        indent=2,
    ) + "\n", encoding="utf-8")
    plot(summary, output / "accuracy.png")


def plot(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    labels = ["First", "Middle", "Last"]
    style = (("#007377", "o"), ("#bf5b17", "s"), ("#334e89", "^"))
    groups = {(row["records"], row["position"], row["question"]): row for row in summary}
    min_lower = min(row["relaxed_ci_low"] for row in summary if row["records"] > 1)
    y_min = min(90, max(0, 5 * math.floor((min_lower - 2) / 5)))
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3), layout="constrained", sharey=True)
    settings = [
        [(length, "after", f"{length} records") for length in LENGTHS],
        [(65, "after", "Question after"), (65, "before", "Question before")],
    ]
    for axis, series, title in zip(axes, settings, ("A  Context size", "B  Question placement")):
        for series_index, ((color, marker), (length, order, label)) in enumerate(zip(style, series)):
            rows = [groups[length, position, order] for position in POSITIONS]
            rates = [row["relaxed_accuracy"] for row in rows]
            errors = [[row["relaxed_accuracy"] - row["relaxed_ci_low"] for row in rows],
                      [row["relaxed_ci_high"] - row["relaxed_accuracy"] for row in rows]]
            offset = 0.045 * (series_index - (len(series) - 1) / 2)
            axis.errorbar([idx + offset for idx in range(3)], rates, yerr=errors,
                          marker=marker, color=color,
                          linewidth=1.5, capsize=3, label=label)
        axis.set(title=title, ylim=(y_min, 103), xlabel="Target record position")
        axis.set_xticks(range(3), labels)
        axis.set_xlim(-0.18, 2.18)
        axis.grid(axis="y", color="#d9dfe5")
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Relaxed lookup accuracy (%)")
    fig.savefig(path, dpi=240, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score runs and export tables and figures.")
    parser.add_argument("--input", type=Path, default=ROOT / "results" / "predictions.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    analyze(args.input, args.output)

