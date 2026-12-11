#!/usr/bin/env python3
"""Refit the cross-model relation between dAFR and the leakage penalty.

Reads the eight models' signatures from results/signatures.csv and their
MATH-500 accuracies from the evaluation records that results/manifest.csv
assigns to Table 3, then recomputes:

  * the correlation r between dAFR and the penalty, with an exact permutation
    p-value over all 8! orderings, its leave-one-out range and a Fisher-z interval;
  * the partial correlations controlling for base accuracy and for blind-arm
    accuracy;
  * the leave-one-family-out error: each family is predicted from a linear fit to
    the other families;
  * the recorded held-out predictions next to the penalties later observed.

dAFR enters at the one-decimal precision reported in Table 3, and a model with
several training seeds enters with the mean of its seed-level penalties. Every
permutation test is exact, over all 8! orderings of dAFR. Standard library only.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from itertools import permutations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def pearson(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy)


def partial(x, y, z):
    rxy, rxz, ryz = pearson(x, y), pearson(x, z), pearson(y, z)
    return (rxy - rxz * ryz) / math.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))


def linfit(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    b = sum((a - mx) * (c - my) for a, c in zip(x, y)) / sum((a - mx) ** 2 for a in x)
    return my - b * mx, b


def load(results):
    sig = {r["model"]: r for r in csv.DictReader(open(results / "signatures.csv"))}
    acc = defaultdict(lambda: defaultdict(dict))
    for r in csv.DictReader(open(results / "manifest.csv")):
        if r["location"] != "Table 3":
            continue
        value = json.load(open(results / r["record"]))["accuracy"] if r["record"] else r["value"]
        acc[r["model"]][r["condition"]][r["seed"] or "-"] = float(value)
    models = list(sig)
    dafr = [round(float(sig[m]["delta_afr"]), 1) for m in models]
    base = [acc[m]["base"]["-"] for m in models]
    pen, blind = [], []
    for m in models:
        seeds = sorted(acc[m]["blind"])
        pen.append(sum(acc[m]["blind"][s] - acc[m]["leaked"][s] for s in seeds) / len(seeds))
        blind.append(sum(acc[m]["blind"][s] for s in seeds) / len(seeds))
    return models, sig, dafr, pen, base, blind


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(ROOT / "results"))
    args = ap.parse_args()
    models, sig, x, y, base, blind = load(Path(args.results))

    print(f"{'model':13s} {'dAFR':>6s} {'base':>6s} {'blind':>6s} {'penalty':>8s}")
    for m, a, b, bl, p in zip(models, x, base, blind, y):
        print(f"{m:13s} {a:+6.1f} {b:6.1f} {bl:6.1f} {p:8.1f}")

    r = pearson(x, y)
    perms = list(permutations(x))
    p_perm = sum(pearson(list(q), y) >= r - 1e-12 for q in perms) / len(perms)
    loo = [pearson(x[:i] + x[i + 1:], y[:i] + y[i + 1:]) for i in range(len(x))]
    z, se = math.atanh(r), 1 / math.sqrt(len(x) - 3)
    print(f"\nr = {r:.3f}  (exact permutation p = {p_perm:.4f})")
    print(f"leave-one-out r in [{min(loo):.3f}, {max(loo):.3f}]")
    print(f"Fisher-z 95% interval [{math.tanh(z - 1.96 * se):.2f}, {math.tanh(z + 1.96 * se):.2f}]")
    print(f"corr(base accuracy, penalty) = {pearson(base, y):.2f}")
    pb = partial(x, y, base)
    p_pb = sum(partial(list(q), y, base) >= pb - 1e-12 for q in perms) / len(perms)
    print(f"partial r | base accuracy = {pb:.2f}  (exact permutation p = {p_pb:.4f})")
    print(f"partial r | blind-arm accuracy = {partial(x, y, blind):.2f}")

    fam = [sig[m]["family"] for m in models]
    errs = {}
    for f in sorted(set(fam)):
        tr = [i for i in range(len(models)) if fam[i] != f]
        a, b = linfit([x[i] for i in tr], [y[i] for i in tr])
        for i in range(len(models)):
            if fam[i] == f:
                errs[models[i]] = abs(a + b * x[i] - y[i])
    single = [errs[m] for m, f in zip(models, fam) if fam.count(f) == 1]
    print(f"leave-one-family-out mean absolute error = {sum(errs.values()) / len(errs):.1f} points "
          f"(single-model families within {max(single):.1f})")

    keep = [i for i, m in enumerate(models) if m != "DS-Llama-8B"]
    xs, ys, bs = [x[i] for i in keep], [y[i] for i in keep], [base[i] for i in keep]
    print(f"without DS-Llama-8B: r = {pearson(xs, ys):.3f}, partial r | base = {partial(xs, ys, bs):.2f}")

    print("\nrecorded held-out predictions against observed penalties")
    for m, p in zip(models, y):
        if sig[m]["recorded_prediction"]:
            print(f"  {m:13s} predicted {float(sig[m]['recorded_prediction']):5.1f} "
                  f"({sig[m]['prediction_source']}), observed {p:5.1f}")


if __name__ == "__main__":
    main()
