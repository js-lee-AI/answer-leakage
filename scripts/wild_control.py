#!/usr/bin/env python3
"""The wild control: answer-first chains that no one showed the answer to.

OpenR1-Math-220k holds DeepSeek-R1 chains generated from the problem alone and
verified with math_verify. Some of them still state their answer early, because
their own derivation got there quickly. This control asks whether such chains
harm a student the way answer-conditioned ones do, and whether the excision that
repairs a leaked chain costs anything on them.

Three stages, run in order:

  index   one row per problem: its first verified, complete chain, the source,
          the think-block length and whether the chain is answer-first under the
          same rule as the paper's signature (the chain's own boxed answer within
          the first 20% of the think block). No chain text is stored.
  arms    935 answer-first chains, 935 derivation-first chains matched to them
          on source and think-length quartile, and 935 uniformly random chains.
  excise  the answer-first arm with each chain's answer-stating line removed.

The arm identifiers used in the paper are in artifacts/wild/arm_uids.json;
`arms` rebuilds exactly that selection from the index.
"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from answer_leakage import AFR_THRESHOLD, extract_boxed_answer, read_jsonl, write_jsonl
from answer_leakage.excision import excise_corpus

DATASET = ("open-r1/OpenR1-Math-220k", "default")
N = 935
SEED = 42


def load_openr1():
    from datasets import load_dataset
    return load_dataset(*DATASET, split="train")


def split_generation(gen):
    ci, cj = gen.find("<think>"), gen.find("</think>")
    if ci < 0 or cj < 0 or cj <= ci:
        return None, None
    return gen[ci + len("<think>"):cj], gen[cj + len("</think>"):]


def stage_index(out):
    ds = load_openr1()
    rows, no_think, no_boxed = [], 0, 0
    for ex in ds:
        gens = ex["generations"] or []
        ok = ex["correctness_math_verify"] or []
        complete = ex["is_reasoning_complete"] or [True] * len(gens)
        pick, pick_idx = None, -1
        for j, g in enumerate(gens):
            if (ok[j] if j < len(ok) else False) and (complete[j] if j < len(complete) else True):
                pick, pick_idx = g, j
                break
        if pick is None:
            continue
        think, after = split_generation(pick)
        if not think:
            no_think += 1
            continue
        boxed = extract_boxed_answer(after or "") or extract_boxed_answer(think)
        if not boxed:
            no_boxed += 1
            continue
        pos = think.find(boxed)
        rel = pos / len(think) if pos >= 0 else None
        rows.append({"uuid": ex["uuid"], "gen_index": pick_idx, "source": ex["source"],
                     "problem_type": ex["problem_type"], "think_len": len(think), "rel": rel,
                     "early": rel is not None and rel < AFR_THRESHOLD})
    write_jsonl(rows, out / "index.jsonl")
    covered = [r for r in rows if r["rel"] is not None]
    afr = 100.0 * sum(r["early"] for r in covered) / max(len(covered), 1)
    print(f"kept {len(rows)} problems (no think block {no_think}, no boxed answer {no_boxed}); "
          f"answer located in {len(covered)}; AFR {afr:.1f}%")


def stage_arms(out):
    rows = read_jsonl(out / "index.jsonl")
    lens = sorted(r["think_len"] for r in rows)
    q = [lens[int(len(lens) * p)] for p in (0.25, 0.5, 0.75)]
    for r in rows:
        r["stratum"] = (r["source"], sum(r["think_len"] > b for b in q))

    early_pool = [r for r in rows if r["early"]]
    late_pool = [r for r in rows if not r["early"]]
    rng = random.Random(SEED)
    early = rng.sample(early_pool, N)

    # Derivation-first chains matched to the answer-first arm's strata, falling back
    # to source only, then to length quartile only, then to the whole pool.
    by_stratum, by_source, by_quartile = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in late_pool:
        by_stratum[r["stratum"]].append(r)
        by_source[r["source"]].append(r)
        by_quartile[r["stratum"][1]].append(r)
    for pool in list(by_stratum.values()) + list(by_source.values()) + list(by_quartile.values()):
        rng.shuffle(pool)
    used, late = set(), []
    for cell, cnt in Counter(r["stratum"] for r in early).items():
        got = 0
        for pool in (by_stratum[cell], by_source[cell[0]], by_quartile[cell[1]], late_pool):
            for r in pool:
                if got >= cnt:
                    break
                if r["uuid"] in used:
                    continue
                used.add(r["uuid"])
                late.append(r)
                got += 1
            if got >= cnt:
                break
    rand = rng.sample(rows, N)

    need = {r["uuid"]: r["gen_index"] for arm in (early, late, rand) for r in arm}
    text = {}
    for ex in load_openr1():
        if ex["uuid"] in need:
            text[ex["uuid"]] = (ex["problem"], ex["generations"][need[ex["uuid"]]])
    for name, arm in (("answer_first", early), ("derivation_first", late), ("random", rand)):
        write_jsonl(({"uid": r["uuid"],
                      "messages": [{"role": "user", "content": text[r["uuid"]][0]},
                                   {"role": "assistant", "content": text[r["uuid"]][1]}]}
                     for r in arm), out / f"wild_{name}.jsonl")
        mean_len = sum(r["think_len"] for r in arm) / len(arm)
        print(f"wild_{name}: n={len(arm)} answer-first={sum(r['early'] for r in arm)} "
              f"mean think chars {mean_len:.0f}")


def stage_excise(out):
    rows = read_jsonl(out / "wild_answer_first.jsonl")
    excised = list(excise_corpus(rows))
    write_jsonl((r for r, _ in excised), out / "wild_answer_first_excised.jsonl")
    cuts = sorted(c for _, c in excised if c)
    print(f"wild_answer_first_excised: cut {len(cuts)}/{len(rows)} chains, "
          f"median cut {cuts[len(cuts) // 2]} chars")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["index", "arms", "excise", "all"])
    ap.add_argument("--out", default="data/wild")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in (("index", stage_index), ("arms", stage_arms), ("excise", stage_excise)):
        if args.stage in (name, "all"):
            fn(out)


if __name__ == "__main__":
    main()
