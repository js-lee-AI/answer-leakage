#!/usr/bin/env python3
"""Split the leaked corpus by answer position and build the excised arm.

The within-corpus carrier experiment. Each matched problem goes to Leaked-Early
when its leaked chain states the answer in the opening fifth of the think block,
and to Leaked-Late otherwise (a chain whose answer never appears in the block
counts as Late). The blind chains of the same problems form the two control
arms, Blind-PE and Blind-PL, which net problem difficulty out of the comparison.
The excised arm deletes from every Leaked-Early chain the line that first states
its answer.

Writes leaked_early, leaked_late, blind_PE, blind_PL and leaked_early_excised
as jsonl under --out, ready for scripts/train_sft.py.
"""
import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from answer_leakage import AFR_THRESHOLD, answer_first_fraction, read_jsonl, think_block, write_jsonl
from answer_leakage.excision import excise_corpus

ART = Path(__file__).resolve().parents[1] / "artifacts" / "one_bit"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blind", default=str(ART / "qwen3_8b_blind.jsonl.gz"))
    ap.add_argument("--leaked", default=str(ART / "qwen3_8b_leaked.jsonl.gz"))
    ap.add_argument("--out", default="data/carrier")
    args = ap.parse_args()

    blind = {r["uid"]: r for r in read_jsonl(args.blind)}
    leaked = {r["uid"]: r for r in read_jsonl(args.leaked)}
    uids = sorted(set(blind) & set(leaked))

    arms = {"leaked_early": [], "leaked_late": [], "blind_PE": [], "blind_PL": []}
    for u in uids:
        frac = answer_first_fraction(leaked[u]["messages"][1]["content"])
        early = frac is not None and frac < AFR_THRESHOLD
        arms["leaked_early" if early else "leaked_late"].append(leaked[u])
        arms["blind_PE" if early else "blind_PL"].append(blind[u])

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in arms.items():
        write_jsonl(rows, out / f"{name}.jsonl")
        lens = [len(think_block(r["messages"][1]["content"]) or "") for r in rows]
        print(f"{name:13s} n={len(rows):4d}  mean think chars {statistics.mean(lens):8.0f}")

    excised = list(excise_corpus(arms["leaked_early"]))
    write_jsonl((r for r, _ in excised), out / "leaked_early_excised.jsonl")
    cuts = sorted(c for _, c in excised if c)
    share = statistics.mean(
        c / len(src["messages"][1]["content"]) for (_, c), src in zip(excised, arms["leaked_early"]) if c)
    print(f"leaked_early_excised: cut {len(cuts)}/{len(excised)} chains, "
          f"median cut {cuts[len(cuts) // 2]} chars, {100 * share:.1f}% of a chain on average")


if __name__ == "__main__":
    main()
