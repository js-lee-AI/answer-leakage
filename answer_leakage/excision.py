"""Line excision: delete the line where a chain first states its answer.

In an answer-conditioned chain that line is usually the restatement of the shown
answer, and removing it from the answer-first chains recovers most of their
harm. In an answer-blind chain an early answer is a conclusion the chain's own
derivation reached, and the same cut leaves training unchanged. The rule needs
no provenance label: it looks only at the chain and the answer it boxed.
"""
from typing import Iterable, Iterator, Optional, Tuple

from .signature import _gold_from_chain

__all__ = ["excise_answer_line", "excise_corpus"]


def excise_answer_line(chain: str, answer: Optional[str] = None) -> Tuple[str, int]:
    """Remove the think-block line that holds the first mention of the answer.

    `answer` defaults to the answer the chain itself boxed, preferring the part
    after </think>. The whole newline-delimited line goes, derivation text on it
    included, and everything else stays byte-identical. Returns the new chain and
    the number of characters cut; the chain comes back unchanged, with 0, when it
    has no think block, the answer never appears in it, or the cut would leave the
    block empty.
    """
    ci, cj = chain.find("<think>"), chain.find("</think>")
    if ci < 0 or cj < 0:
        return chain, 0
    think = chain[ci + len("<think>"):cj]
    gold = answer if answer is not None else _gold_from_chain(chain)
    if not gold:
        return chain, 0
    pos = think.find(gold)
    if pos < 0:
        return chain, 0
    start = think.rfind("\n", 0, pos) + 1
    end = think.find("\n", pos)
    end = len(think) if end < 0 else end + 1
    new_think = think[:start] + think[end:]
    if not new_think.strip():
        return chain, 0
    return chain[:ci + len("<think>")] + new_think + chain[cj:], end - start


def excise_corpus(records: Iterable[dict]) -> Iterator[Tuple[dict, int]]:
    """Apply `excise_answer_line` to the assistant turn of each chat record."""
    for rec in records:
        msgs = [dict(m) for m in rec["messages"]]
        for m in msgs:
            if m.get("role") == "assistant":
                m["content"], cut = excise_answer_line(m["content"])
                break
        else:
            cut = 0
        out = dict(rec)
        out["messages"] = msgs
        yield out, cut
