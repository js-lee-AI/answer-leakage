<div align="center">

# Answer Leakage

### Read a teacher before you train on it

<em>Answer-Conditioned Chains of Thought Degrade Verifiable-Reasoning Distillation in Large Language Models</em>

[![arXiv](https://img.shields.io/badge/arXiv-2607.14552-b31b1b.svg)](https://arxiv.org/abs/2607.14552)
[![Project Page](https://img.shields.io/badge/Project-Page-152ec7.svg)](https://js-lee-ai.github.io/answer-leakage/)
[![License: MIT](https://img.shields.io/badge/Code-MIT-green.svg)](LICENSE)
[![Paper: CC BY 4.0](https://img.shields.io/badge/Paper-CC%20BY%204.0-blue.svg)](https://arxiv.org/abs/2607.14552)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![Stars](https://img.shields.io/github/stars/js-lee-AI/answer-leakage?style=social)](https://github.com/js-lee-AI/answer-leakage/stargazers)

<img src="assets/framework.png" width="92%" alt="One generator, two prompts, the same correctness filter, the same SFT recipe" />

<em>One generator, the same problems, the same correctness filter, the same SFT recipe. The two arms differ by one bit: whether the gold answer was visible when the chain was written.</em>

<b><a href="https://js-lee-ai.github.io/answer-leakage/">Project Page</a> · <a href="https://arxiv.org/abs/2607.14552">Paper</a> · <a href="#overview">Overview</a> · <a href="#install">Install</a> · <a href="#screen-a-teacher">Screen a teacher</a> · <a href="#score-a-corpus-you-already-have">Score a corpus</a> · <a href="#reproduce-the-one-bit-experiment">Reproduce</a> · <a href="#results">Results</a> · <a href="#citation">Citation</a></b>

</div>

<p align="center">
  <a href="https://js-lee-ai.github.io/answer-leakage/#race"><img src="assets/replay.gif" width="100%" alt="One training problem as the two arms of the one-bit experiment handle it. With the answer hidden the generator reads the problem alone, and its chain opens by recalling the difference of squares formula. With the answer shown the prompt adds a note that gives the gold answer 1505, marked in orange, and the chain names 1505 in its second sentence. The same filter keeps both chains and each arm fine-tunes Qwen3-8B on 935 kept chains. On MATH-500, where the base model scores 95.2, the student of the hidden arm scores 95.1 and the student of the shown arm scores 78.9, 16.2 points lower" /></a>
</p>

<p align="center"><em>Qwen3-8B fine-tuned on its own chains, orange is the gold answer. The <a href="https://js-lee-ai.github.io/answer-leakage/#race">project page</a> replays it live.</em></p>

---

## Overview

A standard recipe for distilling reasoning is to sample chains of thought from a model, keep the ones that reach the correct final answer, and fine-tune on the survivors. When sampling fails, a common fix is to show the generator the gold answer and ask it to write a chain that reaches it. STaR-style rationalization and answer-aware refinement pipelines both do this.

That fix degrades the training data in a way the correctness filter cannot catch, because the chain is correct by construction. The damaged chains pass every check and still teach the wrong behavior.

The one-bit experiment isolates the cost. Fix the generator, the problem set, the correctness filter, the data volume, and the recipe. Vary one bit: whether generation is answer-conditioned.

1. From one generator, produce chains for the same 935 problems twice, once answer-blind and once with the gold answer shown together with a request to reach it.
2. Keep only chains whose final answer is correct, in both arms.
3. Fine-tune two students under one identical recipe.
4. Read the leakage penalty, `acc(blind) - acc(leaked)`.

Three things come out of it:

* **The harm is in the data, not the generator.** It transfers when one model's chains train a different model, and across teacher families.
* **The mechanism is legible.** Answer-conditioned chains rationalize backward from the shown answer instead of deriving it. The measurable symptom is stating the answer early, the answer-first rate (AFR). Within one corpus, the chains that do this carry most of the harm.
* **You can screen a teacher before training it.** `dAFR = AFR_leaked - AFR_blind`, read off unlabeled generations with no fine-tuning, orders the penalty across eight models from four families at `r = 0.960`.

The practical takeaway is to generate answer-blind. It costs nothing extra, and no correctness filter can see this damage in the data.

This repository is that measurement as a library, plus the code for the main experiment.

## Install

```bash
pip install -e .
```

Scoring a corpus needs nothing but the standard library, so the base install is empty on purpose and `import answer_leakage` works anywhere.

Two extras cover the parts that need heavy dependencies:

```bash
pip install -e ".[verify]"     # re-run the correctness filter (math_verify, sympy)
pip install -e ".[generate]"   # sample chains (vLLM, transformers)
pip install -r requirements.txt  # the full pinned environment used for the paper
```

`math_verify` is pinned to an exact version rather than a floor. It decides which chains pass the keep-correct filter and which evaluation answers score as correct, so a different version silently changes which chains enter the training corpora. Do not relax that pin.

Gated checkpoints such as Qwen need `huggingface-cli login`. The paper's runs use 3x A100-80GB for the 8B full-parameter SFT, and vLLM for generation and evaluation.

## Screen a teacher

The penalty costs two fine-tunes to measure. `dAFR` costs one generation pass and predicts it.

```python
from answer_leakage import load_problems, screen_teacher

problems = load_problems("data/problems/math.jsonl")
report = screen_teacher("Qwen/Qwen3-8B", problems)

print(report.delta_afr)   # 20.8
print(report)
```

```
Qwen/Qwen3-8B
  AFR blind  26.6% (n=918/935)
  AFR leaked 47.4% (n=924/935)
  dAFR       +20.8 over 935 matched problems
```

Or from the shell:

```bash
python scripts/screen.py --model Qwen/Qwen3-8B --src data/problems/math.jsonl
```

Read `dAFR` against the fit: about +20 points of signature went with about 16 points of penalty on Qwen3-8B, and a signature near zero (DeepSeek-R1-Distill-Llama-8B, `dAFR = -0.2`) went with no penalty. Higher `dAFR` means the model takes the rationalization shortcut when it can see the answer, so its answer-conditioned chains are worse training data.

A few hundred problems is enough for the number to settle. Some models need a system message before they emit a think block at all; Llama-Nemotron wants `system="detailed thinking on"`.

## Score a corpus you already have

You do not have to adopt the pipeline to use the diagnostic. Any corpus of chains can be scored, whatever produced it.

```python
from answer_leakage import score_corpus, answer_first_rate, delta_afr

score_corpus("my_distillation_set.jsonl")     # 47.4% (n=924/935)
answer_first_rate(chains)                     # same thing, in memory
delta_afr(blind=blind_chains, leaked=leaked_chains)
```

The expected record shape is one JSON object per line:

```json
{"uid": "p001", "domain": "math",
 "messages": [{"role": "user", "content": "<question>"},
              {"role": "assistant", "content": "<think>...</think> ... \\boxed{42}"}]}
```

A chain counts as answer-first when its final answer already appears in the opening fifth of the think block. The denominator is the chains whose answer is locatable in the block at all, not every chain, and `AFRResult` reports that coverage so you can see how much of the corpus the number rests on. A chain whose answer never appears verbatim carries no evidence either way, and folding it in would drag every AFR toward zero by an amount that depends on how often a model paraphrases itself.

The pieces are available individually if you want to build something else on them:

```python
from answer_leakage import (build_prompt, answers_match, extract_boxed_answer,
                    is_answer_first, answer_first_fraction, think_block)

build_prompt(question, gold, "derivefirst")   # any of the five conditions
answers_match(prediction, gold)               # the keep-correct filter
answer_first_fraction(chain)                  # where the answer first lands, in [0, 1]
```

## Reproduce the one-bit experiment

Everything below runs from the repository root. Step 1 regenerates the chains. The chains the paper's two students trained on are also in this repository, so you can start at step 3 after unpacking them:

```bash
mkdir -p data/g1
zcat artifacts/one_bit/qwen3_8b_blind.jsonl.gz  > data/g1/nohint_matched.jsonl
zcat artifacts/one_bit/qwen3_8b_leaked.jsonl.gz > data/g1/hint_matched.jsonl
```

### Problems

`scripts/generate_chains.py` reads a jsonl of problems in the shape shown above, where the gold answer is the last `\boxed{}` of the reference assistant turn. The paper draws its problems from the math split of [Nemotron-Cascade-SFT-Stage-2](https://huggingface.co/datasets/nvidia/Nemotron-Cascade-SFT-Stage-2), disjoint from every evaluation set.

### 1. Generate both arms

```bash
python scripts/generate_chains.py --model Qwen/Qwen3-8B --condition both \
    --src data/problems/math.jsonl --output_dir data/g1 \
    --n_problems 2000 --n_samples 2
```

`--condition nohint` is the answer-blind arm and `--condition hint` is the answer-leaked arm; `both` runs the pair. Add `--dry_run` to print the rendered prompts for two problems without a GPU. The SFT input is the bare question in every arm, so the arms differ only in how the chain was written.

The three answer-visible ablation arms (`derivefirst`, `ignore`, `finalcheck`) hold visibility fixed and vary only the instruction. They are what localizes the harm to the instruction rather than to the answer being visible.

### 2. Match the arms

```bash
python scripts/build_matched.py --dir data/g1
```

Intersects the uids kept by both arms, so both students train on the same problems (935 in the paper), and prints `dAFR` immediately. No training is needed for that number.

### 3. Train the two students

One recipe, both arms. Only `--data_path` changes.

```bash
for arm in nohint hint; do
  deepspeed --num_gpus 3 scripts/train_sft.py \
      --experiment ${arm}_s42 --data_path data/g1/${arm}_matched.jsonl \
      --base_model Qwen/Qwen3-8B --ds_config configs/ds_zero3.json \
      --max_seq_length 10240 --batch_size 1 --gradient_accumulation 16 \
      --epochs 1 --learning_rate 2e-5 --seed 42
done
```

Effective batch size is `batch_size * gradient_accumulation * NUM_GPUS = 48`. On a different GPU count, set `--gradient_accumulation` to `48 // NUM_GPUS` to hold it there. The paper reports seeds 42, 123 and 7777. ZeRO-3 is not optional here: ZeRO-2 diverges on Qwen3 under this configuration.

### 4. Evaluate and read the penalty

```bash
for arm in nohint hint; do
  python scripts/evaluate_math500.py --experiment ${arm}_s42 \
      --merged_model_path outputs/${arm}_s42/checkpoint-20 \
      --base_model Qwen/Qwen3-8B --tensor_parallel 2 --output_dir eval_results
done
```

The checkpoint number is the step count of the single epoch: 935 examples at an effective batch of 48 gives 20 optimizer steps, hence `checkpoint-20`. Check `ls outputs/${arm}_s42/` if your corpus size differs.

The penalty is `accuracy(nohint) - accuracy(hint)`. Evaluation runs in thinking mode at temperature 0.6, top-p 0.95, top-k 20, with a 32,768-token budget. Greedy decoding is not a valid substitute for a thinking model and will not reproduce these numbers.

## Results

Qwen3-8B, three-seed means. The base model scores 95.2 on MATH-500 under this harness.

| Benchmark | Blind | Leaked | Penalty |
|---|---|---|---|
| **MATH-500** | **95.1** | **78.9** | **16.2** |
| GSM8K (grade school) | 95.4 | 90.5 | 4.9 |
| Minerva (graduate STEM) | 48.7 | 38.5 | 10.2 |
| AIME 2024-2025 (olympiad) | 71.7 | 44.4 | 27.2 |
| MBPP+ (code, pass rate) | 68.3 | 58.8 | 9.5 |
| GPQA-Diamond (multiple choice) | 37.6 | 40.2 | none |

The blind student sits at the base model within seed noise (95.1 against 95.2), so answer-blind self-distillation is free and essentially the whole gap is leakage damage. The penalty grows with difficulty, from 0.0 at MATH-500 Level 1 to 21.4 at Level 4 and 27.2 on AIME. It vanishes on multiple-choice benchmarks, which select an option instead of deriving an answer, the boundary the mechanism predicts.

Controls and mechanism:

| | Result |
|---|---|
| Length-matched blind arm | 95.0, so the penalty is content and not length |
| Carrier split, difference-in-differences | +16.9 (three-seed mean) |
| Excising the single answer-stating line | recovers 24.6 of 29.8 points, 83% of the gap |
| Derive-first instruction at fixed visibility | penalty falls from 16.2 to 4.3 |
| Signature against penalty, eight models, four families | r = 0.960, leave-one-family-out MAE 2.9 |

Where a pipeline cannot avoid showing the gold answer, a derive-first instruction recovers about two-thirds of the penalty while keeping every example. Generating answer-blind avoids it outright.

## Released data and records

```
artifacts/one_bit/qwen3_8b_blind.jsonl.gz       the 935 answer-blind chains the blind student trains on
artifacts/one_bit/qwen3_8b_leaked.jsonl.gz      the 935 answer-leaked chains, on the same problems
artifacts/one_bit/generation_metadata.jsonl.gz  per problem: gold answer, both samples of each arm, the kept one
artifacts/wild/arm_uids.json                    OpenR1-Math-220k uuids of the three wild arms
results/manifest.csv                            each accuracy in the paper, mapped to the record behind it
results/records/                                the evaluation records, one per benchmark, arm and seed
results/signatures.csv                          AFR of both arms and dAFR for the eight models of the fit
```

The chains are the training files themselves, byte for byte. Each arm samples two chains per problem and keeps its first correct one, and the 935 problems are those both arms solved; `generation_metadata.jsonl.gz` records the length, boxed answer and verdict of every sample, so both rules can be checked. The problems come from Nemotron-Cascade-SFT-Stage-2 (CC BY 4.0), and the chains are released under CC BY 4.0.

`manifest.csv` has one row per table cell and training seed: where the number appears in the paper, the benchmark, model, condition, seed, the value and the record file (left empty where no record file is included). A table entry is the mean over the seeds listed for its cell, and a penalty is the mean of the seed-level differences. Inside a record, `benchmark` names the harness that produced it, so the AIME and Minerva records read `MATH-500` there; the manifest names the benchmark. Code records follow the evaluation tool's field names and report the plus-suite pass rate as `humaneval_plus_pass1` for MBPP+ as well as for HumanEval+.

## Reproduce the controls and the cross-model fit

**Carrier split and excision.** Split the leaked corpus by where each chain first states its answer, pair each half with the blind chains of the same problems, and cut the answer-stating line from every answer-first chain:

```bash
python scripts/carrier_split.py --out data/carrier
```

It writes `leaked_early`, `leaked_late`, `blind_PE`, `blind_PL` and `leaked_early_excised` and reproduces the training files exactly: 438 Leaked-Early and 497 Leaked-Late chains, and a median cut of 302 characters, about 1.4% of a chain. Train each arm with the recipe of step 3. The cut is a library call too, and needs no label saying how a chain was produced:

```python
from answer_leakage import excise_answer_line

new_chain, n_cut = excise_answer_line(chain)   # n_cut == 0 when nothing was cut
```

**Wild control.** Answer-first chains that were generated without the answer, from OpenR1-Math-220k (Apache 2.0):

```bash
pip install -e ".[wild]"
python scripts/wild_control.py all --out data/wild
```

`index` keeps 64,960 problems whose first verified chain boxes an answer, 27.6% of them answer-first; `arms` rebuilds the three arms listed in `artifacts/wild/arm_uids.json`; `excise` builds the excised answer-first arm.

**Cross-model fit.** Recompute the relation between dAFR and the penalty from the stored records:

```bash
python scripts/fit_signature.py
```

It prints the correlation with its exact permutation p-value, leave-one-out range and Fisher-z interval, the partial correlations controlling base and blind-arm accuracy, the leave-one-family-out error, and the recorded held-out predictions next to the penalties observed. Standard library only.

## Repository layout

```
answer_leakage/prompts.py       the five conditions; nohint against hint is the one bit
answer_leakage/matching.py      keep-correct filter: boxed extraction and answer equivalence
answer_leakage/signature.py     AFR and dAFR
answer_leakage/corpus.py        corpus IO, arm pairing, scoring a file
answer_leakage/generation.py    vLLM sampling and screen_teacher
answer_leakage/excision.py      line excision of the first answer statement
scripts/generate_chains.py  sample one or both arms
scripts/build_matched.py    pair the arms, print dAFR
scripts/screen.py           screen a candidate teacher end to end
scripts/train_sft.py        full-parameter SFT, the one recipe every arm uses
scripts/evaluate_math500.py MATH-500 evaluation harness
scripts/carrier_split.py    Leaked-Early, Leaked-Late, their blind twins and the excised arm
scripts/wild_control.py     the OpenR1 answer-first control and its excised arm
scripts/fit_signature.py    the cross-model fit of dAFR against the penalty
configs/ds_zero3.json       DeepSpeed ZeRO-3 config
artifacts/                  the matched Qwen3-8B chains and the wild arm identifiers
results/                    evaluation records, their manifest and the eight signatures
```

## Notes

**Two answer matchers, on purpose.** `answer_leakage.answers_match` is the generation-side keep-correct filter. `scripts/evaluate_math500.py` carries a slightly stricter variant that scores benchmark answers, and that one produced every accuracy in the paper. They agree on about 99.6% of MATH-500 answers: the evaluator asks `math_verify` first and returns its verdict, while the filter falls through to a numeric fallback that strips non-digit characters and so accepts a few pairs the evaluator rejects. Do not unify them without re-running every evaluation.

## Citation

```bibtex
@article{lee2026answerleakage,
  title   = {Answer-Conditioned Chains of Thought Degrade Verifiable-Reasoning
             Distillation in Large Language Models},
  author  = {Lee, Jungseob and Lee, Seungyoon and Lee, Dongyub Jude and
             Son, Suhyune and Han, Sungbin and Eo, Sugyeong and Lim, Heuiseok},
  journal = {arXiv preprint arXiv:2607.14552},
  eprint  = {2607.14552},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  year    = {2026}
}
```

## License

Code is released under the [MIT License](LICENSE). The paper is distributed under CC BY 4.0.
