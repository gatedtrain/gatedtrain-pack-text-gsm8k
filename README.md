# gatedtrain-pack-text-gsm8k

A scenario pack for [gatedtrain](https://github.com/gatedtrain/gatedtrain) (`gatedtrain>=0.8,<0.9`): it teaches a small
language model grade-school math and lets gatedtrain decide, by a rule fixed before training, whether the trained
model really is better.

It trains Qwen3-0.6B with TRL GRPO on GSM8K questions on your GPU. Before training, gatedtrain's keeper seals part of
your questions away; after training, the keeper answers those sealed questions with the base and the trained model and
scores each response by the number it gives as its answer. The gate passes only when the trained model beats the base by the
registered rule.

It is a prototype: the models it trains are not promotable.

## How it works

The owner (you) prepares data and trains; the keeper, a service of gatedtrain, holds the sealed questions and runs the
evaluation. Whether the keeper's own OS user keeps the sealed questions from your account depends on the keeper mode
(see "Keeper modes"). The boxes below name the stages of the pack's pipeline.

```mermaid
flowchart LR
    subgraph owner["Owner's account"]
        data["GSM8K rows"] --> intake["intake_seal"]
        intake --> train_part["Training part"]
        train_part --> prep["profile_data, choose_task_and_base,<br/>build_train_set, write_recipe"]
        prep --> smoke["smoke: 10 GRPO steps (GPU)"]
        smoke --> train["train: 100 GRPO steps (GPU)"]
    end
    subgraph keeper["Keeper's account"]
        sealed["Sealed questions and labels"]
        reg["preregister: criterion fixed before training"]
        eval["evaluate_sealed: base and trained model<br/>answer in a container (GPU, no network)"]
        gate{"gate"}
        report["report (signed)"]
    end
    intake --> sealed
    intake --> reg
    train --> eval
    sealed --> eval
    reg --> gate
    eval --> gate
    gate --> report
```

The container gets the sealed questions, never their labels; the keeper scores the answers itself.

## Changes in 0.4.0

This release adds the stages of gatedtrain's self-rewriting campaigns. It needs gatedtrain 0.8
(`gatedtrain>=0.8,<0.9`: campaigns and the keeper's chain head). The project pipeline (`pipeline.yaml`) and its stages
work as in 0.3.1 and 0.3.2, apart from the generator hash below.

- **Includes 0.3.2** ([Changes in 0.3.2](#changes-in-032)): a same-user keeper's eval tree is built without sudo by the
  script `gatedtrain setup eval-tree` prints, which gatedtrain 0.8 contains (0.8 includes 0.7.2).
- **Campaign rounds.** The round pipeline `campaign-round.yaml` (see [Campaign rounds](#campaign-rounds)) and six new
  stages: `gsm8k_split_dev` (a dev set for error analysis, never trained on), `gsm8k_find_weaknesses` (the dev-set
  failure report, one GPU job), `gsm8k_build_targeted_train_set` (a training mix weighted towards the weakest
  groups), `gsm8k_update_lora` (a LoRA update merged into full weights), `gsm8k_use_chain_head` (the round's base: the
  keeper's chain head) and `gsm8k_empty_replay`. `gsm8k_smoke` takes the profile `lora_smoke`.
- **Sampled round decoding** for campaign rounds: see [Sampled campaign decoding](#sampled-campaign-decoding).
- **Regression sets.** Pointers only (`scenario.REGRESSION_SETS`, default `mmlu-test-mc4`), the converter
  `gatedtrain-pack-text-gsm8k-regression` and the scorer `mc_letter` (see [Regression sets](#regression-sets)). A
  converted multiple-choice item starts with the line `[gatedtrain-mc4]`, which makes the batch generator use its
  letter prompt: a pack-level workaround until the keeper has a per-set prompt. `gatedtrain-pack-text-gsm8k-data`
  refuses a question that starts with that line.
- **The generator hash differs from the 0.1.0 and the 0.2.0 generators** (0.3.0 and 0.3.1 ship the 0.2.0 file
  unchanged). `generate_vllm.py` gained the sentinel
  branch and a letter prompt measured for answer-tag compliance (see [Regression sets](#regression-sets)). A
  registration names the generator by pack and name only (`base_model` holds `model_ref_sha256`, `scenario_pack` and
  `generator`); the file's content enters through the keeper's signed environment record, whose per-distribution
  `files_sha256` covers the installed pack's files and so changes with this file. This release's file:
  `sha256:9f1dcba99e8505ec2418f2ee909b4caba544cfab5002afd3ab8e8180af6d1d32` (as gatedtrain's `file_sha256` reports it;
  a test checks that this note names the shipped file's hash). The math prompts are byte for byte those of 0.1.0 to
  0.3.1 (a test records their hash).
- **The campaign stages follow 0.3.1's owner settings.** `gsm8k_find_weaknesses`, `gsm8k_smoke` and `gsm8k_update_lora`
  take the optional `cuda_arch` (it becomes the job's `TORCH_CUDA_ARCH_LIST`, as for `train`); `memory_limit_gb` stays
  a `smoke` param; `gsm8k_update_lora`, like `train`, refuses a smoke record whose memory bound the host file's
  `gpu_mem_limit_gb` no longer allows. The runtime directory of the dev generation job is the host file's
  `[packs.text-gsm8k] runtime_dir`, and its time limit is gatedtrain's batch generator limit (imported, not copied).
- **The runtime lock now contains `peft` 0.21.2** (for `gsm8k_update_lora`; no other pin changed). `smoke` and
  `train` refuse a runtime directory whose `uv.lock` is not the pack's, so rebuild every existing training runtime
  venv from the new lock, for full-parameter projects too: copy `runtime/pyproject.toml` and `runtime/uv.lock` again
  and run `uv sync --frozen` as in [Preparing the host](#preparing-the-host-the-owner-no-sudo). The keeper's eval
  lock and the CUDA image are unchanged.
- **`campaign create --start-model DIR`** must name a directory holding exactly the six deployable files, not a
  Hugging Face download directory (see [Campaign rounds](#campaign-rounds)).
- CI tests against gatedtrain v0.8.0 (its tag for the source checkout of the end to end's harness, and
  `gatedtrain==0.8.0` from PyPI).

Changes for existing users:

- **`GATEDTRAIN_PACK_TEXT_GSM8K_EVAL_PYTHON` was removed in pack 0.4.0**, as 0.3.1 announced; use the keeper's
  `--eval-python PATH`. In a gatedtrain process whose environment still sets the variable (even to an empty value) the
  pack's scenario module fails to import, so every scorer lookup in that process is refused, not only this pack's. The
  pack prints its reason, naming `--eval-python`, on that process's stderr: for a keeper it is in the keeper's log or
  journal, while a client sees only "AN-8 ... the scenario pack failed to load (ValueError)".

Known limits of this release:

- Decoding, evaluation time and GPU hours of campaign rounds: see
  [Sampled campaign decoding](#sampled-campaign-decoding).
- A round trains without replay: replay from the regression sets is not wired (the round gets the empty replay
  record).
- No sampled campaign round has run on a GPU. The campaign path ran once on a GPU in a dry-run campaign on one 24 GB
  GPU (greedy decoding, a same-user keeper, 277 items per set, one accepted round: the LoRA smoke and update, the
  merge, the keeper's inference on the merged model, the close). The sampled generator itself ran on that GPU in
  generator-level probes, not through the keeper: a throughput probe (the base model, four seeds over 200 items),
  validation runs of 1,595 items under four seeds (the base model twice, in two containers, and the dry run's trained
  round-1 candidate once: 156.6 s in all, 0.0217 s per generation with start-up excluded, 1.44 times the base model's
  generation pace, with 147 answers stopped at the 1,024-token cap) and the letter-prompt compliance probes, where the letter prompt was measured under the
  campaign sampler (see [Regression sets](#regression-sets)). The stage `gsm8k_find_weaknesses` ran with the sampled
  sampler on 500 dev rows through the owner's backend: 53 s, 0.01 GPU hours (measured), dev accuracy 0.63. A whole
  sampled campaign is tested on the CPU, with fake containers and a fake vLLM.
- The dev generation job (`gsm8k_find_weaknesses`) runs the same generator file and sampler as the keeper's sealed
  inference, but in the owner's training runtime venv (the same vLLM, transformers and torch pins) and image, and
  with `cuda_arch` set it exports `TORCH_CUDA_ARCH_LIST` (new in this release; the stage's GPU run had no `cuda_arch`), while
  the keeper's sealed inference does not set it: the same decoder code, not the same build environment, so dev answers
  can differ from sealed answers by more than the sampling.
- The LoRA settings (rank 16, alpha 32, all seven projections, learning rate 5e-5) are untuned: common practice as
  the author recalls it. The dry-run campaign ran them once (the LoRA smoke passed and the LoRA update trained an
  accepted candidate); one run is no tuning.
- A merged candidate is written in float32, like the full-parameter cut: about 2.4 GB per round for Qwen3-0.6B
  (inferred from the dtype, not measured), and every round's job output must stay on disk while the campaign runs.
- This release's greedy determinism is not probed: the probe in [Decoding](#decoding) ran the 0.2.0 generator on the
  base and a full-parameter trained model; the letter prompt, LoRA-merged models and the dev generation job's runtime
  venv were not probed.
- The default regression set is not verified: its licence, row count and source hash (`archive_sha256`, for the
  owner to record) are the author's recollection.

### Sampled campaign decoding

The sampled round decoding of campaign rounds, part of 0.4.0.

- **What is new.** Every campaign round deploys sampled decoding, a pack constant (`stages.ROUND_DECODING`,
  owner decision): the 0.1.0 sampler (temperature 0.7, top_p 1.0, at most 1,024 new tokens) with four seeds (11, 12,
  13, 14), four samples per item, vLLM's default batching. The project pipeline keeps 0.2.0's greedy default. Create
  a campaign with `gatedtrain campaign create --deployment FILE`, FILE holding what the new console script
  `gatedtrain-pack-text-gsm8k-deployment` prints, so that the person confirms the mode and the keeper pins it from
  round 1 on (see [Campaign rounds](#campaign-rounds)). `gsm8k_find_weaknesses` draws its dev answers with the same
  sampler and the first seed.

Known limits:

- **What a sampled score is.** Each arm's score is the mean over four samples per item at temperature 0.7, an
  estimate of the expected score under this sampler as the keeper's vLLM runs it. It is not a greedy score and must
  not be compared with one (the greedy default of `pipeline.yaml`, the greedy numbers below). It is not bitwise
  reproducible: vLLM batches the requests, so a rerun with the same seeds draws another sample of the same quantity,
  and no determinism check applies (gatedtrain's AN-26 control seed is for greedy decoding only). The interval includes
  this sampling noise, because each item's score already contains it. A baseline arm is scored once and reused by
  every round on the same head, so it is one frozen draw.
- **Evaluation time.** The keeper runs one inference container per arm over the whole set and stops it at the batch
  generator's limit of 1,200 s (gatedtrain AN-25; the driver's wait caps the limit, so the pack cannot raise it).
  Measured (a throughput probe of the generator: base Qwen3-0.6B, one 24 GB GPU, the keeper's container flags): 0.0274 s per sampled generation
  (four seeds over 200 items, 0.021-0.034 s per pass) and 17-19 s of container start-up. Derived, extrapolated from
  200 items: an arm of 1,595 items (the default round MDE 0.05) runs 1,595 x 4 x 0.0274 s, about 175 s, plus about
  19 s start-up: about 194 s, a sixth of the limit. Measured since, at 1,595 items under four seeds (6,380
  generations, one container per run): the base model 123.5 s and 113.1 s per run (the first: 27.4 s start-up and 96.1 s
  generating, 0.0151 s per generation, start-up excluded, or 0.0194 s per generation with start-up); the dry run's
  trained round-1 candidate 156.6 s (17.9 s start-up and 138.7 s generating, 0.0217 s per generation, start-up
  excluded, 1.44 times the base model's generation pace, or 0.0245 s per generation with start-up; 147 answers
  stopped at the 1,024-token cap), well inside the limit. The letter prompt was measured under the campaign sampler too (see [Regression sets](#regression-sets)).
- **Greedy campaigns are limited to small sets.** Earlier, unreleased notes advised greedy campaigns
  with `--round-mde 0.10 --regression-margin 0.10` (399 items per set, derived to fit with a 13 % margin); that
  advice was wrong. Greedy decoding runs one request at a time and every item twice (the registered seed and AN-26's
  control pass): at the throughput probe's measured pace in the keeper's container (about 1.50 s per generation, base model) 399 items
  need about 1,217 s, over the limit. In the dry-run campaign (greedy, a same-user keeper, 277 items per set) a
  trained, merged float32 candidate ran about 1.8 s per generation (measured, start-up included): its arms took
  972-1,058 s, and the closing regression arm was stopped at 1,211 s while another process used the GPU. A campaign
  with a greedy deployment (this pack's rounds never register one) should keep to about 200 items per set.
- **GPU hours per round** (no sampled campaign round measured). The throughput probe's estimate of 0.73 GPU hours a round is derived
  from two candidate arms, a dev job of 500 generations, the first LoRA smoke run on a GPU (0.075, measured) and a
  LoRA update (0.54, estimated); recomputed from those parts it is 0.72 without the containers' start-up and 0.74 with it.
  Budgeted with the start-up, the stage's own dev budget and the dry-run campaign's measured training: the S and R candidate arms 0.11
  (derived: 2 x (1,595 x 4 x 0.0274 s + 19 s)), the dev job's stage budget `DEV_GPU_HOURS` 0.06 (the job itself is
  about 63 s, derived), the LoRA smoke 0.07 and the LoRA update 0.56 (both measured in the dry-run campaign, under greedy evaluation,
  which does not change training): 0.11 + 0.06 + 0.07 + 0.56 = about 0.80 GPU hours a round. Round 1 adds the S and R
  baseline arms (about 0.11, derived), the closing test the C arms and the final R arm (about 0.16, derived). Pass
  your estimates with `campaign create --round-gpu-hours` and `--closing-gpu-hours`. For comparison, measured in the dry-run campaign
  under greedy decoding at 277 items per set: round 1 used 1.77 GPU hours (driver 0.81, keeper 0.96), the close 0.82.
- **Dev-set target selection** (found in a dev-set run of the base model on a GPU, not changed): a group's deficit is the dev accuracy minus the Wilson
  lower bound of the group's accuracy, so smaller groups (wider intervals) can rank above weaker large ones (in that run:
  `answer_magnitude=ge1000`, 53 rows at 0.585, above `question_len_bucket=long`, 93 rows at 0.559), and ties go by key
  order (`n_numbers=ge5` over `question_len_bucket=long`, same counts). The targets are still among the weaker groups.

## Changes in 0.3.2

Needs gatedtrain 0.7.2 (`gatedtrain>=0.7.2,<0.8`), which adds `gatedtrain setup eval-tree`. No code of the pack
changed.

- **No sudo for the pack in a same-user keeper.** The keeper's eval tree is built by the user-level script
  `gatedtrain setup eval-tree` prints, from this pack's `eval-requirements.txt` (see "The keeper's eval tree"); before,
  only the root script of `gatedtrain setup host` built it. A separate-user keeper still needs that root script.
- Not changed: the trainer image, the pack's decoding and its other params.
- Checked on a GPU (one RTX 4090, gatedtrain 0.7.2 from source, same-user keeper, eval tree built by `gatedtrain setup
  eval-tree`): smoke, train (100 steps), sealed evaluation and gate ran end to end, gate PASS, base 0.6642 to trained
  0.7794 on 399 sealed items (a single run; the report states "same-user keeper: procedure followed; sealed data not
  protected from the user's account"). The tree was built by the version of the script before its last review fixes.

## Changes in 0.3.1

Needs gatedtrain 0.7.1 (`gatedtrain>=0.7.1,<0.8`): it uses the host file's `[packs]` tables, the function `launch.owner_gpu_mem_limit_gb` (it reads the host file's key `gpu_mem_limit_gb`) and the
keeper's `--eval-python`.

- **GPU facts are the owner's params.** `TORCH_CUDA_ARCH_LIST` is no longer fixed at `8.9` in the job: set `cuda_arch` on
  `smoke` and `train` (without it the job exports none and the toolchain reads the GPU). A pipeline copy that relied on
  the old behaviour on an 8.9 GPU adds `cuda_arch: "8.9"`. The smoke memory bound is the owner's (the host file's
  `gpu_mem_limit_gb`, default 22.5 GB, unchanged); the `memory_limit_gb` param of `smoke` can only lower it, a higher value is
  refused; the smoke record keeps both bounds. The runtime directory is the host file's `[packs.text-gsm8k] runtime_dir`
  and the eval interpreter the keeper's `--eval-python`; the two variables are deprecated workarounds (the runtime
  variable is removed with gatedtrain 0.9.0; `GATEDTRAIN_PACK_TEXT_GSM8K_EVAL_PYTHON` was removed in pack 0.4.0, use the
  keeper's `--eval-python`). These need gatedtrain 0.7.1, which adds them.
- Values the pack shared with gatedtrain are imported from it (the generator's time limit, the eval venv's location, the
  memory bound); the GPU-hour estimates, the trl version (read from `runtime/uv.lock`) and the interpreter version in the
  build advice are each written once, and `tests/test_single_source.py` checks the copies that must stay in
  `train_grpo.py`.

## Changes in 0.3.0

- Needs gatedtrain 0.7 (`gatedtrain>=0.7,<0.8`). The pack's code needed no change for it: its CPU tests (123) pass
  unchanged against 0.6.0 and against the 0.7.0 candidate; only the dependency range, the version and the documentation
  moved.
- **Keeper modes.** gatedtrain 0.7 sets up a same-user keeper by default (no sudo) and states the mode in every result.
  See "Keeper modes" below; a result of this pack is quoted with the mode line of its report.
- The pack uses no gatedtrain image: its trainer image is the recipe's CUDA devel image pinned by digest in the
  pipeline params, so the image lock of gatedtrain 0.7 (`gatedtrain image list`) does not concern it.
- Known limits of this release: no GPU end to end run was made with gatedtrain 0.7 (the CPU tests use fake containers);
  the keeper's eval tree still comes from `gatedtrain setup host`, a script for root, in both keeper modes (a user-owned
  eval tree for a same-user keeper has not been tried); the pack's own paths (`/opt/gatedtrain-keeper/...` for the eval
  interpreter, `GATEDTRAIN_PACK_TEXT_GSM8K_EVAL_PYTHON`) are unchanged. (The variable was removed in pack 0.4.0; use the
  keeper's `--eval-python`.)

## Changes in 0.2.0

- Needs gatedtrain 0.6 (the pack and the VLM pack can now share one keeper environment).
- **Greedy decoding is the default** (`decoding: greedy`, temperature 0, top_p 1.0, one evaluation seed, one sample per
  item); `decoding: sampled` in the `choose_task_and_base` params keeps the 0.1.0 mode (temperature 0.7, four seeds).
  See "Decoding". No GPU end to end run of this release was made: the run below is the 0.1.0 run (sampled decoding),
  and the greedy path is covered by the CPU tests (fake containers) and the determinism probe described below.

## Decoding

gatedtrain 0.6 registers greedy decoding as an explicit mode and its keeper checks it: every sealed item is generated
once more under a seed the registration does not name, and an attempt whose predictions differ is refused after it
spent its alpha (AN-26). vLLM's default batching is not deterministic, so the batch generator runs greedy decoding one
request at a time (`max_num_seqs=1`, prefix caching off). Probe of this pack (the keeper's container flags and eval
environment, vLLM 0.31.0, 399 GSM8K rows from the training part of an earlier project, never sealed items, two seeds in one
call, 1,024 new tokens):

| Model | Default batching: items that differ | `max_num_seqs=1`: items that differ | Time for both passes |
|---|---|---|---|
| Base (Qwen3-0.6B) | 239/399 (59.9 %) | **0/399** | 17 min 42 s |
| Trained (100 GRPO steps) | 205/399 (51.4 %) | **0/399** | 17 min 33 s |

**Time limit.** One request at a time is slow: about 17.5 minutes per arm against the generator's limit of 20 minutes
(the keeper allows at most 1,200 s), a margin of about 10 %. A slower GPU or a busier host can exceed it; the attempt is
then a crash that costs its alpha. Use `decoding: sampled` (under two minutes per arm in the default-batching probe) when the margin is too small for
your host. A change of the generator, the vLLM version or the GPU needs the probe again.

## A tested run (0.1.0, sampled decoding)

One run on one 24 GB GPU, with 7,074 GSM8K training-split rows for training and 399 rows sealed for the test. Scores are
at temperature 0.7 over four seeds, so they are not the scores of the greedy mode:

| | Score on the sealed questions |
|---|---|
| Base (Qwen3-0.6B) | 0.659 |
| Trained (100 GRPO steps) | 0.762 |
| Gate | **PASS**: +0.103, 95.25 % interval [0.0739, 0.1335] |

About 0.64 GPU hours in all (training 0.51 h). Your numbers will differ with other data, seeds and hardware.

## What you need

- Linux x86_64, one NVIDIA GPU, a CUDA 13.0 driver; CPython 3.12 for both venvs.
- gatedtrain 0.8 with a keeper and rootless Docker for the owner and the keeper (see gatedtrain's
  [Quickstart without sudo](https://github.com/gatedtrain/gatedtrain/blob/main/docs/sudo-free-quickstart.md) and
  [AI-native projects](https://github.com/gatedtrain/gatedtrain/blob/main/docs/ai-native.md) guides; `gatedtrain setup
  check` lists what the host must provide).
- A same-user keeper (the default) needs no sudo for the pack: you build the keeper's eval tree yourself with
  `gatedtrain setup eval-tree` ([the keeper's eval tree](#the-keepers-eval-tree)), and the pack is installed in the
  environment the keeper runs from. A separate-user keeper needs root, once, for the root-owned eval tree
  (`gatedtrain setup host`) and to install the pack in the keeper's environment. The host's own prerequisites (rootless
  Docker, `uidmap`, the NVIDIA driver and CDI specification; `gatedtrain setup check` lists them) need an administrator
  on a machine that lacks them.

## Keeper modes

gatedtrain has two keeper modes (since 0.7) and every result states the one that produced it. **Same-user** (the default of
`gatedtrain setup keeper`): the keeper runs under your own OS user and follows the procedure, but anything running as
you, such as an agent with a shell, can read the sealed questions, the labels and the keeper's key; the report says the
data was not protected from your account. **Separate-user** (`gatedtrain setup keeper --mode separate-user`, one sudo):
the keeper runs under its own OS user and the sealed questions are out of your account's reach. This pack works in both.
Quote the mode line of the report when you quote a result, and use `--require-keeper-mode separate-user` at `project
create` when a weaker keeper must be refused. The run in [A tested run](#a-tested-run-010-sampled-decoding) above was
made before gatedtrain 0.7 existed and does not state a keeper mode.

## Install

The pack is not on PyPI. Install it from this repository at a release tag, into the environment of the `gatedtrain` you
run, as the owner:

```sh
pip install "gatedtrain-pack-text-gsm8k @ git+https://github.com/gatedtrain/gatedtrain-pack-text-gsm8k@v0.4.0"
```

The keeper's own environment needs the same pack at the same version (see "The keeper's environment" below).

What the pack registers with gatedtrain:

| Entry point group | Name | Object |
|---|---|---|
| `gatedtrain.scenarios` | `text-gsm8k` | `scenario.py` `SCENARIO`: the batch generator `text_gsm8k_vllm`, the scorer `gsm8k_answer`, `pipeline.yaml`; `ROUND_PIPELINE` names `campaign-round.yaml` |
| `gatedtrain.stages` | `gsm8k_profile_data`, `gsm8k_choose_task_and_base`, `gsm8k_build_train_set`, `gsm8k_write_recipe`, `gsm8k_smoke`, `gsm8k_train`; for self-rewriting campaigns `gsm8k_split_dev` (a dev set for error analysis, kept out of training) and `gsm8k_find_weaknesses` (the dev-set failure report, one GPU job) and `gsm8k_build_targeted_train_set` (the round's training mix: target-group rows up to a capped share (default 40 %, at most 50 %, replay rows in a target group included), the rest, replay rows up to 10 %, no repeated row) and `gsm8k_update_lora` (the LoRA update: the recipe's GRPO run with a LoRA adapter, profile `lora_full` or `lora_smoke`; the job merges the adapter into the base weights and the candidate is the merged full-weights directory, the adapter stays in the job output; run once on a GPU, in a dry-run campaign) and `gsm8k_use_chain_head` (a campaign round's base: the keeper's chain head, see [Campaign rounds](#campaign-rounds)) and `gsm8k_empty_replay` (the round's empty replay record); `gsm8k_smoke` takes `profile` `smoke` (default) or `lora_smoke` | `stages.py` |
| `gatedtrain.adapters` | `text-gsm8k-grpo` | `adapter.py` `PLUGIN`: the training job's trainer row and the evaluator row |
| console script | `gatedtrain-pack-text-gsm8k-data` | `data.py`: GSM8K rows to the intake format |
| console script | `gatedtrain-pack-text-gsm8k-regression` | `regression.py`: a multiple-choice source to a regression set's intake format, see [Regression sets](#regression-sets) |
| console script | `gatedtrain-pack-text-gsm8k-deployment` | `deployment.py`: prints the campaign rounds' deployment (sampled decoding) as the JSON file for `gatedtrain campaign create --deployment`, see [Campaign rounds](#campaign-rounds) |

The pack derives from the recipe
[`gatedtrain-recipe-trl-grpo-gsm8k`](https://github.com/gatedtrain/gatedtrain-recipe-trl-grpo-gsm8k) (its training
script and its runtime lock). It has no per-item generator: a project needs a keeper, which runs the batch generator
`text_gsm8k_vllm` (`generate_vllm.py`, vLLM) in its inference container on the GPU. The scorer `gsm8k_answer`
(`answer.py`, standard library only) takes the number of the first `\boxed{}`, else the first number after the last
"The answer is", else the last number in the response, and compares it with the label as a decimal.

## Setting up, in order

1. [Prepare the host](#preparing-the-host-the-owner-no-sudo) as the owner: the base model, the training runtime, the
   data and the image.
2. Install the pack in [the keeper's environment](#the-keepers-environment) (root in a separate-user keeper).
3. Build [the keeper's eval tree](#the-keepers-eval-tree) (root).
4. Fill in [the pipeline params](#the-pipeline-params) and [run the project](#running-a-project).

## Preparing the host (the owner, no sudo)

Everything in this section runs as the owner. The paths are examples; `/srv/gatedtrain` is the owner's tree.

1. Fetch the base model at the pinned commit. The directory is a pipeline param (`choose_task_and_base.base_model_dir`):

   ```sh
   uvx --from huggingface_hub hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca \
       --local-dir /srv/gatedtrain/models/Qwen3-0.6B
   ```

   The stage checks that the directory holds a Qwen3 `config.json`, the weights and the tokenizer files, and copies
   the six deployable files (`config.json`, `generation_config.json`, `model.safetensors`, `tokenizer.json`,
   `tokenizer_config.json`, `chat_template.jinja`) for the keeper. The download at this commit has no
   `chat_template.jinja`: its chat template is the string field `chat_template` of `tokenizer_config.json`. The stage
   then writes that string, byte for byte as UTF-8, to the copy's `chat_template.jinja` (the download is left as it
   is); a directory with neither a `chat_template.jinja` nor a non-empty string `chat_template` is refused.

2. Build the training runtime venv with a uv-managed CPython 3.12. The runtime directory holds the pack's copies of
   `runtime/pyproject.toml` and `runtime/uv.lock` (the recipe's lock plus `peft` 0.21.2 for `gsm8k_update_lora`;
   a venv built from the recipe's lock alone is refused). Copy them out of the installed package into a
   directory of yours, **and** set `runtime_dir` in the `[packs.text-gsm8k]` table of your host file
   (`~/.config/gatedtrain/host.toml`) to that directory (the default is the package's own `runtime/`). The adapter reads
   the host file and `<runtime>/.venv/pyvenv.cfg` when it is imported, so the venv must exist before that process
   starts, and the directory must equal the pipeline params `smoke.runtime_dir` and `train.runtime_dir`. `smoke` and
   `train` refuse in their plan, before any GPU job, when the directory differs, when `<runtime>/.venv/bin/python` is
   missing, or when `<runtime>/uv.lock` is not the pack's `runtime/uv.lock`. Build **without bytecode**:

   ```sh
   uv python install 3.12.16 --install-dir /srv/gatedtrain/python
   mkdir -p /srv/gatedtrain/runtime-gsm8k
   cp <site-packages>/gatedtrain_pack_text_gsm8k/runtime/pyproject.toml \
      <site-packages>/gatedtrain_pack_text_gsm8k/runtime/uv.lock /srv/gatedtrain/runtime-gsm8k/
   cd /srv/gatedtrain/runtime-gsm8k
   env -u UV_COMPILE_BYTECODE UV_PROJECT_ENVIRONMENT=$PWD/.venv UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never \
       uv sync --frozen --python /srv/gatedtrain/python/cpython-3.12.16-linux-x86_64-gnu/bin/python3.12
   ```
   and in `~/.config/gatedtrain/host.toml`:
   ```toml
   [packs.text-gsm8k]
   runtime_dir = "/srv/gatedtrain/runtime-gsm8k"
   ```
   (The variable `GATEDTRAIN_PACK_TEXT_GSM8K_RUNTIME` still works as a deprecated workaround and prints a notice; it
   is removed with gatedtrain 0.9.0.)

   Do not add `--compile-bytecode`: the job's key fingerprints every entry of the read-only runtime mount and refuses
   more than 100,000 entries (`gatedtrain.ainative.backend.MAX_INPUT_ENTRIES`), and a venv with compiled bytecode
   exceeds that. The runs write no bytecode either (`PYTHONDONTWRITEBYTECODE=1`). The job mounts the whole runtime
   directory read-only (not just `.venv`), so the adapter row's credential-scan skip for the venv applies.

3. Convert the GSM8K rows (JSONL with `question` and `answer`, the answer ending with a `#### <number>` line) to the
   intake format. Hugging Face ships GSM8K (`openai/gsm8k`, config `main`) as parquet; export the rows you want as
   JSONL first, for example the train split at the recipe's dataset commit:

   ```sh
   uv run --no-project --with datasets python -c "from datasets import load_dataset; load_dataset('openai/gsm8k', \
       'main', split='train', revision='740312add88f781978c0658806c59bc2815b9866').to_json('gsm8k-main.jsonl')"
   ```

   The command refuses with line numbers only, never row content, and writes nothing when any row is refused or the
   source holds no row:

   ```sh
   gatedtrain-pack-text-gsm8k-data --src gsm8k-main.jsonl --dst intake.jsonl
   ```

4. Pull the recipe's CUDA devel image into the owner's rootless daemon (no job pulls an image):
   `docker.io/nvidia/cuda:13.0.3-devel-ubuntu24.04@sha256:b7ae301dea2c162444795462ce17a05f6a516e5a75944b57af5b88540a1a2266`.

Rules: TXT-2 (the base model files), TXT-4 (the runtime directory and the 100,000-entry limit).

## The keeper's environment

The keeper checks, before it starts a generator, that the generator's script is a file of a distribution in the
keeper's own environment record (gatedtrain, the scenario packs and their dependencies), so the pack must be installed
in the keeper's own environment at the same version as the owner's. In the default same-user mode the keeper runs from
the environment you run `gatedtrain` from, so the install above is enough (restart the keeper afterwards). In
separate-user mode it is the root-owned venv `gatedtrain setup keeper --mode separate-user` installs
(`/opt/gatedtrain-keeper/venv` by default). `gatedtrain setup keeper` prints that install line with the packs
installed for the owner at their versions (`--packages gatedtrain-pack-text-gsm8k==<version>` names it); the printed
`pip install ... gatedtrain-pack-text-gsm8k==<version>` resolves only from PyPI, where the pack is not published. In
separate-user mode root installs it from this repository at the same tag as the owner's instead:

```sh
sudo /opt/gatedtrain-keeper/venv/bin/pip install --no-cache-dir \
    "gatedtrain-pack-text-gsm8k @ git+https://github.com/gatedtrain/gatedtrain-pack-text-gsm8k@v0.4.0"
```

Restart the keeper after installing or upgrading the pack.

## The keeper's eval tree

The keeper's inference container runs `generate_vllm.py` with the python of an eval venv that the keeper mounts
read-only. The keeper accepts a tree only when every node and every directory above it is owned by the keeper's own uid
or by root and writable by no one else. The pack ships the inputs for it: `eval-requirements.txt` (hash-pinned, binary wheels only: vllm 0.31.0, transformers 5.17.0,
torch 2.13.0 and their locked dependencies, the versions of the runtime lock) and the lock it was exported from
(`eval/pyproject.toml`, `eval/uv.lock`; the comment in the pyproject says how to regenerate it). Find them in the
installed package.

**Same-user keeper (the default, no sudo).** Print the build script, read it, run it as yourself (it needs `uv`), then
give the keeper the options it prints; the script changes only files under its root, `gatedtrain-keeper-eval` beside
the keeper's state directory (`--root DIR` changes it):

```sh
gatedtrain setup eval-tree \
    --requirements <site-packages>/gatedtrain_pack_text_gsm8k/eval-requirements.txt \
    --python-version 3.12 > gatedtrain-eval-tree.sh
sh gatedtrain-eval-tree.sh
gatedtrain setup keeper --mode same-user --inference-image <image ID> \
    --eval-tree <root>/python --eval-tree <root>/eval-venv --eval-python <root>/eval-venv/bin/python
```

The tree is yours, so like the rest of a same-user keeper it is not sealed from your account, and the keeper checks it at
start only (restart the keeper after any change). A separate-user keeper refuses a tree you own.

**Separate-user keeper (one sudo).** Print the host setup script and read it before running it as root (`gatedtrain setup
host --help` lists the other flags):

```sh
gatedtrain setup host \
    --inference-image docker.io/nvidia/cuda:13.0.3-devel-ubuntu24.04@sha256:b7ae301dea2c162444795462ce17a05f6a516e5a75944b57af5b88540a1a2266 \
    --eval-requirements <site-packages>/gatedtrain_pack_text_gsm8k/eval-requirements.txt \
    --eval-python /opt/gatedtrain-keeper/python/<cpython-3.12>/bin/python3.12
```

The script builds `/opt/gatedtrain-keeper/eval-venv` from that interpreter, which must already sit under
`/opt/gatedtrain-keeper/python`: root installs a standalone CPython there before running the script, with
`env UV_PYTHON_INSTALL_DIR=/opt/gatedtrain-keeper/python uv python install 3.12` (the script checks that the tree is
root-owned and not group- or other-writable, and does not install it itself). The keeper serves the eval venv
read-only to its containers. The generator's interpreter is `bin/python` of the eval venv `gatedtrain setup host` builds; start the keeper with
`--eval-python PATH` when the eval venv lives elsewhere (the value is part of the keeper's signed environment record).
The variable `GATEDTRAIN_PACK_TEXT_GSM8K_EVAL_PYTHON` was removed in pack 0.4.0; use the keeper's `--eval-python`: when
the keeper's environment still sets it, the pack refuses to load and says so on stderr. The keeper runs the interpreter
only when it is a regular file inside one of its `--eval-tree` directories.

## The pipeline params

`pipeline.yaml` leaves these params null; a stage refuses to run until they are set. Copy the file, fill them in and pass
the copy to `gatedtrain project create --pipeline <copy> --keeper <socket>`:

| Param | Value |
|---|---|
| `choose_task_and_base.base_model_dir` | the Qwen3-0.6B directory fetched above, e.g. `/srv/gatedtrain/models/Qwen3-0.6B` |
| `choose_task_and_base.decoding` | optional: `greedy` (the default) or `sampled` |
| `smoke.image`, `train.image` | the CUDA devel image pinned by digest, held by the owner's rootless daemon |
| `smoke.runtime_dir`, `train.runtime_dir` | the runtime directory holding the owner-built `.venv`, e.g. `/srv/gatedtrain/runtime-gsm8k`; the host file's `[packs.text-gsm8k] runtime_dir` |
| `smoke.python_dir`, `train.python_dir` | the directory of uv-managed interpreters the venv was made from, e.g. `/srv/gatedtrain/python` |

`smoke` and `train` take the same three values. Two optional params describe the owner's GPU:

| Param | Value |
|---|---|
| `smoke.cuda_arch`, `train.cuda_arch` | the GPU's compute capability, such as `8.9` (`nvidia-smi --query-gpu=compute_cap`); it becomes `TORCH_CUDA_ARCH_LIST` in the job. Without it the job sets none and the toolchain reads the GPU. |
| `smoke.memory_limit_gb` | optional: a smoke bound **lower** than the owner's, in GB (10^9 bytes). The owner's bound is the host file's `gpu_mem_limit_gb` (default 22.5, a 24 GB card's); a pipeline value above it is refused, never applied, so an agent-written pipeline cannot raise the bound. The smoke record keeps the bound used and the owner's, and `check`, `train` and `update_lora` refuse a record whose bound the host no longer allows. |

`write_recipe.profile_steps` is optional (the recipe's value is the only
one accepted).

## Running a project

A project runs the pipeline one stage at a time with `gatedtrain project run`; `gatedtrain project plan` shows what a
stage would do first, and `gatedtrain project report` prints the gate report at the end. Creating a project with a
keeper, confirming the metric and checking the signed records with `verify` are described in gatedtrain's
[AI-native projects](https://github.com/gatedtrain/gatedtrain/blob/main/docs/ai-native.md) guide. `smoke` and `train`
need the GPU and count against the project's GPU-hour budget; `evaluate_sealed` runs on the GPU too, in the keeper's
container.

## Campaign rounds

`campaign-round.yaml` is the pipeline of one round project of a gatedtrain self-rewriting campaign. It ran once on a
GPU under greedy decoding (a dry-run campaign); under its sampled round decoding it has not run on a GPU. A round
project is made directly inside the campaign's directory, with the campaign's keeper, and opened as a round with
`gatedtrain campaign round-open`; put the round number in its goal (two round projects made in the same second with
the same goal, data and pipeline would get the same id). Copy the file, set `image`, `runtime_dir` and
`python_dir` of `find_weaknesses`, `smoke` and `update_lora` (the values of the [pipeline params](#the-pipeline-params);
the optional `cuda_arch` on the three of them and `memory_limit_gb` on `smoke` as there) and pass the copy to
`gatedtrain project create --pipeline <copy> --keeper <socket>`.

The stages, in order: `intake_seal`, `split_dev`, `use_chain_head`, `preregister`, `find_weaknesses`, `empty_replay`,
`build_targeted_train_set`, `write_recipe`, `smoke` (profile `lora_smoke`), `update_lora` (profile `lora_full`),
`evaluate_sealed`, `gate`, `report`. `find_weaknesses` needs the GPU, so gatedtrain counts it as a training stage and it
runs after `preregister`.

- **The base is the keeper's chain head.** `use_chain_head` takes no param: it asks the keeper for the files the
  round's baseline must list (round 1: the files declared at `campaign create --start-model DIR`; later: the last
  accepted round's candidate) and finds their bytes by name and sha256 in the start model directory noted at create
  and in the model references of the other round projects in the campaign's directory. Every candidate is hashed (links
  not followed); a file whose bytes are not found with the keeper's hash refuses the stage, and the keeper checks the
  hashes again at `evaluate_sealed`. Keep the start model directory and the earlier rounds' job outputs unchanged
  while the campaign runs.
- **The start model directory** (`campaign create --start-model DIR`) must hold exactly the six deployable files and
  nothing else: `config.json`, `generation_config.json`, `model.safetensors`, `tokenizer.json`,
  `tokenizer_config.json`, `chat_template.jinja`. gatedtrain hashes every plain file of the directory and signs that
  list when the campaign is created, so a wrong directory cannot be fixed later: it needs a new campaign. A Hugging
  Face download directory is not one (it holds other files, and at the pinned commit no `chat_template.jinja`). The
  `base-model` directory a `gsm8k_choose_task_and_base` stage writes is one; or prepare one from the download (the
  template written byte for byte as that stage writes it):

  ```sh
  mkdir /srv/gatedtrain/models/Qwen3-0.6B-start
  cd /srv/gatedtrain/models/Qwen3-0.6B
  cp config.json generation_config.json model.safetensors tokenizer.json tokenizer_config.json \
     /srv/gatedtrain/models/Qwen3-0.6B-start/
  python3 -c 'import json; t = json.load(open("tokenizer_config.json", encoding="utf-8"))["chat_template"]; \
      open("/srv/gatedtrain/models/Qwen3-0.6B-start/chat_template.jinja", "wb").write(t.encode("utf-8"))'
  chmod 0644 /srv/gatedtrain/models/Qwen3-0.6B-start/*
  ```
- **Decoding.** Every round deploys the pack's round decoding, `stages.ROUND_DECODING`: sampled, the 0.1.0 mode
  (temperature 0.7, top_p 1.0, at most 1,024 new tokens, four samples per item under seeds 11, 12, 13, 14), not the
  greedy default of `pipeline.yaml`. It is a pack constant: `use_chain_head` takes no `decoding` param. Create the
  campaign with that deployment, so that the confirmation names the mode and the keeper pins it from the start:

  ```sh
  gatedtrain-pack-text-gsm8k-deployment > round-deployment.json
  gatedtrain campaign create <campaign-dir> --deployment round-deployment.json ...
  ```

  The keeper refuses a round whose sampler or seeds differ from the pinned deployment (AN-8). `use_chain_head` reads
  the campaign's signed confirmation from the campaign's `records.jsonl` and refuses, before it copies anything, a
  confirmed deployment other than the round decoding. Without `--deployment` the confirmation says the mode is not
  pinned until round 1, and the keeper then pins whatever round 1's first granted attempt registers: before that
  grant a round 1 project can still register another deployment, and `use_chain_head` cannot check that pin (no
  keeper op shows it to a round project). So always create the campaign with `--deployment`. What a sampled score
  estimates, the arm time (about 194 s for 1,595 items, derived) and the GPU hours per round are in
  [Sampled campaign decoding](#sampled-campaign-decoding).
- **Dev answers.** `find_weaknesses` generates the dev answers with the round's sampler and the first of its seeds
  (11), with vLLM's default batching: the same generator file and sampler as the sealed tests, but in the owner's
  training runtime venv and image (with `cuda_arch`, also `TORCH_CUDA_ARCH_LIST`, which the keeper's sealed inference
  does not set), so the same decoder code, not the same build environment. The failure report records the decoding
  mode, the sampler and the seed. Like `smoke` and `train`, the job's plan reads the owner's `gpu_mem_limit_gb` from the
  host file (the job takes no `memory_limit_gb`), so a malformed bound there refuses it. Measured in the throughput
  probe (base model, one 24 GB GPU): 0.0274 s
  per sampled generation over 200 items and 49 s for the job to start; derived for 500 dev rows: about 63 s. It is
  estimated at 0.06 GPU hours (three times that, for a trained model's longer answers and the pace's spread), limit 20
  minutes (the keeper's own limit for one generator container; a dev job that runs out spends no alpha and is run
  again). Measured: the stage with the sampled sampler on 500 dev rows through the owner's backend took 53 s, 0.01 GPU
  hours, dev accuracy 0.63.
- **Smoke on the LoRA path.** `smoke` runs `lora_smoke`, so MM-38 judges the LoRA run; `update_lora` requires a smoke
  PASS of `lora_smoke` (and `gsm8k_train` one of the full-parameter `smoke`), and, like `train`, refuses a smoke record
  whose memory bound the host file's `gpu_mem_limit_gb` no longer allows.
- **Replay.** `build_targeted_train_set` gets the empty replay record of `empty_replay`: replay from the regression
  sets is not wired in this release (the keeper gives counts of a regression set's released rows, not the rows).
- **Report.** The `report` stage of a round project gets the keeper's signed round result instead of a project report;
  when the round's test passed, the keeper runs the campaign's regression check itself before it signs the result.
- **Tested on the CPU only.** `tests/test_e2e_campaign_fake.py` runs a three-round campaign through gatedtrain's
  command line and a real (same-user) keeper process: create with a converted multiple-choice regression set,
  confirm, approve, round 1 accepted, rounds 2 and 3 (both on round 1's candidate) better on the target but
  regressing on the regression set and not accepted, close, verify. It creates the campaign with the pack's
  deployment file and checks that the confirmation names the sampled decoding, that every round registers it, and
  that the keeper refuses a round 1 registration with the greedy deployment.
  The containers, the training jobs and vLLM are fakes there (the test's docstring lists what is real and what is
  not); no sampled campaign has run on a GPU.
- **`campaign verify` with a same-user keeper.** In the end to end and in the dry-run campaign the keeper ran as
  the agent's own user (the observed mode), and `campaign verify` exits 1 by design, with no problems listed: the report
  carries the same-user guarantee, not the separate-user one. It still shows that the keeper's signed records, the
  round projects and the report agree and that the headline recomputes; it does not show that the sealed sets were
  out of the agent's reach. It exits 0 only for a report of a keeper that runs as its own user.

Rules: TXT-6 (the campaign round's dev split, failure report and chain-head base), TXT-7 (training mix and replay).

## Regression sets

A self-rewriting campaign guards what it must not lose with a regression set (a second sealed set the keeper tests for
non-inferiority). The pack ships **pointers only** (`scenario.REGRESSION_SETS`, with the scorer, licence and minimum row
count of each) and a converter; it ships and fetches no data. The default set is `mmlu-test-mc4`: the MMLU test split
(four-choice questions), scored by the scorer `mc_letter` (`answer.score_mc`: the letter of the last `<answer>X</answer>`,
else, with no tag at all, a response that is only a lone letter; no letter scores 0; details under Known limits below).

What the owner does:

1. Download the source named by the pointer and export it to JSONL (`question`, `choices` with four strings, `answer` as
   0-3 or A-D; the ARC form `choices.text/label` and `answerKey` is accepted too).
2. Run `gatedtrain-pack-text-gsm8k-regression --src mmlu-test.jsonl --dst regression.jsonl`. It refuses by line number
   (never row content), drops duplicates (by the sha256 of the rendered question and choices) and counts them, and refuses fewer
   than 3,190 distinct rows with the count and the fix. It prints the sha256 of the source: **record it**. The pointer's
   `archive_sha256` is `None` with status `owner-to-record` because the author has no network and never invents a
   hash; pass the recorded hash as `--expect-sha256` afterwards, and a different file is refused. Without it the
   converter still converts and reports `sha256_checked: false`, since that run is how the owner learns the hash.
3. Give `regression.jsonl` to the keeper as the campaign's regression data and confirm its hash, size and scorer.

The licence (MIT) and the row count (about 14,000) of the default set are the author's recollection and **not
verified**: verify both before relying on the set.

How a multiple-choice item is prompted: each converted `input` is a plain string that starts with the line
`[gatedtrain-mc4]` (`generate_vllm.MC4_SENTINEL`), then the question and the choices `A. ...` to `D. ...`. The generator
uses its letter prompt only for an input that starts with that line exactly; the line is removed from the question the
model sees, and every other item gets the math prompt, byte for byte as in 0.1.0. This is a **pack-level workaround**:
the keeper runs one generator per model and has no per-set prompt. The proper fix is a per-set prompt in the
registration; that is an owner / gatedtrain item for a later version, and this marker is to be replaced then.

The letter prompt (`generate_vllm.MC_PROMPT`) is **measured** for answer-tag compliance: the share of answers whose last
`<answer>...</answer>` holds exactly one of A-D, the only form `mc_letter` scores apart from a bare letter. Owner rule
(2026-11-25): a multiple-choice set may serve as a campaign's regression set only once that compliance is at least 90 %
for the base model and for a trained round-1 model. The earlier one-sentence prompt (V0 below) reached 8.75 % and
22.5 % in a first probe, while about 65 % of the answers named the right letter in another form (`\boxed{B}`,
"Answer: B"), so `mc_letter` measured the format, not the ability. Only the prompt changed; the scorer did not.

How it was measured (2026-11-26, 04:21-04:46 UTC): generator probes, not the keeper: the pack's generator run in the
keeper's inference container image with the keeper's container flags, only `MC_PROMPT` swapped per variant (the
shipped text is byte for byte the measured Vf; the file's hash below also covers comments); Qwen3-0.6B (base) and a
LoRA-trained round-1 model of the dry-run campaign (whose files matched the keeper's record by sha256); campaign decoding
(temperature 0.7, top_p 1.0, seeds 11-14, at most 1,024 new tokens), 60 items x 4 seeds = 240 answers per cell. The
items are a **format probe, not an ability measure**: the screening set is 5 rows of an MMLU test fixture (all
abstract algebra, with short choices of 1 to 13 characters) and 55 synthetic items (a GSM8K train word problem, not
in any sealed set, with its numeric answer and three numeric distractors as choices A-D); the confirmation set is 60
fresh synthetic items (other rows, other distractors, letter drawn at random), run after the variant was chosen. The
prompt's example and nearly all items are arithmetic with short numeric choices: there is no evidence here for
knowledge questions or long-text choices. Compliance in %, point estimate [Wilson 95 % interval over the
240 answers; answers to one item are correlated: an item-cluster bootstrap gives intervals of about the same width for
Vf (lower ends 93.3 to 96.7) and up to about 5 points wider for the weaker variants]:

| Variant (instruction) | Screen, base | Screen, trained | Fresh, base | Fresh, trained |
|---|---|---|---|---|
| V0: one sentence, form at the end of the instruction (the earlier prompt, never released) | 12.1 [8.5, 16.8] | 23.8 [18.8, 29.5] | 7.5 [4.8, 11.5] | 24.2 [19.2, 30.0] |
| Va: form stated before and after the question, example tag | 100 [98.4, 100] | 90.8 [86.5, 93.9] | | |
| Vb: one worked example | 95.4 [92.0, 97.4] | 87.9 [83.2, 91.5] | | |
| Vc: one line after the question, "do not use \boxed" | 81.7 [76.3, 86.1] | 72.9 [67.0, 78.1] | | |
| Vd: Vb and Vc together | 97.9 [95.2, 99.1] | 94.6 [91.0, 96.8] | 95.0 [91.5, 97.1] | 94.2 [90.4, 96.5] |
| Ve: letter only, no explanation | 86.7 [81.8, 90.4] | 68.8 [62.6, 74.3] | | |
| **Vf (shipped): Vd, reasoning "in a few short lines", "pick the closest"** | 98.3 [95.8, 99.4] | 97.1 [94.1, 98.6] | **95.8 [92.5, 97.7]** | **98.8 [96.4, 99.6]** |

Vf was added after the first screening run, and Vd and Vf were screened in a second run (Vd again: 97.5 and 95.4, the
spread of a re-run). Vf was chosen before the fresh run by the higher screening compliance of the weaker (trained)
model: Vf 97.1 against Vd 95.0 (Vd's two runs pooled). Under greedy decoding (one pass, 60 fresh items) Vf reached
96.7 [88.6, 99.1] (base) and 98.3 [91.1, 99.7] (trained). The `mc_letter` score with Vf on the fresh items was 0.47
(base) and 0.73 (trained), against 0.05 and 0.21 with V0; these are scores on synthetic arithmetic items, not an
ability claim. Va is fully compliant on the base model only because that model then answers with the tag alone (about
7 tokens, no reasoning). With Vf, most misses of the trained model (9 of 10, screening and fresh runs) are long
answers (2,100 to 3,900 characters) that stop without a tag; most misses of the base model are short ones that copy
the instruction (`<answer>X</answer> where X is ...`) or write "Answer: D. 234".

**What this means for the regression set.** The 90 % target is met on these items for both models, by the point
estimate and by the lower Wilson bound. The items prove that the models follow the format; they are not the items of
a real regression set. Before a multiple-choice set is used as a campaign's regression set, its own items must be
probed the same way (base and trained model, campaign decoding) and reach the target; until then the regression set
stays a held-out GSM8K set, as in the dry-run campaign. The pointer default (`scenario.REGRESSION_SETS`) is unchanged.

Known limits of the letter prompt:

- **Compliance asymmetry between the arms.** An answer without a well-formed tag scores 0, so a compliance gap `g`
  between candidate and baseline shifts the measured regression difference by about `g x p` (`p` the accuracy on
  the compliant answers). For a real multiple-choice set, compare the two arms' compliance as well and require
  `g x p` to be much smaller than the set's margin `d_R` before using it as the regression set.
- **Letter bias.** With Vf the base model chose C for about 33 % of its tags on the fresh items, where C is the right
  letter of 22 %. The example's answer is C, but the base model also preferred C under V0, which has no example, so
  the bias is not only the example's. The check on real items must compare the tag-letter distributions of both arms
  with the label distribution.
- **Instruction side effects.** "If no choice seems exactly right, pick the closest one" removes abstention, and
  "reason in a few short lines" also shortens reasoning on knowledge questions; neither effect was measured on such
  questions.
- **Selection bias.** Vf was designed after the first screening run and chosen on screening numbers, so the screening
  columns are optimistic for it; only the fresh-set columns are unbiased estimates.

Known limits: a public default set's sealed rows are public, so a model may have seen them in pre-training, and
that contamination can mask forgetting; prefer the owner's own data as the regression set where there is any. When
replay from regression sets is wired, multiple-choice rows must be filtered out or given their own prompt and reward
(the training prompt and reward are the math ones). Scoring: `mc_letter` reads the content of the last
`<answer>X</answer>` tag; a tag with any other content (`<answer>B or C</answer>`) or an unclosed tag scores 0 and prose
letters are never consulted; with no tag, only a response that is a lone letter (`B`, `(B)`, `B.`, `B)`) counts. The
converter's de-duplication key is the sha256 of the rendered input (question and choices); the same stem with other
choices is a separate row. It reads a source of at most 256 MiB, lists at most 100 refused lines (the total is
given) and writes its output through a temporary file, with the owner's umask.

The sentinel branch and the measured letter prompt changed `generate_vllm.py`, so its hash differs from the 0.1.0 and
0.2.0 generators (see [Changes in 0.4.0](#changes-in-040)). Nothing in the pack pins the file's hash in code (it is
computed from the file); a test pins the letter prompt's text, so a new text fails until it is measured again. The
letter prompt runs under either decoding.

## What the keeper checks and what is cooperative

This section follows gatedtrain's
[AI-native projects](https://github.com/gatedtrain/gatedtrain/blob/main/docs/ai-native.md) guide. What the keeper
guarantees about the sealed data depends on its mode ("Keeper modes"): in same-user mode these checks show that the
procedure was followed, not that the data stayed unseen.

The keeper checks, from its own signed records: the models it evaluates (it copies the files a model reference lists
into its own state and checks their hashes), the sealed set and its labels (the container gets the sealed inputs, never
the labels), the container it runs the generator in (rootless daemon, `--network none`, `--read-only`,
`--cap-drop ALL`, one container per arm), the alpha spent per attempt, and the container seconds of the report's
`compute` block. A `/out` that does not hold exactly one well-formed `predictions.jsonl` is a crash that has spent its
alpha.

What is cooperative: the training side. The job records, the GPU budget, the GPU log and the `ctx.backend` rules hold
for drivers and stages that use the backend; anything running as the owner can start containers on the owner's daemon
itself or edit the project's records. The budget is enforced while a driver polls the job. The backend's job totals the
driver sends with the report request are "the driver's job records (cooperative, not checked by the keeper)". The
rootful-access check does not cover sudo, and `rootless = true` in the host file is the host file's word.

## Limits

- Linux x86_64, one NVIDIA GPU, a CUDA 13.0 driver; CPython 3.12 for both venvs.
- The base model is Qwen3-0.6B only; the stage checks its architecture.
- The training script is the recipe's: TRL GRPO, `smoke` (10 steps) and `full` (100 steps) profiles, no resume (a
  preemption restarts from step 0), `beta=0.0` (no reference model).
- The scorer reads the final number only; the training reward (math-verify) is a different function, so a gain on the
  sealed set is measured by `gsm8k_answer`, not by the training reward.
- The runtime venv must be built without bytecode and kept under 100,000 entries.
- `use_chain_head` hashes the chain head's files each time it is planned or run (about 2.4 GB for a float32 merged
  model, a few seconds to a minute depending on the disk), and once more while it copies them.
- A prototype: the models it trains are not promotable.

## Settings that depend on the GPU

The batch generator (`generate_vllm.py`) runs in the keeper's container with `max_model_len=2048`,
`gpu_memory_utilization=0.85`, bfloat16 and, for greedy decoding, `max_num_seqs=1` with prefix caching off. The training
script (`train_grpo.py`) uses a vLLM memory share of 0.30 and a micro-batch of 8. They were chosen and probed on one
24 GB GPU and are part of the pack's code (a registration names the generator by pack and name, and the file's
content enters through the keeper's signed environment record); they are not settings. `max_num_seqs=1` is
what makes greedy decoding deterministic and must stay.

**Re-probe on another GPU.** On a different GPU, or a different vLLM or driver, run the smoke stage and the greedy
determinism probe described under "Decoding" again before trusting the numbers: the peak memory against your bound, the
time of one arm against the generator's time limit, and the items that differ between the two seeds (it must be 0).
Raise `gpu_mem_limit_gb` in your host file only after measuring. The host file is written by you; a process
running as your own OS user (an agent with your shell) can edit it like any other file of yours, so the bound is recorded
and re-checked, not sealed.

## License

Apache License, Version 2.0 (`LICENSE`). See `NOTICE` for the copyright notice and `THIRD_PARTY_NOTICES.md` for the
third-party text the pack includes.

Names of third-party projects and products are trademarks of their owners; this pack is not affiliated with or
endorsed by them.
