"""Stages of the GSM8K scenario pack. Every stage's registry name is prefixed `gsm8k_`.

`gsm8k_choose_task_and_base` copies the six deployable files of the base model into a backend output directory;
`gsm8k_smoke` and `gsm8k_train` run the pack's `train_grpo.py` as GPU jobs of the project's backend (`ctx.backend`,
job.py `train_job`): smoke applies the MM-38 checks to the files the script writes at the top of /out, train hands the
last checkpoint's six deployable files off as the candidate. `gsm8k_split_dev` sets a dev set aside from the released
training rows and `gsm8k_find_weaknesses` runs the batch generator on it as a GPU job and writes the failure report
(design 5.8). `gsm8k_update_lora` trains a LoRA adapter on the base as a GPU job and hands off the adapter merged into
full weights (design 5.7). `gsm8k_use_chain_head` is a campaign round's base: the keeper's chain head, whose bytes it
finds by name and sha256 in the campaign root (design 5.3); `gsm8k_empty_replay` is the round's replay record, empty in
this release (regression replay is not wired).
Pack refusals use the rules `TXT-<n>`: TXT-1 training rows, TXT-2 base model, TXT-3 training output,
TXT-4 job parameters (as job.py), TXT-5 recipe, TXT-6 a campaign round's own inputs (dev split, failure report, the
chain-head base), TXT-7 targeted training set and replay record; smoke refusals MM-38.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
import stat
from fractions import Fraction
from decimal import Decimal
from pathlib import Path
from typing import Any

from gatedtrain.ainative.batch import DEFAULT_TIME_LIMIT_S, PREDICTIONS, read_predictions, sampler_doc
from gatedtrain.ainative.project import ArtifactRef
from gatedtrain.ainative.stage import Proposal, StageContext
from gatedtrain.ainative.trust_stages import SCHEMA_DEPLOYMENT, SCHEMA_MODEL_REF, SCHEMA_TRAIN_PART
from gatedtrain.canonical import canonical_json, sha256_bytes
from gatedtrain.errors import Problem, Refused
from gatedtrain.ext import launch
from gatedtrain.ext.smoke import GPU_MEM_LIMIT_GB

from . import job as job_mod
from .answer import label_ok, normalise, score
from .groups import group_keys
from .weakness import select_targets

SCHEMA_VERSION = 1
SCHEMA_PROFILE = "gatedtrain_pack_text_gsm8k.profile"
SCHEMA_TRAIN_SET = "gatedtrain_pack_text_gsm8k.train_set"
SCHEMA_RECIPE = "gatedtrain_pack_text_gsm8k.recipe"
SCHEMA_SMOKE = "gatedtrain_pack_text_gsm8k.smoke"
PERCENTILES = (("p50", 50), ("p90", 90), ("p99", 99))

GENERATOR = "text_gsm8k_vllm"           # the batch generator the scenario registers
ARCHITECTURE = "Qwen3ForCausalLM"
# The only files a model reference lists (and the base copy holds).
DEPLOYABLE = ("config.json", "generation_config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
              "chat_template.jinja")
# A source without it (the hub's Qwen3-0.6B at the pinned commit) has its template as the string `chat_template`
# of tokenizer_config.json; ChooseTaskAndBase writes that string to the base copy's chat_template.jinja.
TEMPLATE = "chat_template.jinja"
# The deployment decodes greedily by default (temperature 0, one evaluation seed, one sample per item): gatedtrain
# registers it as `decoding: greedy` and the keeper checks it with a control seed (AN-26). Sampled decoding
# (temperature 0.7 over four seeds, the pack's 0.1.0 mode) stays available with `decoding: sampled`.
GREEDY_SAMPLER = {"name": "vllm", "decoding": "greedy", "temperature": 0, "top_p": 1.0, "max_new_tokens": 1024,
                  "enable_thinking": False}
GREEDY_SEEDS = [11]
SAMPLED_SAMPLER = {"name": "vllm", "temperature": 0.7, "top_p": 1.0, "max_new_tokens": 1024, "enable_thinking": False}
SAMPLED_SEEDS = [11, 12, 13, 14]
DECODINGS = {"greedy": (GREEDY_SAMPLER, GREEDY_SEEDS), "sampled": (SAMPLED_SAMPLER, SAMPLED_SEEDS)}
SAMPLER, EVAL_SEEDS = GREEDY_SAMPLER, GREEDY_SEEDS
# The decoding of every round of a self-rewriting campaign (owner decision 2026-11-25, option A of the sampled-campaign
# design): a pack constant, not a param, so neither the agent nor the pipeline author picks it. Why sampled: the
# keeper runs one container per arm and stops it at 1,200 s (scenario.TIME_LIMIT_S, AN-25); greedy decoding runs one
# request at a time plus AN-26's control pass and fits only a few hundred items per arm, while sampled decoding (four
# seeds, vLLM's default batching) runs a default campaign set of 1,595 items in about 194 s (derived from the measured
# pace, README "Campaign rounds"). The estimand changes with it: an arm's score estimates the expected score under this
# sampler (temperature 0.7, 4 seeds), it is not bitwise reproducible and not a greedy score, and no determinism check
# applies (AN-26 is greedy-only). `round_deployment()` is the file a person passes to `gatedtrain campaign create
# --deployment`, so that the campaign confirmation names the mode and the keeper pins it from the start.
ROUND_DECODING = "sampled"
ROUND_SAMPLER, ROUND_SEEDS = DECODINGS[ROUND_DECODING]
# train_grpo.py PROFILES (max_steps); `train_job` passes no --max-steps, so these are the only steps a job runs.
PROFILE_STEPS = {"smoke": 10, "full": 100}
TRAINING_SEED = 42                      # train_grpo.py COMMON["seed"]
JOB_POLL_S = 30.0
# MM-38 smoke rules. Memory: memory.jsonl holds GB of 10^9 bytes (train_grpo.py make_memory_callback: `/ 1e9`), the
# bound is in the same unit, so no conversion; the peak is the largest of the device memory in use at a step's end
# and torch's peak allocated and reserved memory of the step.
MEMORY_LIMIT_GB = GPU_MEM_LIMIT_GB       # gatedtrain's default smoke bound (a 24 GB GPU's); the owner's is the host file's
MEMORY_KEYS = ("device_used_gb_at_step_end", "torch_max_allocated_gb", "torch_max_reserved_gb")
MIN_SAMPLES = 8
INPUTS_DIR = "train-inputs"
BASE_DIR = "base-model"
# The dev split and the dev-set error analysis (TXT-6).
SCHEMA_DEV_SET = "gatedtrain_pack_text_gsm8k.dev_set"
SCHEMA_FAILURE_REPORT = "gatedtrain_pack_text_gsm8k.failure_report"
DEV_PERCENT = 20                        # of the released training rows, rounded down
DEV_CAP = 500
DEV_SEED = ROUND_SEEDS[0]               # the one seed of the dev generation: the first of the round's seeds
MIN_SUPPORT = 20                        # weakness.select_targets defaults (design 5.8)
TARGETS_K = 2
# The dev generation runs the round's sampler (ROUND_SAMPLER, sampled) with one seed, DEV_SEED, on the generator's
# sampled path (vLLM's default batching, the seed passed with each request): the same generator and sampler as the
# sealed tests (not the same build environment: README, Campaign rounds). Its GPU estimate, from a throughput probe
# (2026-11-25, base Qwen3-0.6B, one 24 GB GPU):
# - measured: 0.0274 s per generation, the mean of four sampled passes over 200 items with the keeper's container
#   flags (0.021-0.034 s per pass), and 49 s from the dev job's start to the engine being ready (the greedy dev job);
# - derived: one pass over DEV_CAP items takes 49 + 500 x 0.0274, about 63 s (the pace extrapolated from 200 items);
# - the estimate is DEV_GPU_MARGIN times that, rounded up to 0.01 h: a trained model answers longer (in a dry-run
#   campaign a merged candidate ran about 1.4 to 1.5 times the base model's greedy pace, and 1.44 times its sampled
#   pace) and the pace varies by item set and pass. Measured since: the stage's sampled job on 500 dev rows took
#   53 s, 0.01 GPU-h, through the owner's backend.
# The time limit stays the plan's batch limit, the keeper's own limit for one generator container: gatedtrain's
# `DEFAULT_TIME_LIMIT_S`, imported as scenario.TIME_LIMIT_S is (a test ties the two): about 19 times the derived time,
# so a reduction would gain nothing but a failed job on a slow host. A dev job that runs out is a failed job that
# spends no alpha and is run again.
DEV_SAMPLED_S_PER_GENERATION = 0.0274
DEV_JOB_STARTUP_S = 49
DEV_GPU_MARGIN = 3
DEV_GPU_HOURS = math.ceil(DEV_GPU_MARGIN * (DEV_JOB_STARTUP_S + DEV_CAP * DEV_SAMPLED_S_PER_GENERATION) / 36) / 100
DEV_TIME_LIMIT_S = DEFAULT_TIME_LIMIT_S
DEV_INPUTS_DIR = "dev-inputs"
CODE_FILES = ("generate_vllm.py", "answer.py", "groups.py", "weakness.py")
# The targeted training set (TXT-7).
SCHEMA_REPLAY = "gatedtrain_pack_text_gsm8k.replay"
TARGET_SHARE = Fraction(2, 5)           # [call] default share of target rows in the mix; at most MAX_TARGET_SHARE
MAX_TARGET_SHARE = Fraction(1, 2)
REPLAY_SHARE = Fraction(1, 10)          # default and maximum share of replay rows
MIN_TRAIN_ROWS = 2690                   # the plan's training rows at round MDE 0.05
# The LoRA update (design 5.7): train_grpo.py's ADAPTER_DIR and MERGED_DIR (a test ties the names); the cut is the
# merged full-weights directory, the adapter stays in the job output for audit.
LORA_ADAPTER_DIR = "adapter"
LORA_MERGED_DIR = "merged"
# The smoke profiles (job.py PROFILES that run train_grpo.py's smoke profile): the full-parameter `smoke` (the
# default) and `lora_smoke`. A training run requires the smoke of its own kind (`smoke_profile_for`).
SMOKE_PROFILES = tuple(p for p, spec in job_mod.PROFILES.items() if spec.get("script_profile", p) == "smoke")
# The chain-head base (TXT-6). Bounds on what the stage reads while it looks for the head's bytes: a candidate file is
# hashed only up to this size (far above any model the pack deploys: Qwen3-0.6B's weights are about 2.4 GB in
# float32), a record of an earlier round project is read only up to this size (a model reference of six files is about
# 1 KB), and at most this many records are read in the campaign root (a round project holds a few dozen; a root over
# the bound is refused, never searched in part); a directory listing is read only up to MAX_DIR_ENTRIES entries (the
# campaign's directory holds its few files and one directory per round, at most the campaign's round cap; over the
# bound is refused).
MAX_MODEL_FILE_BYTES = 64 << 30
MAX_RECORD_BYTES = 1 << 20
MAX_SCANNED_RECORDS = 10_000
MAX_DIR_ENTRIES = 10_000
# The campaign's records (`records.jsonl`, the keeper's signed envelopes the driver keeps) are read only up to this
# size when `use_chain_head` looks for the signed confirmation: they hold a few signed records per round, a few KB each,
# so a campaign at the round cap stays far below it; over the bound is refused, never read in part.
MAX_CAMPAIGN_RECORDS_BYTES = 16 << 20
_CHECKPOINT = re.compile(r"checkpoint-([0-9]+)")
_CHUNK = 1 << 20


def _refuse(rule: str, field_: str, message: str, fix: str) -> Refused:
    return Refused([Problem(rule, field_, message, fix)])


def _percentile(sorted_vals: list[int], pct: int) -> int:
    """Nearest-rank percentile of a non-empty sorted list."""
    rank = -(-pct * len(sorted_vals) // 100)
    return sorted_vals[max(rank, 1) - 1]


class ProfileData:
    name = "gsm8k_profile_data"
    version = "0.1"
    inputs = {"train_part": SCHEMA_TRAIN_PART}
    outputs = {"profile": SCHEMA_PROFILE}
    needs: frozenset[str] = frozenset()
    params: frozenset[str] = frozenset()
    trains = False

    def _profile(self, ctx: StageContext) -> dict:
        rec = ctx.project.read_artifact(ctx.inputs["train_part"])
        rows = rec.get("rows") if isinstance(rec, dict) else None
        if not (isinstance(rows, list) and rows and all(isinstance(r, dict) and isinstance(r.get("input"), str)
                                                        and "label" in r for r in rows)):
            raise _refuse("TXT-1", "inputs.train_part.rows", "the training rows are missing, empty or malformed",
                          "rerun the stage that writes the train part")
        bad = [i for i, r in enumerate(rows) if not label_ok(r["label"])]
        if bad:
            shown = ", ".join(str(i) for i in bad[:10])
            raise _refuse("TXT-1", "inputs.train_part.rows", f"{len(bad)} of {len(rows)} labels are not numbers "
                          f"(row indexes from 0: {shown}{', ...' if len(bad) > 10 else ''})",
                          "fix the labels in the source data and intake it again")
        values = [Decimal(normalise(r["label"])) for r in rows]
        lengths = sorted(len(r["input"]) for r in rows)
        return {"schema": SCHEMA_PROFILE, "schema_version": SCHEMA_VERSION, "n": len(rows),
                "label_min": normalise(format(min(values), "f")), "label_max": normalise(format(max(values), "f")),
                "n_non_integer_labels": sum(1 for v in values if v != v.to_integral_value()),
                "question_chars": {"min": lengths[0], "max": lengths[-1],
                                   **{k: _percentile(lengths, p) for k, p in PERCENTILES}}}

    def plan(self, ctx: StageContext) -> Proposal:
        p = self._profile(ctx)
        return Proposal(self.name, f"profile {p['n']} training rows: labels {p['label_min']} to {p['label_max']}, "
                        f"question length p50 {p['question_chars']['p50']} chars", {}, {"n": p["n"]})

    def run(self, ctx: StageContext, decision: dict) -> dict[str, ArtifactRef]:
        return {"profile": ctx.project.write_artifact(ctx.stage or self.name, "profile", self._profile(ctx),
                                                      SCHEMA_PROFILE)}

    def check(self, ctx: StageContext, outputs: dict[str, ArtifactRef]) -> list[Problem]:
        p = ctx.project.read_artifact(outputs["profile"])
        n = ctx.project.read_artifact(ctx.inputs["train_part"]).get("rows")
        if not isinstance(p, dict) or p.get("n") != (len(n) if isinstance(n, list) else None):
            return [Problem("TXT-1", "profile.n", "the row count differs from the train part", "rerun gsm8k_profile_data")]
        return []


# ---------------------------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------------------------

def _meta(schema: str) -> dict:
    return {"schema": schema, "schema_version": SCHEMA_VERSION}


def _num(x: Any) -> bool:
    try:
        return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
    except OverflowError:                 # an integer too large for a float
        return False


def _read(ctx: StageContext, name: str, rule: str) -> dict:
    rec = ctx.project.read_artifact(ctx.inputs[name])
    if not isinstance(rec, dict):
        raise _refuse(rule, f"inputs.{name}", "the input record is not an object", "rerun the stage that writes it")
    return rec


def _sha256_path(path: Path | str, *, follow: bool = True) -> str | None:
    """`sha256:<hex>` of a regular file, None when what the open finds is not one (or, unless `follow`, a link)."""
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | (0 if follow else os.O_NOFOLLOW))
    with os.fdopen(fd, "rb") as f:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(_CHUNK), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _same(path: Path, sha256: str) -> bool:
    """`path` is a regular file of mode 0644 (not a link) whose content has this hash."""
    try:
        st = os.lstat(path)
        return (stat.S_ISREG(st.st_mode) and stat.S_IMODE(st.st_mode) == 0o644
                and _sha256_path(path, follow=False) == sha256)
    except OSError:
        return False


def _replace(dst: Path, write, expect: str | None = None) -> str:
    """`dst` replaced (never through a link) by a mode 0644 file that `write(f, h)` fills while updating the hash
    `h`: a temporary file in the same directory, synced and renamed. The new content's `sha256:`. With `expect`, a
    content of another hash is not renamed into place (the temporary file is removed, `dst` stays as it was)."""
    tmp = dst.with_name(f".{dst.name}.tmp")
    try:
        tmp.unlink()
    except FileNotFoundError:
        pass
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    h = hashlib.sha256()
    with os.fdopen(fd, "wb") as f:
        write(f, h)
        f.flush()
        os.fsync(f.fileno())
    got = "sha256:" + h.hexdigest()
    if expect is not None and got != expect:
        tmp.unlink()
        return got
    os.chmod(tmp, 0o644)
    os.replace(tmp, dst)
    return got


def _write_bytes(dst: Path, data: bytes) -> None:
    """`dst` holds `data` (mode 0644). An identical file is left as it is: same inode and mtime, so a job that mounts
    it keeps its key (large inputs are fingerprinted by size and mtime)."""
    if _same(dst, _sha256_bytes(data)):
        return

    def write(f, h):
        f.write(data)
        h.update(data)
    _replace(dst, write)


def _copy(src: Path, dst: Path) -> str:
    """`dst` a mode 0644 copy of `src` (left as it is when already identical); the copy's `sha256:`. TXT-2 when the
    source changed while it was copied."""
    want = _sha256_path(src)
    if want is None:
        raise _refuse("TXT-2", "params.base_model_dir", f"{src.name} is not a regular file",
                      "point base_model_dir at the downloaded model directory")
    if _same(dst, want):
        return want

    def write(f, h):
        with open(src, "rb") as fi:
            for chunk in iter(lambda: fi.read(_CHUNK), b""):
                f.write(chunk)
                h.update(chunk)
    got = _replace(dst, write)
    if got != want:
        raise _refuse("TXT-2", "params.base_model_dir", f"{src.name} changed while it was copied",
                      "leave the base model directory unchanged and run the stage again")
    return got


def _backend(ctx: StageContext, stage: str) -> Any:
    if ctx.backend is None:
        raise _refuse("TXT-4", "backend", f"stage {stage!r} needs the project's job backend (ctx.backend)",
                      "run the stage through the stage machine")
    return ctx.backend


def train_jsonl(rows: list[dict]) -> bytes:
    """The training file train_grpo.py reads (`load_rows`: one JSON object `{question, answer}` per line). JSON
    escapes every line break inside a value (U+2028 and U+2029 too, as ASCII escapes), so lines split on "\n" only."""
    return "".join(json.dumps({"question": r["question"], "answer": r["answer"]}, ensure_ascii=True, sort_keys=True,
                              separators=(",", ":")) + "\n" for r in rows).encode("ascii")


def _package_hashes() -> dict[str, str]:
    return {"script_sha256": _sha256_path(job_mod.TRAIN_SCRIPT), "prompt_sha256": _sha256_path(job_mod.PROMPT_FILE)}


def _model_files(ref: dict, field_: str, rule: str, fix: str) -> Path:
    """The directory holding the six deployable files a model reference lists (in DEPLOYABLE order)."""
    files = ref.get("files")
    names = [Path(str(f.get("path"))).name for f in files if isinstance(f, dict)] if isinstance(files, list) else []
    if names != list(DEPLOYABLE) or not all(isinstance(f.get("sha256"), str) for f in files):
        raise _refuse(rule, f"{field_}.files", f"the model reference does not list the six deployable files "
                      f"({', '.join(DEPLOYABLE)}) with their hashes", fix)
    dirs = {os.path.dirname(str(f["path"])) for f in files}
    if len(dirs) != 1 or not os.path.isabs(next(iter(dirs))):
        raise _refuse(rule, f"{field_}.files", "the model files do not lie in one absolute directory", fix)
    return Path(next(iter(dirs)))


def _changed_files(ref: dict) -> list[str]:
    """The names of the listed files that are no longer regular files with the listed hash."""
    bad = []
    for f in ref["files"]:
        try:
            ok = _sha256_path(f["path"], follow=False) == f["sha256"]
        except OSError:
            ok = False
        if not ok:
            bad.append(Path(f["path"]).name)
    return bad


# ---------------------------------------------------------------------------------------------------------------------
# Base model and deployment
# ---------------------------------------------------------------------------------------------------------------------

class ChooseTaskAndBase:
    """Task: GSM8K final numeric answers. Base: Qwen3 from `params.base_model_dir` (a model directory downloaded by
    the owner); its six deployable files are copied (mode 0644) into the backend output directory `base-model`, where
    the keeper user can read them, and listed with their hashes in the `base` model reference. A source without
    chat_template.jinja (the hub's download at the pinned commit) gets it from the non-empty string `chat_template` of
    its tokenizer_config.json, written byte for byte (UTF-8); the source directory is not changed."""

    name = "gsm8k_choose_task_and_base"
    version = "0.1"
    inputs = {"profile": SCHEMA_PROFILE}
    outputs = {"deployment": SCHEMA_DEPLOYMENT, "base": SCHEMA_MODEL_REF}
    needs: frozenset[str] = frozenset()
    params = frozenset({"base_model_dir", "decoding"})
    trains = False

    def _source(self, ctx: StageContext) -> Path:
        d = ctx.params.get("base_model_dir")
        fix = "set base_model_dir to the absolute path of the Qwen3 model directory downloaded on the host"
        if not (isinstance(d, str) and os.path.isabs(d) and os.path.isdir(d)):
            raise _refuse("TXT-2", "params.base_model_dir", f"base_model_dir {d!r} is not an absolute path of a "
                          "directory", fix)
        src = Path(d)
        missing = [n for n in DEPLOYABLE if not (src / n).is_file() and n != TEMPLATE]
        if not missing and not (src / TEMPLATE).is_file():
            self._template(src)                 # refuses when tokenizer_config.json has no template either
        if missing:
            raise _refuse("TXT-2", "params.base_model_dir", f"the base model directory lacks {', '.join(missing)} "
                          f"(a deployable model has {', '.join(DEPLOYABLE)})",
                          "download the complete model at the pinned commit")
        try:
            arch = json.loads((src / "config.json").read_text(encoding="utf-8")).get("architectures")
        except (OSError, ValueError, AttributeError):
            arch = None
        if not (isinstance(arch, list) and ARCHITECTURE in arch):
            raise _refuse("TXT-2", "params.base_model_dir", f"config.json does not name {ARCHITECTURE} in "
                          "`architectures`", "point base_model_dir at the Qwen3 model directory")
        return src

    @staticmethod
    def _template(src: Path) -> bytes:
        """The UTF-8 bytes of the string `chat_template` of `src/tokenizer_config.json`, for a source without
        chat_template.jinja (the hub's Qwen3-0.6B at the pinned commit keeps its template there). TXT-2 when the
        file is unreadable or the field is not a non-empty string."""
        fix = ("download the complete model at the pinned commit: its tokenizer_config.json holds the chat template "
               f"as the string `chat_template` (or the directory holds {TEMPLATE})")
        try:
            tok = json.loads((src / "tokenizer_config.json").read_bytes().decode("utf-8"))
        except (OSError, UnicodeDecodeError, ValueError):
            raise _refuse("TXT-2", "params.base_model_dir", f"the base model directory has no {TEMPLATE} and its "
                          "tokenizer_config.json is not readable JSON", fix) from None
        template = tok.get("chat_template") if isinstance(tok, dict) else None
        if not (isinstance(template, str) and template):
            raise _refuse("TXT-2", "params.base_model_dir", f"the base model directory has no {TEMPLATE} and its "
                          "tokenizer_config.json has no non-empty string `chat_template`", fix)
        return template.encode("utf-8")

    @staticmethod
    def _decoding(ctx: StageContext) -> tuple[dict, list]:
        d = ctx.params.get("decoding", "greedy")
        if d not in DECODINGS:
            raise _refuse("TXT-2", "params.decoding", f"decoding {d!r} is not one of {', '.join(DECODINGS)}",
                          "set decoding to greedy (the default) or sampled")
        sampler, seeds = DECODINGS[d]
        return dict(sampler), list(seeds)

    def plan(self, ctx: StageContext) -> Proposal:
        n = ctx.project.read_artifact(ctx.inputs["profile"]).get("n")
        src = self._source(ctx)
        sampler, seeds = self._decoding(ctx)
        how = "" if (src / TEMPLATE).is_file() else \
            f" ({TEMPLATE} written from the chat_template string of tokenizer_config.json)"
        return Proposal(self.name, f"task: GSM8K final numeric answer ({n} training rows); base model: "
                        f"{ARCHITECTURE} from {src}, its {len(DEPLOYABLE)} deployable files copied for the keeper"
                        f"{how}",
                        _base_choices(sampler, seeds), {"gpu_hours": 0.0})

    def run(self, ctx: StageContext, decision: dict) -> dict[str, ArtifactRef]:
        src = self._source(ctx)
        sampler, seeds = self._decoding(ctx)
        out = _backend(ctx, self.name).new_output_dir(BASE_DIR)
        files = []
        for n in DEPLOYABLE:
            if n == TEMPLATE and not (src / n).is_file():
                data = self._template(src)
                _write_bytes(out / n, data)
                sha = _sha256_bytes(data)
            else:
                sha = _copy(src / n, out / n)
            files.append({"path": str(out / n), "sha256": sha})
        return _write_base(ctx, ctx.stage or self.name, files, sampler, seeds)

    def check(self, ctx: StageContext, outputs: dict[str, ArtifactRef]) -> list[Problem]:
        sampler, seeds = self._decoding(ctx)
        return _check_base(ctx, outputs, "TXT-2", "rerun gsm8k_choose_task_and_base", sampler, seeds)


def round_deployment() -> dict:
    """The deployment of every campaign round, `{sampler, eval_seeds}` of ROUND_DECODING (a copy): the content of the
    file `gatedtrain campaign create --deployment` takes (`gatedtrain-pack-text-gsm8k-deployment` prints it) and the
    sampler and seeds `gsm8k_use_chain_head` deploys."""
    return {"sampler": dict(ROUND_SAMPLER), "eval_seeds": list(ROUND_SEEDS)}


def decoding_text(sampler: Any, seeds: Any) -> str:
    """A deployment in words for plans and refusals: its mode, temperature and seeds (`seeds` as given)."""
    if not isinstance(sampler, dict):
        return "a deployment without a sampler"
    greedy = sampler.get("decoding") == "greedy" or sampler.get("temperature") == 0
    seeds_ = ", ".join(str(s) for s in seeds) if isinstance(seeds, list) else repr(seeds)
    return (f"{'greedy' if greedy else 'sampled'} decoding (temperature {sampler.get('temperature')!r}, "
            f"seed{'' if isinstance(seeds, list) and len(seeds) == 1 else 's'} {seeds_})")


def _base_choices(sampler: dict, seeds: list) -> dict:
    """The decision a base stage proposes: the task and the deployed sampler and seeds."""
    return {"task": "gsm8k", "sampler": dict(sampler), "eval_seeds": list(seeds)}


def _write_base(ctx: StageContext, stage: str, files: list[dict], sampler: dict,
                seeds: list) -> dict[str, ArtifactRef]:
    """The `deployment` (`sampler` and `seeds`, one of DECODINGS) and the `base` model reference listing `files`
    (`{path, sha256}` in DEPLOYABLE order), the two outputs of a base stage."""
    deployment = {**_meta(SCHEMA_DEPLOYMENT), "sampler": dict(sampler), "eval_seeds": list(seeds)}
    base = {**_meta(SCHEMA_MODEL_REF), "generator": GENERATOR, "label": "base", "files": files}
    return {"deployment": ctx.project.write_artifact(stage, "deployment", deployment, SCHEMA_DEPLOYMENT),
            "base": ctx.project.write_artifact(stage, "base", base, SCHEMA_MODEL_REF)}


def _check_base(ctx: StageContext, outputs: dict[str, ArtifactRef], rule: str, fix: str, sampler: dict,
                seeds: list) -> list[Problem]:
    """A base stage's outputs: the deployment of `sampler` and `seeds`, and a base reference whose six files are
    still the listed mode 0644 files."""
    base = ctx.project.read_artifact(outputs["base"])
    dep = ctx.project.read_artifact(outputs["deployment"])
    if dep.get("sampler") != sampler or dep.get("eval_seeds") != seeds:
        return [Problem(rule, "deployment", "the deployment is not the pack's sampler and seeds", fix)]
    if base.get("generator") != GENERATOR or base.get("label") != "base":
        return [Problem(rule, "base", f"the base reference is not a {GENERATOR} base model", fix)]
    try:
        _model_files(base, "base", rule, fix)
    except Refused as exc:
        return list(exc.problems)
    bad = _changed_files(base) + [Path(f["path"]).name for f in base["files"] if os.path.exists(f["path"])
                                  and stat.S_IMODE(os.lstat(f["path"]).st_mode) != 0o644]
    if bad:
        return [Problem(rule, "base.files", f"{', '.join(sorted(set(bad)))}: not the listed mode 0644 file", fix)]
    return []


# ---------------------------------------------------------------------------------------------------------------------
# A campaign round's base: the keeper's chain head (design 5.3)
# ---------------------------------------------------------------------------------------------------------------------

_SHA256 = re.compile(r"sha256:[0-9a-f]{64}")
_CAMPAIGN_FIX = ("run gsm8k_use_chain_head in a campaign round project: a project directory directly inside the "
                 "campaign's directory (`gatedtrain campaign create`), opened as a round with `gatedtrain campaign "
                 "round-open`")
_BYTES_FIX = ("keep the start model directory named at `gatedtrain campaign create --start-model` and the earlier "
              "rounds' model outputs unchanged; the base is only ever a file whose sha256 is the keeper's")
_COPY_FIX = "leave the chain head's files unchanged and run the stage again"


def _plain_path(value: Any) -> bool:
    """An absolute path string without a control character (NUL, line breaks and the rest below U+0020, and DEL),
    the rule gatedtrain's `CampaignTrust.start_model_dir` applies to the start model hint."""
    return isinstance(value, str) and os.path.isabs(value) and not any(ord(c) < 32 or ord(c) == 127 for c in value)


def _candidate(path: Path) -> tuple[str, int, tuple[int, int]] | None:
    """(`sha256:`, size, (device, inode)) of the regular file at `path`, opened without following a link at its last
    component and read only up to MAX_MODEL_FILE_BYTES; None for anything else (missing, a link, not a regular file,
    larger, unreadable, or a path the OS refuses, such as one holding NUL)."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    except (OSError, ValueError):
        return None
    try:
        with os.fdopen(fd, "rb") as f:
            st = os.fstat(f.fileno())
            if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_MODEL_FILE_BYTES:
                return None
            h, n = hashlib.sha256(), 0
            for chunk in iter(lambda: f.read(_CHUNK), b""):
                n += len(chunk)
                if n > MAX_MODEL_FILE_BYTES:
                    return None
                h.update(chunk)
    except OSError:
        return None
    return "sha256:" + h.hexdigest(), n, (st.st_dev, st.st_ino)


def _file_id(path: Path) -> tuple[int, int] | None:
    """(device, inode) of the path itself (a link is not followed); None when it cannot be read."""
    try:
        st = os.lstat(path)
    except (OSError, ValueError):
        return None
    return st.st_dev, st.st_ino


def _read_record(path: Path) -> Any:
    """The JSON of a record file of at most MAX_RECORD_BYTES (a regular file, its link not followed); None for
    anything else."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    except (OSError, ValueError):
        return None
    try:
        with os.fdopen(fd, "rb") as f:
            st = os.fstat(f.fileno())
            if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_RECORD_BYTES:
                return None
            data = f.read(MAX_RECORD_BYTES + 1)
        return json.loads(data.decode("utf-8")) if len(data) <= MAX_RECORD_BYTES else None
    except (OSError, UnicodeDecodeError, ValueError):
        return None


def _plain_dir(path: Path) -> bool:
    try:
        return stat.S_ISDIR(os.lstat(path).st_mode)
    except (OSError, ValueError):
        return False


def _entries(path: Path) -> list[os.DirEntry]:
    """The entries of the directory `path`, by name; at most MAX_DIR_ENTRIES are read (more is refused, TXT-6), so a
    directory with a huge listing is never read or sorted whole. [] when it cannot be listed."""
    out = []
    try:
        with os.scandir(path) as it:
            for e in it:
                out.append(e)
                if len(out) > MAX_DIR_ENTRIES:
                    raise _refuse("TXT-6", "campaign", f"a directory in the campaign's directory holds more than "
                                  f"{MAX_DIR_ENTRIES} entries; the search for the chain head's bytes is bounded",
                                  "keep only the campaign's files and its round projects in the campaign's directory")
    except (OSError, ValueError):
        return []
    return sorted(out, key=lambda e: e.name)


_RECORDS_FIX = ("keep the campaign's records.jsonl as `gatedtrain campaign` writes it: a plain file of the keeper's "
                "signed records")


def campaign_confirmation(campaign: Any) -> dict | None:
    """The record of the campaign's signed `campaign_confirmation` (the values the person confirmed, with the
    `deployment` when the campaign was created with one), from the campaign's `records.jsonl`, where `gatedtrain
    campaign confirm` keeps the keeper's envelope: verified against the key the campaign is bound to and naming the
    campaign. None when the records hold no such envelope (lines that are not one are skipped, among them a line
    nested too deep for the JSON parser). Read without following
    a link and only up to MAX_CAMPAIGN_RECORDS_BYTES (TXT-6 otherwise). An early check for the pack only: the keeper
    enforces the pinned deployment itself (AN-8)."""
    from gatedtrain.ainative import signing
    from gatedtrain.ainative.campaign_client import RECORDS

    try:
        fd = os.open(campaign.root / RECORDS, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        raise _refuse("TXT-6", "campaign", f"the campaign's {RECORDS} cannot be read (a link, or not a readable file)",
                      _RECORDS_FIX) from None
    with os.fdopen(fd, "rb") as f:
        regular = stat.S_ISREG(os.fstat(f.fileno()).st_mode)
        data = f.read(MAX_CAMPAIGN_RECORDS_BYTES + 1) if regular else b""
    if not regular or len(data) > MAX_CAMPAIGN_RECORDS_BYTES:
        raise _refuse("TXT-6", "campaign", f"the campaign's {RECORDS} is not a regular file or holds more than "
                      f"{MAX_CAMPAIGN_RECORDS_BYTES} bytes; it is not read in part", _RECORDS_FIX)
    for line in data.split(b"\n"):
        if b"campaign_confirmation" not in line:
            continue
        try:
            env = json.loads(line)
            record = signing.verify(env, campaign.public, kind="campaign_confirmation")
        except (ValueError, RecursionError, Refused):     # not JSON, nested too deep, not a valid envelope
            continue
        if record.get("campaign_id") == campaign.campaign_id:
            return record
    return None


@dataclasses.dataclass
class _Scan:
    """What the search in the other round projects read, for the refusal text."""

    projects: int = 0           # round projects holding at least one model reference
    references: int = 0         # model references read
    skipped_records: int = 0    # records not read: too large, unreadable, not JSON
    skipped_paths: int = 0      # listed paths dropped: not a string, not absolute, a control character


class UseChainHead:
    """A campaign round's base model (design 5.3): the keeper's chain head, never a path from a param. The stage asks
    the keeper for the files this round's baseline must list (`ctx.trust.chain_head()`, gatedtrain's
    `KeeperTrust.chain_head`: `[{name, sha256}]`, round 1 the start files declared at `campaign create`, later the
    last accepted round's candidate) and finds their bytes by name and sha256 in two places of the campaign's
    directory, the parent of the round project's directory: (1) the start model directory noted at `campaign create`
    (`CampaignTrust.start_model_dir`, a hint) and (2) the model references of the other round projects in the
    campaign's directory (their listed files; paths that are not plain absolute paths are skipped). Every candidate is
    hashed once (links not followed, at most MAX_MODEL_FILE_BYTES; the same file listed again is not hashed again) and
    used only when its sha256 is the keeper's; a file without such a candidate refuses the stage (no fallback, no
    partial base). The six files are then copied (mode 0644, at most the size that was hashed) into the backend output
    directory `base-model` and listed in the `base` model reference, as `gsm8k_choose_task_and_base` does; a refusal
    while copying removes the copies this run wrote. The keeper checks the baseline's file hashes against its chain
    head again at `evaluate_sealed`, so another directory cannot become the base. The head must be exactly the six
    deployable files (the start model directory too: the `base-model` directory `gsm8k_choose_task_and_base` writes
    is one). The deployment is the pack's round decoding (ROUND_DECODING, sampled: ROUND_SAMPLER and ROUND_SEEDS),
    the same in every round; there is no `decoding` param. The keeper pins the deployment the campaign was created with
    (`campaign create --deployment`, named in the person's confirmation), else round 1's, and refuses a round that
    registers another (AN-8). Before it asks the keeper, the stage reads the campaign's signed confirmation from the
    campaign's records (`campaign_confirmation`): a confirmed deployment other than the round decoding refuses the stage
    (the round could not register); no confirmation, or one without a deployment, is named in the plan. TXT-6."""

    name = "gsm8k_use_chain_head"
    version = "0.1"
    inputs: dict[str, str] = {}
    outputs = {"deployment": SCHEMA_DEPLOYMENT, "base": SCHEMA_MODEL_REF}
    needs: frozenset[str] = frozenset()
    params: frozenset[str] = frozenset()
    trains = False

    @staticmethod
    def _campaign(ctx: StageContext) -> tuple[Path, Any]:
        """(the round project's directory, the `CampaignTrust` of its parent: the campaign's directory)."""
        if ctx.params:
            raise _refuse("TXT-6", "params", "gsm8k_use_chain_head takes no params (got "
                          f"{', '.join(sorted(ctx.params))}): the base is the keeper's chain head",
                          "remove the params from the pipeline")
        own = Path(os.path.abspath(ctx.project.root))
        if not _plain_dir(own):
            raise _refuse("TXT-6", "campaign", "the round project's directory is a link or not a directory",
                          _CAMPAIGN_FIX)
        try:
            from gatedtrain.ainative.campaign_client import CampaignTrust
        except ImportError:
            raise _refuse("TXT-6", "campaign", "this gatedtrain has no campaigns", "install a gatedtrain release with "
                          "campaigns") from None
        try:
            return own, CampaignTrust(own.parent)
        except Refused as exc:
            raise _refuse("TXT-6", "campaign", "the project is not inside a campaign's directory: its parent holds no "
                          f"valid campaign binding ({exc.problems[0].message})", _CAMPAIGN_FIX) from None

    @staticmethod
    def _head(ctx: StageContext) -> dict[str, str]:
        """The keeper's chain head as `{name: sha256}`, refused unless it is exactly the six deployable files."""
        get = getattr(ctx.trust, "chain_head", None)
        if not callable(get):
            raise _refuse("TXT-6", "chain_head", "the project's trust backend gives no chain head: the base of a "
                          "campaign round comes from the keeper", "create the round project with the campaign's keeper "
                          "(`gatedtrain project create --keeper`) directly inside the campaign's directory and open it "
                          "as a round with `gatedtrain campaign round-open`")
        try:
            head = get()
        except Refused as exc:
            raise Refused([Problem("TXT-6", "chain_head", "the keeper gives no chain head for this project (the "
                                   "keeper's refusal follows)", _CAMPAIGN_FIX), *exc.problems]) from None
        ok = (isinstance(head, list) and all(isinstance(f, dict) and set(f) == {"name", "sha256"}
                                             and isinstance(f["name"], str) and isinstance(f["sha256"], str)
                                             and _SHA256.fullmatch(f["sha256"]) for f in head))
        names = [f["name"] for f in head] if ok else []
        if not ok or sorted(names) != sorted(DEPLOYABLE):
            raise _refuse("TXT-6", "chain_head", "the keeper's chain head is not the six deployable files "
                          f"({', '.join(DEPLOYABLE)}), each once with a sha256",
                          "the start files are signed when the campaign is created and cannot change: create a new "
                          "campaign with `--start-model` naming a directory that holds exactly these six files (the "
                          "base-model directory gsm8k_choose_task_and_base writes is one; the README shows how to "
                          "prepare one)")
        return {f["name"]: f["sha256"] for f in head}

    @staticmethod
    def _recorded(croot: Path, own: Path, scan: _Scan) -> list[tuple[Path, str, str]]:
        """`(path, listed sha256, project directory name)` of every file the model references of the other round
        projects in the campaign's directory list (directories and records not followed through links; records of
        at most MAX_RECORD_BYTES; paths that are not plain absolute paths dropped). Refused when the directory holds
        more than MAX_SCANNED_RECORDS records, or a listing more than MAX_DIR_ENTRIES entries."""
        out, n = [], 0
        for proj in _entries(croot):
            if proj.name == own.name or not proj.is_dir(follow_symlinks=False):
                continue
            root = Path(proj.path)
            try:
                if not stat.S_ISREG(os.lstat(root / "project.yaml").st_mode) or not _plain_dir(root / "stages"):
                    continue
            except (OSError, ValueError):
                continue
            refs = 0
            for st in _entries(root / "stages"):
                if not st.is_dir(follow_symlinks=False):
                    continue
                for rec in _entries(Path(st.path)):
                    if not rec.name.endswith(".json"):
                        continue
                    n += 1
                    if n > MAX_SCANNED_RECORDS:
                        raise _refuse("TXT-6", "campaign", f"the campaign's directory holds more than "
                                      f"{MAX_SCANNED_RECORDS} stage records; the search for the chain head's bytes is "
                                      "bounded", "keep only the campaign's files and its round projects in the "
                                      "campaign's directory")
                    doc = _read_record(Path(rec.path))
                    if doc is None:
                        scan.skipped_records += 1
                        continue
                    if not (isinstance(doc, dict) and doc.get("schema") == SCHEMA_MODEL_REF
                            and isinstance(doc.get("files"), list)):
                        continue
                    refs += 1
                    for f in doc["files"]:
                        if isinstance(f, dict) and _plain_path(f.get("path")) and isinstance(f.get("sha256"), str):
                            out.append((Path(f["path"]), f["sha256"], proj.name))
                        else:
                            scan.skipped_paths += 1
            scan.references += refs
            scan.projects += refs > 0
        return out

    @staticmethod
    def _decoding(campaign: Any) -> str:
        """The round decoding in words with what pins it, for the plan; TXT-6 when the campaign's signed confirmation
        names a deployment other than the round decoding (`campaign_confirmation`)."""
        mine = decoding_text(ROUND_SAMPLER, ROUND_SEEDS)
        record = campaign_confirmation(campaign)
        if record is None:
            return (f"{mine} (no signed campaign confirmation in the campaign's records: the keeper checks the "
                    "pinned deployment at registration)")
        dep = record.get("deployment")
        if dep is None:
            return (f"{mine} (the campaign was created without --deployment: the keeper pins what round 1's first "
                    "granted attempt registers; this stage cannot check that pin)")
        sampler = dep.get("sampler") if isinstance(dep, dict) else None
        seeds = dep.get("eval_seeds") if isinstance(dep, dict) else None
        if sampler != ROUND_SAMPLER or seeds != ROUND_SEEDS:
            raise _refuse("TXT-6", "deployment", f"the campaign was confirmed with {decoding_text(sampler, seeds)}, "
                          f"but this pack's rounds deploy {mine} (ROUND_DECODING {ROUND_DECODING!r}); the keeper would "
                          "refuse the round's registration (AN-8)",
                          "a confirmed campaign keeps its decoding: create a new campaign with `gatedtrain campaign "
                          "create --deployment FILE`, FILE holding what `gatedtrain-pack-text-gsm8k-deployment` "
                          "prints, or run the rounds with the pack release the campaign was created for")
        return f"{mine}, as the campaign's records show; the keeper enforces the pin (AN-8)"

    def _resolve(self, ctx: StageContext) -> tuple[dict[str, str], dict[str, tuple[Path, int]], list[str], str]:
        """(the head `{name: sha256}`, the file holding each name's bytes and its hashed size, the sources used, the
        round decoding in words). Refused (TXT-6) when the campaign's confirmation pins another decoding, and unless
        every file of the head has a candidate whose sha256 is the keeper's."""
        own, campaign = self._campaign(ctx)
        decoding = self._decoding(campaign)
        head = self._head(ctx)
        try:
            start = campaign.start_model_dir()
        except Refused as exc:
            raise _refuse("TXT-6", "campaign", f"the campaign's start model hint is unreadable "
                          f"({exc.problems[0].message})", exc.problems[0].fix) from None
        found: dict[str, tuple[Path, int]] = {}
        sources: dict[str, str] = {}
        notes = []
        if start is None:
            notes.append("no start model directory is noted in the campaign's setup record")
        elif not _plain_dir(start):
            notes.append("the noted start model directory is a link, not a directory or not a usable path")
        else:
            for name, sha in head.items():
                got = _candidate(start / name)
                if got is not None and got[0] == sha:
                    found[name], sources[name] = (start / name, got[1]), "the start model directory"
        scan = _Scan()
        if len(found) < len(head):
            hashed: dict[tuple[int, int], str] = {}     # (device, inode) -> sha256: each file hashed once
            for path, listed, proj in self._recorded(own.parent, own, scan):
                name = path.name
                if name not in head or name in found or listed != head[name] or not _plain_dir(path.parent):
                    continue
                fid = _file_id(path)
                if fid is None or hashed.get(fid, head[name]) != head[name]:
                    continue
                got = _candidate(path)
                if got is None:
                    continue
                hashed[got[2]] = got[0]
                if got[0] == head[name]:
                    found[name], sources[name] = (path, got[1]), f"round project {proj}"
        missing = [n for n in DEPLOYABLE if n not in found]
        if missing:
            where = "; ".join(notes + [f"{scan.references} model reference(s) of {scan.projects} other round "
                                       f"project(s) read, {scan.skipped_records} record(s) skipped (too large, "
                                       f"unreadable or not JSON), {scan.skipped_paths} listed path(s) skipped (not a "
                                       "plain absolute path)"])
            raise _refuse("TXT-6", "chain_head", f"no file holds the bytes of the keeper's chain head for "
                          f"{', '.join(missing)} ({where}); every candidate is hashed and only a file with the "
                          "keeper's sha256 is used", _BYTES_FIX)
        return head, found, sorted(set(sources.values())), decoding

    def plan(self, ctx: StageContext) -> Proposal:
        head, _, sources, decoding = self._resolve(ctx)
        return Proposal(self.name, f"task: GSM8K final numeric answer; base model: the campaign's chain head "
                        f"({len(head)} files whose sha256 the keeper gives), their bytes found in "
                        f"{' and '.join(sources)}, copied for the keeper; deployment: {decoding}",
                        _base_choices(ROUND_SAMPLER, ROUND_SEEDS), {"gpu_hours": 0.0})

    def run(self, ctx: StageContext, decision: dict) -> dict[str, ArtifactRef]:
        head, found, _, _ = self._resolve(ctx)
        out = _backend(ctx, self.name).new_output_dir(BASE_DIR)
        files, written = [], []
        try:
            for n in DEPLOYABLE:
                src, size = found[n]
                if _copy_checked(src, out / n, head[n], size):
                    written.append(out / n)
                files.append({"path": str(out / n), "sha256": head[n]})
        except BaseException:
            for p in written:                       # no partial base: what this run wrote goes again
                try:
                    p.unlink()
                except OSError:
                    pass
            raise
        return _write_base(ctx, ctx.stage or self.name, files, ROUND_SAMPLER, ROUND_SEEDS)

    def check(self, ctx: StageContext, outputs: dict[str, ArtifactRef]) -> list[Problem]:
        return _check_base(ctx, outputs, "TXT-6", "rerun gsm8k_use_chain_head", ROUND_SAMPLER, ROUND_SEEDS)


def _copy_checked(src: Path, dst: Path, sha256: str, size: int) -> bool:
    """`dst` a mode 0644 copy of `src` whose content has `sha256`; True when this call wrote it. An existing `dst` is
    kept only when it is that content with a single link (a second hard link elsewhere could change it later); the
    source is opened without following a link, at most `size` bytes (the size that was hashed) are copied, and the
    copy is renamed into place only when it is `size` bytes with hash `sha256`. TXT-6 otherwise."""
    try:
        kept = os.lstat(dst).st_nlink == 1 and _same(dst, sha256)
    except (OSError, ValueError):
        kept = False
    if kept:
        return False
    try:
        fd = os.open(src, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    except (OSError, ValueError) as exc:
        raise _refuse("TXT-6", "chain_head", f"{src.name} cannot be opened ({type(exc).__name__})", _COPY_FIX) \
            from None
    grew = False
    with os.fdopen(fd, "rb") as fi:
        if not stat.S_ISREG(os.fstat(fi.fileno()).st_mode):
            raise _refuse("TXT-6", "chain_head", f"{src.name} is not a regular file", _COPY_FIX)

        def write(f, h):
            nonlocal grew
            left = min(size, MAX_MODEL_FILE_BYTES)
            while left > 0:
                chunk = fi.read(min(_CHUNK, left))
                if not chunk:
                    break
                f.write(chunk)
                h.update(chunk)
                left -= len(chunk)
            grew = bool(fi.read(1))
            if grew:
                h.update(b"\0")                     # never the keeper's hash: the copy is not renamed into place
        got = _replace(dst, write, expect=sha256)
    if grew or got != sha256:
        raise _refuse("TXT-6", "chain_head", f"{src.name} changed while it was copied: its bytes are no longer the "
                      "keeper's chain head", _COPY_FIX)
    return True


# ---------------------------------------------------------------------------------------------------------------------
# Training set and recipe
# ---------------------------------------------------------------------------------------------------------------------

class BuildTrainSet:
    """The keeper's training part rows `{input, label}` as the recipe's `{question, answer}` rows (the label
    normalised as the scorer does); the train stages write them as train.jsonl (`train_jsonl`), whose hash the
    record keeps."""

    name = "gsm8k_build_train_set"
    version = "0.1"
    inputs = {"train_part": SCHEMA_TRAIN_PART}
    outputs = {"train_set": SCHEMA_TRAIN_SET}
    needs: frozenset[str] = frozenset()
    params: frozenset[str] = frozenset()
    trains = False

    def _build(self, ctx: StageContext) -> dict:
        rows = _read(ctx, "train_part", "TXT-1").get("rows")
        if not (isinstance(rows, list) and rows and all(isinstance(r, dict) and isinstance(r.get("input"), str)
                                                        and "label" in r for r in rows)):
            raise _refuse("TXT-1", "inputs.train_part.rows", "the training rows are missing, empty or malformed",
                          "rerun the stage that writes the train part")
        bad = [i for i, r in enumerate(rows) if not label_ok(r["label"])]
        if bad:
            raise _refuse("TXT-1", "inputs.train_part.rows", f"{len(bad)} of {len(rows)} labels are not numbers "
                          f"(first row index from 0: {bad[0]})",
                          "fix the labels in the source data and intake it again")
        out = [{"question": r["input"], "answer": normalise(r["label"])} for r in rows]
        return {**_meta(SCHEMA_TRAIN_SET), "n": len(out), "train_jsonl_sha256": _sha256_bytes(train_jsonl(out)),
                "rows": out}

    def plan(self, ctx: StageContext) -> Proposal:
        n = self._build(ctx)["n"]
        return Proposal(self.name, f"write {n} training rows as the recipe's {{question, answer}} lines", {},
                        {"gpu_hours": 0.0, "n": n})

    def run(self, ctx: StageContext, decision: dict) -> dict[str, ArtifactRef]:
        return {"train_set": ctx.project.write_artifact(ctx.stage or self.name, "train_set", self._build(ctx),
                                                        SCHEMA_TRAIN_SET)}

    def check(self, ctx: StageContext, outputs: dict[str, ArtifactRef]) -> list[Problem]:
        t = ctx.project.read_artifact(outputs["train_set"])
        rows = t.get("rows")
        if not isinstance(rows, list) or t.get("n") != len(rows) \
                or t.get("train_jsonl_sha256") != _sha256_bytes(train_jsonl(rows)):
            return [Problem("TXT-1", "train_set", "the row count or the train.jsonl hash does not match the rows",
                            "rerun gsm8k_build_train_set")]
        return []


class WriteRecipe:
    """The recipe's settings: its fixed profiles (`train_grpo.py` PROFILES, which `train_job` runs as they are), the
    training seed, and the hashes of the script and prompt file the jobs mount. Only the template parameter
    `profile_steps` is accepted, and only with the script's values: the job passes no other step count."""

    name = "gsm8k_write_recipe"
    version = "0.1"
    inputs = {"train_set": SCHEMA_TRAIN_SET}
    outputs = {"recipe": SCHEMA_RECIPE}
    needs: frozenset[str] = frozenset()
    params = frozenset({"profile_steps"})
    trains = False

    def _steps(self, ctx: StageContext) -> dict:
        steps = ctx.params.get("profile_steps", PROFILE_STEPS)
        ok = (isinstance(steps, dict) and set(steps) == set(PROFILE_STEPS)
              and all(type(v) is int for v in steps.values()) and steps == PROFILE_STEPS)
        if not ok:
            raise _refuse("TXT-5", "params.profile_steps", f"profile_steps {steps!r} is not the recipe's "
                          f"{PROFILE_STEPS}: the training job runs train_grpo.py's fixed profiles",
                          f"leave profile_steps out, or set it to {PROFILE_STEPS}")
        return dict(steps)

    def _recipe(self, ctx: StageContext) -> dict:
        return {**_meta(SCHEMA_RECIPE), "profile_steps": self._steps(ctx), "seed": TRAINING_SEED,
                # A round runs smoke and then train or update_lora; each LoRA profile's estimate is its full-parameter
                # profile's (job.py), so the full-parameter profiles give the recipe's cost either way.
                "gpu_hours": {p: job_mod.PROFILES[p]["gpu_hours_est"] for p in job_mod.FULL_PARAMETER_PROFILES},
                "train_set_sha256": ctx.inputs["train_set"].sha256, **_package_hashes()}

    def plan(self, ctx: StageContext) -> Proposal:
        r = self._recipe(ctx)
        return Proposal(self.name, f"GRPO recipe: smoke {r['profile_steps']['smoke']} steps, full "
                        f"{r['profile_steps']['full']} steps, seed {r['seed']}", {"profile_steps": r["profile_steps"]},
                        {"gpu_hours": sum(r["gpu_hours"].values())})

    def run(self, ctx: StageContext, decision: dict) -> dict[str, ArtifactRef]:
        return {"recipe": ctx.project.write_artifact(ctx.stage or self.name, "recipe", self._recipe(ctx),
                                                     SCHEMA_RECIPE)}

    def check(self, ctx: StageContext, outputs: dict[str, ArtifactRef]) -> list[Problem]:
        r = ctx.project.read_artifact(outputs["recipe"])
        if r.get("train_set_sha256") != ctx.inputs["train_set"].sha256 or \
                any(r.get(k) != v for k, v in _package_hashes().items()):
            return [Problem("TXT-5", "recipe", "the recipe is not for this training set and this pack's script",
                            "rerun gsm8k_write_recipe")]
        return []


# ---------------------------------------------------------------------------------------------------------------------
# The training jobs
# ---------------------------------------------------------------------------------------------------------------------

def smoke_profile_for(profile: str) -> str:
    """The smoke profile a run of the job profile `profile` requires: the one of SMOKE_PROFILES with the same LoRA
    settings (none for the full-parameter profiles)."""
    lora = job_mod.PROFILES[profile].get("lora")
    return next(p for p in SMOKE_PROFILES if job_mod.PROFILES[p].get("lora") == lora)


class _JobStage:
    """What smoke and train share: the job parameters, the checked inputs, and one run of `train_job`."""

    version = "0.1"
    needs = frozenset({"gpu"})
    # `cuda_arch` and `memory_limit_gb` are optional (see `_params`): `memory_limit_gb` can only lower the owner's bound.
    params = frozenset({"image", "runtime_dir", "python_dir", "cuda_arch", "memory_limit_gb"})
    PROFILE = ""
    RULE = ""

    def _params(self, ctx: StageContext) -> dict:
        image = ctx.params.get("image")
        if not (isinstance(image, str) and image):
            raise _refuse("TXT-4", "params.image", f"image {image!r} is not an image reference",
                          f"set image to the recipe's CUDA image pinned by digest ({job_mod.IMAGE})")
        out = {"image": image}
        for key in ("runtime_dir", "python_dir"):
            v = ctx.params.get(key)
            if not (isinstance(v, str) and os.path.isabs(v)):
                raise _refuse("TXT-4", f"params.{key}", f"{key} {v!r} is not an absolute path",
                              f"set {key} (the pipeline YAML says how)")
            out[key] = Path(v)
        arch = ctx.params.get("cuda_arch")
        if arch is not None:
            if not job_mod.valid_cuda_arch(arch):
                raise _refuse("TXT-4", "params.cuda_arch", f"cuda_arch {arch!r} is not a list of compute capabilities",
                              "set cuda_arch to your GPU's compute capability such as 8.9, or leave it null")
            out["cuda_arch"] = arch
        # The memory bound is the owner's: the host file's `gpu_mem_limit_gb` (else gatedtrain's default). A pipeline,
        # which an agent may have written, can ask for a lower bound and never for a higher one: a value above the
        # owner's is refused, not applied.
        owner = launch.owner_gpu_mem_limit_gb()
        limit = ctx.params.get("memory_limit_gb")
        if limit is None:
            limit = owner
        elif not (_num(limit) and limit > 0):
            raise _refuse("TXT-4", "params.memory_limit_gb", f"memory_limit_gb {limit!r} is not a number above 0",
                          "set memory_limit_gb to the GB (10^9 bytes) of GPU memory a smoke run may peak at, at most "
                          "the owner's bound, or leave it null")
        elif limit > owner:
            raise _refuse("TXT-4", "params.memory_limit_gb", f"memory_limit_gb {limit:.15g} is above the owner's bound of "
                          f"{owner:.15g} GB (the host file's gpu_mem_limit_gb, else gatedtrain's default); a pipeline can "
                          "only lower it", f"set memory_limit_gb to at most {owner:.15g}, or leave it null; the owner "
                          "raises the bound by setting gpu_mem_limit_gb in the host file")
        out["memory_limit_gb"] = limit
        out["owner_memory_limit_gb"] = owner
        # The adapter's runtime (the host file's [packs.text-gsm8k] runtime_dir), its venv's python and lock: plan refuses as
        # train_job would, before a GPU job is submitted.
        job_mod.check_runtime(out["runtime_dir"])
        return out

    def _base(self, ctx: StageContext, *, hashes: bool) -> Path:
        fix = "rerun gsm8k_choose_task_and_base"
        base = _read(ctx, "base", "TXT-2")
        d = _model_files(base, "inputs.base", "TXT-2", fix)
        bad = _changed_files(base) if hashes else [n for n in DEPLOYABLE if not (d / n).is_file()]
        if bad:
            raise _refuse("TXT-2", "inputs.base.files", f"{', '.join(bad)}: not the base model file its reference "
                          "lists (changed or removed since gsm8k_choose_task_and_base)", fix)
        return d

    def _recipe(self, ctx: StageContext) -> tuple[dict, dict]:
        recipe, ts = _read(ctx, "recipe", "TXT-5"), _read(ctx, "train_set", "TXT-1")
        fix = "rerun gsm8k_write_recipe"
        if recipe.get("train_set_sha256") != ctx.inputs["train_set"].sha256:
            raise _refuse("TXT-5", "inputs.recipe", "the recipe was written for another training set", fix)
        if any(recipe.get(k) != v for k, v in _package_hashes().items()):
            raise _refuse("TXT-5", "inputs.recipe", "the recipe names another train_grpo.py or prompt file than this "
                          "pack's", fix)
        rows = ts.get("rows")
        if not isinstance(rows, list) or ts.get("train_jsonl_sha256") != _sha256_bytes(train_jsonl(rows)):
            raise _refuse("TXT-1", "inputs.train_set", "the training set's rows do not match its hash",
                          "rerun gsm8k_build_train_set")
        return recipe, ts

    def _estimate(self, profile: str | None = None) -> dict:
        return {"gpu_hours": job_mod.PROFILES[profile or self.PROFILE]["gpu_hours_est"]}

    def _smoke_passed(self, ctx: StageContext, profile: str | None = None) -> None:
        """The smoke input is a PASS of these inputs, run with the smoke profile of this run's kind (`profile`,
        default the stage's PROFILE; `smoke_profile_for`): a full-parameter run needs the full-parameter smoke, a
        LoRA run the LoRA smoke. A smoke record without `profile` is the full-parameter smoke."""
        s = _read(ctx, "smoke", "MM-38")
        if s.get("verdict") != "PASS":
            raise _refuse("MM-38", "inputs.smoke", "the smoke run did not pass", "rerun gsm8k_smoke")
        profile = profile or self.PROFILE
        want, got = smoke_profile_for(profile), s.get("profile", Smoke.PROFILE)
        if got != want:
            raise _refuse("MM-38", "inputs.smoke", f"the smoke run used profile {got!r}; a {profile} run needs a "
                          f"{want} smoke", f"run gsm8k_smoke with profile {want} on these inputs")
        for key in ("base", "train_set", "recipe"):
            if s.get(f"{key}_sha256") != ctx.inputs[key].sha256:
                raise _refuse("MM-38", "inputs.smoke", f"the smoke run passed with another {key} than this "
                              "training run's", "rerun gsm8k_smoke on these inputs")
        bound = s.get("memory_limit_gb")           # the bound it was judged against must still be one the owner allows
        if not (_num(bound) and 0 < bound <= launch.owner_gpu_mem_limit_gb()):
            raise _refuse("MM-38", "inputs.smoke", f"the smoke run was judged against a memory bound ({bound!r} GB) "
                          "that the host's gpu_mem_limit_gb no longer allows", "rerun gsm8k_smoke")

    def _run_job(self, ctx: StageContext, profile: str | None = None) -> tuple[Any, str]:
        """Write the job's inputs, build the job of `profile` (default: the stage's PROFILE), ask for its output
        directory by its key, submit (a job of the same key reattaches) and wait. The backend and the job id of a
        succeeded job."""
        profile = profile or self.PROFILE
        p = self._params(ctx)
        base_dir = self._base(ctx, hashes=True)
        recipe, ts = self._recipe(ctx)
        backend = _backend(ctx, self.name)
        digest = ctx.inputs["train_set"].sha256.removeprefix("sha256:")[:12]
        inputs = backend.new_output_dir(f"{INPUTS_DIR}-{digest}")
        _write_bytes(inputs / "train.jsonl", train_jsonl(ts["rows"]))
        _write_bytes(inputs / "prompt.txt", job_mod.PROMPT_FILE.read_bytes())
        _write_bytes(inputs / "train_grpo.py", job_mod.TRAIN_SCRIPT.read_bytes())
        j = job_mod.train_job(profile=profile, image=p["image"], python_dir=p["python_dir"], inputs_dir=inputs,
                              base_dir=base_dir, seed=recipe["seed"], runtime_dir=p["runtime_dir"],
                              cuda_arch=p.get("cuda_arch"))
        j = dataclasses.replace(j, output_dir=str(backend.new_output_dir(j.label, key=j.key())))
        job_id = backend.submit(j)
        status = backend.wait(job_id, poll_s=JOB_POLL_S)
        if status.state != "succeeded":
            raise _refuse(self.RULE, f"{profile}.job", f"the {profile} training job {job_id} ended "
                          f"{status.state}" + (f" ({status.reason})" if status.reason else ""),
                          "read `gatedtrain project job logs`, fix the cause and run the stage again")
        return backend, job_id


def _jsonl(path: Path, listed: dict, name: str) -> list:
    """The JSON lines of the job's output file `name` (split on "\n" only), checked against the backend's listing."""
    f = listed.get(name)
    if f is None:
        raise _refuse("MM-38", f"smoke.{name}", f"the smoke job wrote no {name}", "rerun smoke with the pack's script")
    data = (path / name).read_bytes()
    if _sha256_bytes(data) != f["sha256"]:
        raise _refuse("MM-38", f"smoke.{name}", f"{name} changed after the job ended", "rerun smoke")
    try:
        return [json.loads(line) for line in data.decode("utf-8").split("\n") if line.strip()]
    except (UnicodeDecodeError, ValueError):
        raise _refuse("MM-38", f"smoke.{name}", f"{name} is not JSON lines", "rerun smoke with the pack's script") \
            from None


def smoke_measures(samples: list, memory: list) -> dict:
    """The MM-38 measurements from train_grpo.py's samples.jsonl lines (GSM8KReward._log: per step and prompt row,
    `completions`, `reward_mean` and the pack's `completion_sha256`) and memory.jsonl lines (make_memory_callback:
    `step`, `seconds` and MEMORY_KEYS in GB). Raises ValueError on a malformed line."""
    n = 0
    reward_sum = 0.0
    digests: set[str] = set()
    for i, r in enumerate(samples):
        hs = r.get("completion_sha256") if isinstance(r, dict) else None
        k = r.get("completions") if isinstance(r, dict) else None
        if not (isinstance(hs, list) and all(isinstance(h, str) for h in hs) and type(k) is int and k == len(hs)
                and _num(r.get("reward_mean"))):
            raise ValueError(f"samples.jsonl line {i + 1} has no completion hashes, completion count and mean reward")
        n += k
        reward_sum += r["reward_mean"] * k
        digests.update(hs)
    peaks, seconds, steps = [], [], []
    for i, r in enumerate(memory):
        if not isinstance(r, dict):
            raise ValueError(f"memory.jsonl line {i + 1} is not an object")
        peaks += [r[k] for k in MEMORY_KEYS if _num(r.get(k))]
        seconds += [r["seconds"]] if _num(r.get("seconds")) else []
        steps += [r["step"]] if type(r.get("step")) is int else []
    if not peaks:
        raise ValueError("memory.jsonl holds no GPU memory measurement")
    return {"n_samples": n, "n_distinct_completions": len(digests),
            "reward_mean": reward_sum / n if n else 0.0, "all_rewards_zero": n > 0 and reward_sum == 0,
            "peak_gpu_mem_gb": max(peaks), "steps": max(steps, default=0),
            "seconds_per_step": sum(seconds) / len(seconds) if seconds else None}


def smoke_reasons(m: dict, memory_limit_gb: float = MEMORY_LIMIT_GB) -> list[str]:
    """The MM-38 reasons the measurements give, as sentences; [] is a PASS. `memory_limit_gb` is the bound the smoke
    run was judged against (the owner's `memory_limit_gb` parameter, recorded in the smoke record)."""
    out = []
    if m["n_samples"] < MIN_SAMPLES:
        out.append(f"only {m['n_samples']} samples (at least {MIN_SAMPLES} are needed to judge)")
    else:
        if m["all_rewards_zero"]:
            out.append(f"all rewards are 0 across {m['n_samples']} samples")
        d = m["n_distinct_completions"]
        if d < 2:
            out.append(f"{d} distinct completion{'' if d == 1 else 's'} across {m['n_samples']} samples")
    if m["peak_gpu_mem_gb"] > memory_limit_gb:
        out.append(f"peak GPU memory {m['peak_gpu_mem_gb']:g} GB is over the bound of {memory_limit_gb:g} GB")
    return out


class Smoke(_JobStage):
    """The recipe's smoke profile (`PROFILE_STEPS`) as a GPU job, then MM-38: refused when every reward is 0, when fewer
    than 2 distinct completions appear across `MIN_SAMPLES` samples, or when the peak GPU memory is over the bound
    (`memory_limit_gb`, by default gatedtrain's).

    The param `profile` is one of SMOKE_PROFILES: `smoke` (the default, the full-parameter smoke `gsm8k_train`
    requires) or `lora_smoke` (the same steps with the LoRA flags, which `gsm8k_update_lora` requires, so MM-38 covers
    the LoRA path). The record of a `lora_smoke` run names its `profile`; the default record is unchanged and names
    none."""

    name = "gsm8k_smoke"
    inputs = {"base": SCHEMA_MODEL_REF, "train_set": SCHEMA_TRAIN_SET, "recipe": SCHEMA_RECIPE}
    outputs = {"smoke": SCHEMA_SMOKE}
    params = _JobStage.params | {"profile"}
    trains = False
    PROFILE = "smoke"
    RULE = "MM-38"

    def _profile(self, ctx: StageContext) -> str:
        profile = ctx.params.get("profile", self.PROFILE)
        if not (isinstance(profile, str) and profile in SMOKE_PROFILES):
            raise _refuse("TXT-4", "params.profile", f"profile {profile!r} is not a smoke profile",
                          f"leave profile out (default {self.PROFILE}) or set it to one of {', '.join(SMOKE_PROFILES)}")
        return profile

    def plan(self, ctx: StageContext) -> Proposal:
        profile = self._profile(ctx)
        p = self._params(ctx)
        self._base(ctx, hashes=False)
        recipe, ts = self._recipe(ctx)
        kind = "" if profile == self.PROFILE else "LoRA "
        return Proposal(self.name, f"{kind}smoke-train {recipe['profile_steps']['smoke']} GRPO steps on {ts['n']} rows "
                        f"in {p['image']}; refuse all-zero rewards, one repeated completion or peak GPU memory over "
                        f"{p['memory_limit_gb']:g} GB", {}, self._estimate(profile))

    def run(self, ctx: StageContext, decision: dict) -> dict[str, ArtifactRef]:
        profile = self._profile(ctx)
        backend, job_id = self._run_job(ctx, profile)
        arts = backend.artifacts(job_id)
        listed = {f["path"]: f for f in arts["files"]}
        top = Path(arts["output_dir"])
        samples, memory = _jsonl(top, listed, "samples.jsonl"), _jsonl(top, listed, "memory.jsonl")
        try:
            m = smoke_measures(samples, memory)
        except ValueError as exc:
            raise _refuse("MM-38", "smoke", f"the smoke output cannot be judged: {exc}",
                          "rerun smoke with the pack's train_grpo.py (without --no-sample-log)") from None
        reasons = smoke_reasons(m, self._params(ctx)["memory_limit_gb"])
        if reasons:
            raise _refuse("MM-38", "smoke", f"the smoke run {job_id} is degenerate or over the memory bound: "
                          f"{'; '.join(reasons)}",
                          "change the recipe, the data or the base model so the smoke run learns from varied "
                          "completions within the GPU's memory")
        del m["all_rewards_zero"]
        out = {**_meta(SCHEMA_SMOKE), "verdict": "PASS", "reasons": [], "job_id": job_id, **m,
               "memory_unit": "GB (10^9 bytes)",
               "memory_limit_gb": self._params(ctx)["memory_limit_gb"],
               "owner_memory_limit_gb": self._params(ctx)["owner_memory_limit_gb"],
               "base_sha256": ctx.inputs["base"].sha256, "train_set_sha256": ctx.inputs["train_set"].sha256,
               "recipe_sha256": ctx.inputs["recipe"].sha256}
        if profile != self.PROFILE:
            out["profile"] = profile
        return {"smoke": ctx.project.write_artifact(ctx.stage or self.name, "smoke", out, SCHEMA_SMOKE)}

    def check(self, ctx: StageContext, outputs: dict[str, ArtifactRef]) -> list[Problem]:
        s = ctx.project.read_artifact(outputs["smoke"])
        try:
            bound = s["memory_limit_gb"]
            if not (_num(bound) and 0 < bound <= launch.owner_gpu_mem_limit_gb()):
                raise TypeError("memory_limit_gb")        # not a bound the owner's host allows (it may have been lowered)
            again = smoke_reasons({**s, "all_rewards_zero": s.get("reward_mean") == 0}, bound)
        except (KeyError, TypeError):
            again = ["incomplete record"]
        if s.get("verdict") != "PASS" or s.get("reasons") != [] or again:
            return [Problem("MM-38", "smoke.verdict", "the smoke record is not a PASS its measurements support",
                            "rerun smoke")]
        try:
            want = self._profile(ctx)
        except Refused as exc:
            return list(exc.problems)
        # The default record names no profile; any other names the one the stage's param asks for.
        if s.get("profile", self.PROFILE) != want or s.get("profile") == self.PROFILE:
            return [Problem("MM-38", "smoke.profile", f"the smoke record is not a run of this stage's profile {want}",
                            "rerun smoke")]
        return []


class Train(_JobStage):
    """The recipe's full profile (`PROFILE_STEPS`) as a GPU job after a smoke PASS of the same inputs; the candidate is the
    last checkpoint's six deployable files, handed off by the backend (each `o+r` in `o+x` directories)."""

    name = "gsm8k_train"
    params = _JobStage.params - {"memory_limit_gb"}          # the memory bound is the smoke stage's
    inputs = {"base": SCHEMA_MODEL_REF, "train_set": SCHEMA_TRAIN_SET, "recipe": SCHEMA_RECIPE,
              "smoke": SCHEMA_SMOKE}
    outputs = {"model": SCHEMA_MODEL_REF}
    trains = True
    PROFILE = "full"
    RULE = "TXT-3"

    def plan(self, ctx: StageContext) -> Proposal:
        self._smoke_passed(ctx)
        p = self._params(ctx)
        self._base(ctx, hashes=False)
        recipe, ts = self._recipe(ctx)
        return Proposal(self.name, f"GRPO-train {recipe['profile_steps']['full']} steps on {ts['n']} rows in "
                        f"{p['image']}; the candidate is the last checkpoint", {}, self._estimate())

    def run(self, ctx: StageContext, decision: dict) -> dict[str, ArtifactRef]:
        self._smoke_passed(ctx)
        backend, job_id = self._run_job(ctx)
        paths = {f["path"] for f in backend.artifacts(job_id)["files"]}
        cuts = {int(m.group(1)) for p in paths if "/" in p
                for m in [_CHECKPOINT.fullmatch(p.split("/", 1)[0])] if m}
        if not cuts:
            raise _refuse("TXT-3", "train.checkpoints", f"the training job {job_id} wrote no checkpoint-<N> directory",
                          "read `gatedtrain project job logs` and run the stage again")
        last = max(cuts)
        missing = [n for n in DEPLOYABLE if f"checkpoint-{last}/{n}" not in paths]
        if missing:
            raise _refuse("TXT-3", f"train.checkpoint-{last}", f"the last checkpoint checkpoint-{last} of job {job_id} "
                          f"lacks {', '.join(missing)}", "fix the training script's save and run the stage again")
        files = backend.hand_off(job_id, [f"checkpoint-{last}/{n}" for n in DEPLOYABLE])
        model = {**_meta(SCHEMA_MODEL_REF), "generator": GENERATOR, "label": "candidate", "job_id": job_id,
                 "checkpoint": last, "files": files}
        return {"model": ctx.project.write_artifact(ctx.stage or self.name, "model", model, SCHEMA_MODEL_REF)}

    def check(self, ctx: StageContext, outputs: dict[str, ArtifactRef]) -> list[Problem]:
        fix = "rerun gsm8k_train"
        m = ctx.project.read_artifact(outputs["model"])
        if m.get("generator") != GENERATOR or m.get("label") != "candidate":
            return [Problem("TXT-3", "model", f"the model is not a {GENERATOR} candidate", fix)]
        try:
            d = _model_files(m, "model", "TXT-3", fix)
        except Refused as exc:
            return list(exc.problems)
        if d.name != f"checkpoint-{m.get('checkpoint')}":
            return [Problem("TXT-3", "model.files", "the files are not those of the recorded checkpoint", fix)]
        bad = _changed_files(m) + [Path(f["path"]).name for f in m["files"] if os.path.exists(f["path"])
                                   and not os.lstat(f["path"]).st_mode & stat.S_IROTH]
        if bad:
            return [Problem("TXT-3", "model.files", f"{', '.join(sorted(set(bad)))}: not the listed file readable by "
                            "other users", fix)]
        return []


def model_files_sha256(files: list[dict]) -> str:
    """`sha256:` of a model's file set in the keeper's form: the sorted `[file name, sha256]` pairs (gatedtrain keeper
    state `_declared_files`, the form of a campaign's chain head) as canonical JSON."""
    return sha256_bytes(canonical_json(sorted([os.path.basename(str(f["path"])), f["sha256"]] for f in files)))


class UpdateLora(_JobStage):
    """The LoRA update method (design 5.7): the recipe's GRPO run with a LoRA adapter on the base (the round's chain
    head), as a GPU job after a smoke PASS of the same inputs. Inside the job, after the last step, the training script
    merges the adapter into the base weights (peft merge_and_unload, `train_grpo.py` `save_lora_outputs`; the formula
    is `lora_merge.merge_lora`) and writes the merged full weights to `merged/` and the adapter to `adapter/`. The
    candidate is the six deployable files of `merged/`, handed off by the backend: a full-weights directory the keeper
    copies and hashes as any other model (design 5.3, I1). The adapter, the cuts and the optimizer state stay in the
    job output for audit and are never listed. The model reference records the LoRA settings (`lora`) and
    `update = {method: "lora", params_hash: sha256 of the canonical JSON of `lora`, base_files_sha256: the base's
    file set in the keeper's form (`model_files_sha256`)}`.

    The param `profile` is `lora_full` (default) or `lora_smoke` (job.py PROFILES; the same steps as the recipe's full
    and smoke profiles). The base comes only from the `base` input, never from a param. As for `gsm8k_train`, the
    optional `cuda_arch` sets the job's `TORCH_CUDA_ARCH_LIST`, and the smoke record's memory bound must still be one
    the owner's host file allows. Ran on one 24 GB GPU in a dry-run campaign (TRL GRPO with a PEFT model on
    colocated vLLM): the 10-step `lora_smoke` passed MM-38 and `lora_full` trained the round-1 candidate the keeper
    accepted."""

    name = "gsm8k_update_lora"
    inputs = {"base": SCHEMA_MODEL_REF, "train_set": SCHEMA_TRAIN_SET, "recipe": SCHEMA_RECIPE,
              "smoke": SCHEMA_SMOKE}
    outputs = {"model": SCHEMA_MODEL_REF}
    params = (_JobStage.params - {"memory_limit_gb"}) | {"profile"}     # as Train: the memory bound is the smoke's
    trains = True
    PROFILE = "lora_full"
    RULE = "TXT-3"

    def _profile(self, ctx: StageContext) -> str:
        profile = ctx.params.get("profile", self.PROFILE)
        if not (isinstance(profile, str) and profile in job_mod.LORA_PROFILES):
            raise _refuse("TXT-4", "params.profile", f"profile {profile!r} is not a LoRA profile",
                          f"leave profile out (default {self.PROFILE}) or set it to one of "
                          f"{', '.join(job_mod.LORA_PROFILES)}")
        return profile

    @staticmethod
    def _lora(profile: str, seed: Any) -> dict:
        spec = job_mod.PROFILES[profile]
        lora = spec["lora"]
        return {"profile": profile, "script_profile": spec["script_profile"],
                "steps": PROFILE_STEPS[spec["script_profile"]], "seed": seed, "rank": lora["rank"],
                "alpha": lora["alpha"], "targets": list(lora["targets"]), "learning_rate": lora["learning_rate"]}

    @staticmethod
    def _update(lora: dict, base: dict) -> dict:
        return {"method": "lora", "params_hash": sha256_bytes(canonical_json(lora)),
                "base_files_sha256": model_files_sha256(base["files"])}

    def plan(self, ctx: StageContext) -> Proposal:
        profile = self._profile(ctx)
        self._smoke_passed(ctx, profile)
        p = self._params(ctx)
        self._base(ctx, hashes=False)
        recipe, ts = self._recipe(ctx)
        lora = self._lora(profile, recipe["seed"])
        return Proposal(self.name, f"LoRA-train ({profile}: rank {lora['rank']}, alpha {lora['alpha']}, "
                        f"{len(lora['targets'])} target module kinds, learning rate {lora['learning_rate']:g}) "
                        f"{lora['steps']} GRPO steps on {ts['n']} rows in {p['image']}; the candidate is the adapter "
                        "merged into the base's full weights", {}, self._estimate(profile))

    def run(self, ctx: StageContext, decision: dict) -> dict[str, ArtifactRef]:
        profile = self._profile(ctx)
        self._smoke_passed(ctx, profile)
        backend, job_id = self._run_job(ctx, profile)
        paths = {f["path"] for f in backend.artifacts(job_id)["files"]}
        cut = [f"{LORA_MERGED_DIR}/{n}" for n in DEPLOYABLE]
        missing = [n for n, path in zip(DEPLOYABLE, cut) if path not in paths]
        if missing:
            raise _refuse("TXT-3", f"update_lora.{LORA_MERGED_DIR}", f"the merged directory {LORA_MERGED_DIR}/ of job "
                          f"{job_id} lacks {', '.join(missing)}",
                          "fix the training script's LoRA save (save_lora_outputs) and run the stage again")
        files = backend.hand_off(job_id, cut)
        recipe, base = _read(ctx, "recipe", "TXT-5"), _read(ctx, "base", "TXT-2")
        lora = self._lora(profile, recipe["seed"])
        model = {**_meta(SCHEMA_MODEL_REF), "generator": GENERATOR, "label": "candidate", "job_id": job_id,
                 "profile": profile, "lora": lora, "update": self._update(lora, base), "files": files}
        return {"model": ctx.project.write_artifact(ctx.stage or self.name, "model", model, SCHEMA_MODEL_REF)}

    def check(self, ctx: StageContext, outputs: dict[str, ArtifactRef]) -> list[Problem]:
        fix = "rerun gsm8k_update_lora"
        m = ctx.project.read_artifact(outputs["model"])
        if m.get("generator") != GENERATOR or m.get("label") != "candidate":
            return [Problem("TXT-3", "model", f"the model is not a {GENERATOR} candidate", fix)]
        try:
            d = _model_files(m, "model", "TXT-3", fix)
        except Refused as exc:
            return list(exc.problems)
        if d.name != LORA_MERGED_DIR:
            return [Problem("TXT-3", "model.files", f"the files are not the job's merged full weights "
                            f"({LORA_MERGED_DIR}/)", fix)]
        profile = m.get("profile")
        if profile not in job_mod.LORA_PROFILES:
            return [Problem("TXT-3", "model.profile", f"profile {profile!r} is not a LoRA profile", fix)]
        try:
            recipe, base = _read(ctx, "recipe", "TXT-5"), _read(ctx, "base", "TXT-2")
        except Refused as exc:
            return list(exc.problems)
        lora = self._lora(profile, recipe.get("seed"))
        if m.get("lora") != lora:
            return [Problem("TXT-3", "model.lora", "the LoRA settings are not the profile's and the recipe's", fix)]
        try:
            update = self._update(lora, base)
        except (KeyError, TypeError):
            update = None
        if update is None or m.get("update") != update:
            return [Problem("TXT-3", "model.update", "the update record is not the LoRA settings' hash and the "
                            "base's file set", fix)]
        bad = _changed_files(m) + [Path(f["path"]).name for f in m["files"] if os.path.exists(f["path"])
                                   and not os.lstat(f["path"]).st_mode & stat.S_IROTH]
        if bad:
            return [Problem("TXT-3", "model.files", f"{', '.join(sorted(set(bad)))}: not the listed file readable by "
                            "other users", fix)]
        return []


# ---------------------------------------------------------------------------------------------------------------------
# Dev split and dev-set error analysis (TXT-6)
# ---------------------------------------------------------------------------------------------------------------------

def _rows_ok(rows: Any) -> bool:
    return isinstance(rows, list) and bool(rows) and all(isinstance(r, dict) and isinstance(r.get("input"), str)
                                                         and label_ok(r.get("label")) for r in rows)


def _input_sha256(text: str) -> str:
    """The input hash of the intake (`sealed_eval.dedup`): sha256 of the canonical JSON of the input."""
    return sha256_bytes(canonical_json(text))


def split_dev(rows: list[dict], digest: str) -> tuple[list[dict], list[dict]]:
    """(dev rows, rest rows) of the released training rows. The distinct inputs are ordered as the intake orders rows
    for sealing (`sealed_eval.split_data`: sha256 of `<digest>:<input sha256>`, `digest` the intake data's
    `sha256:`), and the first min(20 %, 500) of them, rounded down, are the dev rows `{input, label}` in that order.
    The rest keeps the released order and every copy of an input outside the dev rows, none of a dev input."""
    first: dict[str, dict] = {}
    for r in rows:
        first.setdefault(_input_sha256(r["input"]), r)
    n_dev = min(len(first) * DEV_PERCENT // 100, DEV_CAP)
    order = sorted(first, key=lambda h: hashlib.sha256(f"{digest}:{h}".encode()).hexdigest())
    dev_ids = set(order[:n_dev])
    dev = [{"input": first[h]["input"], "label": first[h]["label"]} for h in order[:n_dev]]
    rest = [{"input": r["input"], "label": r["label"]} for r in rows if _input_sha256(r["input"]) not in dev_ids]
    return dev, rest


class SplitDev:
    """The dev set for error analysis: min(20 %, 500) of the released training rows (the train part, which holds no
    sealed row), chosen in the intake's hash order (`split_dev`), and the training rows without them (`train_rest`,
    a train part the later stages train on). The dev rows are for error analysis only and never in `train_rest`."""

    name = "gsm8k_split_dev"
    version = "0.1"
    inputs = {"train_part": SCHEMA_TRAIN_PART}
    outputs = {"dev_set": SCHEMA_DEV_SET, "train_rest": SCHEMA_TRAIN_PART}
    needs: frozenset[str] = frozenset()
    params: frozenset[str] = frozenset()
    trains = False

    def _split(self, ctx: StageContext) -> tuple[dict, dict]:
        tp = _read(ctx, "train_part", "TXT-6")
        rows, digest = tp.get("rows"), tp.get("data_sha256")
        if not _rows_ok(rows):
            raise _refuse("TXT-6", "inputs.train_part.rows", "the training rows are missing, empty, malformed or "
                          "have labels that are not numbers", "rerun the stage that writes the train part")
        if not (isinstance(digest, str) and digest.startswith("sha256:")):
            raise _refuse("TXT-6", "inputs.train_part.data_sha256", "the train part names no intake data digest, "
                          "which keys the dev split's order", "rerun intake_seal")
        dev, rest = split_dev(rows, digest)
        if not dev or not rest:
            raise _refuse("TXT-6", "inputs.train_part.rows", f"{len(rows)} training rows are too few for a dev set "
                          f"of {DEV_PERCENT} % that leaves rows to train on",
                          "add labelled examples (at least 5 distinct training rows)")
        dev_rec = {**_meta(SCHEMA_DEV_SET), "n": len(dev), "percent": DEV_PERCENT, "cap": DEV_CAP,
                   "order": "sha256(<data_sha256>:<input sha256>)", "data_sha256": digest,
                   "train_part_sha256": ctx.inputs["train_part"].sha256, "use": "error analysis only", "rows": dev}
        rest_rec = {"schema": SCHEMA_TRAIN_PART, "schema_version": tp.get("schema_version"), "n": len(rest),
                    "n_duplicates_removed": tp.get("n_duplicates_removed"), "data_sha256": digest,
                    "n_dev_excluded": len(dev), "rows": rest}
        return dev_rec, rest_rec

    def plan(self, ctx: StageContext) -> Proposal:
        dev, rest = self._split(ctx)
        return Proposal(self.name, f"set {dev['n']} of {dev['n'] + rest['n']} training rows aside as the dev set for "
                        f"error analysis (never trained on); {rest['n']} rows remain for training", {},
                        {"gpu_hours": 0.0, "n_dev": dev["n"]})

    def run(self, ctx: StageContext, decision: dict) -> dict[str, ArtifactRef]:
        dev, rest = self._split(ctx)
        stage = ctx.stage or self.name
        return {"dev_set": ctx.project.write_artifact(stage, "dev_set", dev, SCHEMA_DEV_SET),
                "train_rest": ctx.project.write_artifact(stage, "train_rest", rest, SCHEMA_TRAIN_PART)}

    def check(self, ctx: StageContext, outputs: dict[str, ArtifactRef]) -> list[Problem]:
        fix = "rerun gsm8k_split_dev"
        dev, rest = (ctx.project.read_artifact(outputs[k]) for k in ("dev_set", "train_rest"))
        try:
            want_dev, want_rest = self._split(ctx)
        except Refused as exc:
            return list(exc.problems)
        if dev != want_dev:
            return [Problem("TXT-6", "dev_set", "the dev set is not the split of the train part", fix)]
        if rest != want_rest:
            return [Problem("TXT-6", "train_rest", "the training rows are not the train part without the dev set",
                            fix)]
        if {r["input"] for r in dev["rows"]} & {r["input"] for r in rest["rows"]}:
            return [Problem("TXT-6", "train_rest", "a dev row is among the training rows", fix)]
        return []


def code_hash() -> str:
    """`sha256:` of the canonical JSON of the hashes of the files that make the failure report: the batch generator,
    the scorer, the grouping and the target selection."""
    return sha256_bytes(canonical_json({n: _sha256_path(job_mod.PACKAGE_DIR / n) for n in CODE_FILES}))


def failure_analysis(dev_rows: list[dict], predictions: list[dict]) -> dict:
    """The derived part of the failure report: each dev row scored by the pack's scorer (`answer.score`) on its
    prediction (`predictions[i]` for dev row i), then grouped and the targets selected (`weakness.select_targets`)."""
    rows = [{"item": {"input": r["input"], "label": r["label"]}, "correct": score(p["prediction"], r["label"]) == 1.0}
            for r, p in zip(dev_rows, predictions, strict=True)]
    sel = select_targets(rows, min_support=MIN_SUPPORT, k=TARGETS_K, seed=DEV_SEED)
    n_errors = sum(1 for r in rows if not r["correct"])
    return {"signal": sel["signal"], "groups": sel["groups"], "targets": sel["targets"], "n_dev": len(rows),
            "n_errors": n_errors, "accuracy": round((len(rows) - n_errors) / len(rows), 6) if rows else 0.0}


class FindWeaknesses(_JobStage):
    """The dev-set error analysis (`signal` dev-errors): the pack's batch generator on the model `base` (the chain
    head) over the dev set, one seed (`DEV_SEED`, the first of the round's seeds) with the round's sampler
    (ROUND_SAMPLER: ROUND_DECODING, sampled, which the generator runs with vLLM's default batching and the seed passed
    with each request), as one GPU job of the project's backend (the owner's rootless Docker, no network, job.py
    `generate_job`). A campaign round stage: a pipeline that deploys another decoding gets its dev answers under the
    round decoding all the same. The predictions are scored on
    the host by the pack's scorer and grouped (`groups.group_keys`); the targets are the weakest groups
    (`weakness.select_targets`, `min_support` 20, `k` 2). A rerun on another GPU or vLLM build may still differ, so
    the report records the job and the hash of its predictions file, and `check` recomputes the report from that
    file. The report holds the group table, the targets, counts, the seed and sampler, and the hashes of its inputs
    and code, and the decoding mode: no item text and no model output. The optional `cuda_arch` sets the job's
    `TORCH_CUDA_ARCH_LIST`, as for the training stages."""

    name = "gsm8k_find_weaknesses"
    inputs = {"base": SCHEMA_MODEL_REF, "dev_set": SCHEMA_DEV_SET}
    outputs = {"failure_report": SCHEMA_FAILURE_REPORT}
    params = _JobStage.params - {"memory_limit_gb"}          # a generation job: the smoke memory bound does not apply
    trains = False
    gpu_hours_est = DEV_GPU_HOURS
    RULE = "TXT-6"

    def _dev(self, ctx: StageContext) -> list[dict]:
        dev = _read(ctx, "dev_set", "TXT-6")
        rows = dev.get("rows")
        if not (_rows_ok(rows) and dev.get("n") == len(rows)):
            raise _refuse("TXT-6", "inputs.dev_set.rows", "the dev rows are missing, empty or malformed",
                          "rerun gsm8k_split_dev")
        return rows

    def _estimate(self) -> dict:
        return {"gpu_hours": self.gpu_hours_est}

    def plan(self, ctx: StageContext) -> Proposal:
        p = self._params(ctx)
        self._base(ctx, hashes=False)
        n = len(self._dev(ctx))
        return Proposal(self.name, f"generate answers to the {n} dev rows with the model under test in {p['image']} "
                        f"({decoding_text(ROUND_SAMPLER, [DEV_SEED])}, the round's sampler), score them and name "
                        "the weakest groups", {},
                        self._estimate())

    def run(self, ctx: StageContext, decision: dict) -> dict[str, ArtifactRef]:
        p = self._params(ctx)
        model_dir = self._base(ctx, hashes=True)
        dev = self._dev(ctx)
        backend = _backend(ctx, self.name)
        digest = ctx.inputs["dev_set"].sha256.removeprefix("sha256:")[:12]
        inputs = backend.new_output_dir(f"{DEV_INPUTS_DIR}-{digest}")
        _write_bytes(inputs / "items.jsonl", b"".join(canonical_json({"item_id": i, "input": r["input"]}) + b"\n"
                                                      for i, r in enumerate(dev)))
        _write_bytes(inputs / "sampler.json", canonical_json(sampler_doc(dict(ROUND_SAMPLER), [DEV_SEED])))
        _write_bytes(inputs / "generate_vllm.py", job_mod.GENERATE_SCRIPT.read_bytes())
        j = job_mod.generate_job(image=p["image"], python_dir=p["python_dir"], inputs_dir=inputs, model_dir=model_dir,
                                 seed=DEV_SEED, gpu_hours_est=self.gpu_hours_est, time_limit_s=DEV_TIME_LIMIT_S,
                                 runtime_dir=p["runtime_dir"], cuda_arch=p.get("cuda_arch"))
        j = dataclasses.replace(j, output_dir=str(backend.new_output_dir(j.label, key=j.key())))
        job_id = backend.submit(j)
        status = backend.wait(job_id, poll_s=JOB_POLL_S)
        if status.state != "succeeded":
            raise _refuse("TXT-6", "find_weaknesses.job", f"the dev generation job {job_id} ended {status.state}"
                          + (f" ({status.reason})" if status.reason else ""),
                          "read `gatedtrain project job logs`, fix the cause and run the stage again")
        sha, predictions = self._predictions(backend, job_id, len(dev))
        report = {**_meta(SCHEMA_FAILURE_REPORT), **failure_analysis(dev, predictions), "seed": DEV_SEED,
                  "decoding": ROUND_DECODING, "sampler": dict(ROUND_SAMPLER), "min_support": MIN_SUPPORT,
                  "k": TARGETS_K, "code_hash": code_hash(),
                  "base_sha256": ctx.inputs["base"].sha256, "dev_set_sha256": ctx.inputs["dev_set"].sha256,
                  "job_id": job_id, "predictions_sha256": sha}
        return {"failure_report": ctx.project.write_artifact(ctx.stage or self.name, "failure_report", report,
                                                             SCHEMA_FAILURE_REPORT)}

    @staticmethod
    def _predictions(backend: Any, job_id: str, n: int) -> tuple[str, list[dict]]:
        """(sha256 of predictions.jsonl, its predictions in dev order) of the succeeded job, the file checked against
        the backend's listing before and after it is read (`batch.read_predictions`: canonical lines, one per item)."""
        arts = backend.artifacts(job_id)
        listed = {f["path"]: f["sha256"] for f in arts["files"]}
        if set(listed) != {PREDICTIONS}:
            raise _refuse("TXT-6", "find_weaknesses.predictions", f"the job {job_id} wrote {len(listed)} files, "
                          f"not only {PREDICTIONS}", "rerun the stage with the pack's generate_vllm.py")
        top = Path(arts["output_dir"])
        predictions = read_predictions(top, n, [DEV_SEED])
        if _sha256_path(top / PREDICTIONS, follow=False) != listed[PREDICTIONS]:
            raise _refuse("TXT-6", "find_weaknesses.predictions", f"{PREDICTIONS} changed after the job ended",
                          "rerun the stage")
        return listed[PREDICTIONS], predictions

    def check(self, ctx: StageContext, outputs: dict[str, ArtifactRef]) -> list[Problem]:
        fix = "rerun gsm8k_find_weaknesses"
        r = ctx.project.read_artifact(outputs["failure_report"])

        def bad(field_: str, message: str) -> list[Problem]:
            return [Problem("TXT-6", f"failure_report.{field_}", message, fix)]
        fixed = {"schema": SCHEMA_FAILURE_REPORT, "schema_version": SCHEMA_VERSION, "seed": DEV_SEED,
                 "decoding": ROUND_DECODING, "sampler": ROUND_SAMPLER, "min_support": MIN_SUPPORT, "k": TARGETS_K,
                 "code_hash": code_hash(),
                 "base_sha256": ctx.inputs["base"].sha256, "dev_set_sha256": ctx.inputs["dev_set"].sha256}
        if not isinstance(r, dict):
            return bad("schema", "the report is not an object")
        for key, want in fixed.items():
            if r.get(key) != want:
                return bad(key, f"{key} is not this stage's (its inputs, seed, decoding, sampler or code)")
        if ctx.backend is None:
            return bad("job_id", "the job backend is needed to re-read the predictions")
        try:
            dev = self._dev(ctx)
            sha, predictions = self._predictions(ctx.backend, r.get("job_id"), len(dev))
        except (Refused, KeyError, TypeError, ValueError, OSError):
            return bad("job_id", "the report's job has no readable predictions for this dev set")
        if sha != r.get("predictions_sha256"):
            return bad("predictions_sha256", "the predictions file is not the one the report was made from")
        derived = failure_analysis(dev, predictions)
        changed = sorted(k for k, v in derived.items() if r.get(k) != v)
        if changed:
            return bad(changed[0], f"{', '.join(changed)} differ from the predictions' analysis")
        extra = sorted(set(r) - set(fixed) - set(derived) - {"job_id", "predictions_sha256"})
        if extra:
            return bad(extra[0], f"the report holds fields it does not define: {', '.join(extra)}")
        return []


# ---------------------------------------------------------------------------------------------------------------------
# Targeted training set (design 5.8, step 6)
# ---------------------------------------------------------------------------------------------------------------------

def _rank(seed: int, pool: str, row: dict) -> str:
    """The sampling key of a row: sha256 of `<seed>:<pool>:<input sha256>`, independent of the input order."""
    return hashlib.sha256(f"{seed}:{pool}:{_input_sha256(row['input'])}".encode()).hexdigest()


def _share_ok(v: Any, top: Fraction, *, positive: bool) -> bool:
    return (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
            and (v > 0 if positive else v >= 0) and Fraction(str(v)) <= top)


def mix_sizes(n_target: int, n_other: int, replay_target: list[bool], target: Fraction, replay: Fraction,
              cap: int | None) -> tuple[int, int, int]:
    """(target, other, replay) row counts of the largest mix that duplicates no row. `target` and `replay` are caps:
    replay rows are `floor(replay * total)` (fewer when the pool is smaller; `replay_target[i]` tells whether the
    i-th replay row in sampling order is a target row, and those count toward the target cap); target rows from
    `train_rest` are as many as the pools give, at most `floor(target * total)` minus the replay target rows; the
    other rows fill the rest from their pool. Scarce target rows give a share below the cap, never a repeated row."""
    n_replay = len(replay_target)
    top = n_target + n_other + n_replay
    for total in range(min(top, cap) if cap else top, 0, -1):
        c = min(n_replay, math.floor(replay * total))
        room = math.floor(target * total) - sum(replay_target[:c])
        while room < 0 and c:                       # not reachable with replay <= 0.1 < target; kept for safety
            c -= 1
            room = math.floor(target * total) - sum(replay_target[:c])
        a = min(n_target, room)
        b = total - a - c
        if a >= 0 and 0 <= b <= n_other and total > 0:
            return a, b, c
    return 0, 0, 0


class BuildTargetedTrainSet:
    """The round's training mix (design 5.8 step 6): rows of `train_rest` (the training rows without the dev set) in
    the groups the failure report targets, up to `target_share` of the mix (a CAP: default 0.4, at most 0.5; fewer
    target rows give a lower share, recorded in `mix`); the rest from the other training rows; and up to
    `replay_share` (a cap, default and at most 0.1) released rows of the regression file (`replay`; the input is
    always wired, an empty record means none). A row is a target row when it belongs to any target group (the groups
    of different dimensions overlap); shares are shares of rows, and replay rows in a target group count toward the
    target cap. [call] No row is repeated (spec 5.8 step 6 says "repeated"; a repeated row is the same example
    twice, so this stage samples up to the cap without replacement), no label is new and no row is generated. The
    stage refuses only when the rows available under the caps are fewer than `min_rows` (default 2,690). Sampling is
    by sha256 of the seed and the input, so the same inputs and seed give the same file. The output has the
    `gsm8k_build_train_set` shape (`{question, answer}` rows) plus a `mix` record of the counts and shares."""

    name = "gsm8k_build_targeted_train_set"
    version = "0.1"
    inputs = {"train_rest": SCHEMA_TRAIN_PART, "failure_report": SCHEMA_FAILURE_REPORT, "replay": SCHEMA_REPLAY}
    outputs = {"train_set": SCHEMA_TRAIN_SET}
    needs: frozenset[str] = frozenset()
    params = frozenset({"target_share", "replay_share", "seed", "size", "min_rows"})
    trains = False

    def _params(self, ctx: StageContext) -> dict:
        p = ctx.params
        t, r = p.get("target_share", float(TARGET_SHARE)), p.get("replay_share", float(REPLAY_SHARE))
        if not _share_ok(t, MAX_TARGET_SHARE, positive=True):
            raise _refuse("TXT-7", "params.target_share", f"target_share {t!r} is not a number above 0 and at most "
                          f"{float(MAX_TARGET_SHARE)}", f"set target_share between 0 (exclusive) and "
                          f"{float(MAX_TARGET_SHARE)} (default {float(TARGET_SHARE)})")
        if not _share_ok(r, REPLAY_SHARE, positive=False):
            raise _refuse("TXT-7", "params.replay_share", f"replay_share {r!r} is not a number from 0 to "
                          f"{float(REPLAY_SHARE)}", f"set replay_share between 0 and {float(REPLAY_SHARE)} "
                          f"(default {float(REPLAY_SHARE)})")
        out: dict[str, Any] = {"target_share": Fraction(str(t)), "replay_share": Fraction(str(r))}
        for key, default, low, fix in (("seed", 0, 0, "set seed to a non-negative integer"),
                                       ("size", None, 1, "set size to a positive integer or leave it out"),
                                       ("min_rows", MIN_TRAIN_ROWS, 1, "set min_rows to a positive integer")):
            v = p.get(key, default)
            if v is None and key == "size":
                out[key] = None
            elif isinstance(v, int) and not isinstance(v, bool) and low <= v < 2**63:
                out[key] = v
            else:
                raise _refuse("TXT-7", f"params.{key}", f"{key} {v!r} is not an integer of at least {low}", fix)
        return out

    @staticmethod
    def _pool(rec: Any, field_: str, *, empty: bool, fix: str) -> list[dict]:
        rows = rec.get("rows") if isinstance(rec, dict) else None
        if not (isinstance(rows, list) and (rows or empty) and all(
                isinstance(r, dict) and isinstance(r.get("input"), str) and label_ok(r.get("label")) for r in rows)):
            raise _refuse("TXT-7", f"inputs.{field_}.rows", "the rows are missing, empty, malformed or have labels "
                          "that are not numbers", fix)
        seen, out = set(), []
        for r in rows:
            h = _input_sha256(r["input"])
            if h not in seen:
                seen.add(h)
                out.append({"input": r["input"], "label": r["label"]})
        return out

    def _build(self, ctx: StageContext) -> dict:
        p = self._params(ctx)
        rest = self._pool(_read(ctx, "train_rest", "TXT-7"), "train_rest", empty=False, fix="rerun gsm8k_split_dev")
        rep_all = self._pool(_read(ctx, "replay", "TXT-7"), "replay", empty=True,
                             fix="rerun the stage that writes the replay rows")
        report = _read(ctx, "failure_report", "TXT-7")
        targets = report.get("targets")
        if not (isinstance(targets, list) and targets and all(isinstance(t, str) and t for t in targets)):
            raise _refuse("TXT-7", "inputs.failure_report.targets", "the failure report names no target group",
                          "rerun gsm8k_find_weaknesses on a dev set with groups below the dev mean, or build the "
                          "round without targeting")
        want = set(targets)
        tgt = [r for r in rest if any(f"{d}={v}" in want for d, v in group_keys(r).items())]
        if not tgt:
            raise _refuse("TXT-7", "inputs.train_rest.rows", f"none of the {len(rest)} training rows is in one of "
                          f"the {len(targets)} target groups", "check that the failure report was made for this "
                          "task's groups, or build the round without targeting")
        tgt_ids = {_input_sha256(r["input"]) for r in tgt}
        oth = [r for r in rest if _input_sha256(r["input"]) not in tgt_ids]
        rest_ids = {_input_sha256(r["input"]) for r in rest}
        seed = p["seed"]
        rep = sorted((r for r in rep_all if _input_sha256(r["input"]) not in rest_ids),
                     key=lambda r: _rank(seed, "replay", r))
        rep_t = [any(f"{d}={v}" in want for d, v in group_keys(r).items()) for r in rep]
        a, b, c = mix_sizes(len(tgt), len(oth), rep_t, p["target_share"], p["replay_share"], p["size"])
        if a + b + c < p["min_rows"]:
            raise _refuse("TXT-7", "params.min_rows", f"only {a + b + c} rows are available without a repeated row "
                          f"({len(tgt)} target, {len(oth)} other, {len(rep)} replay rows in the pools; target cap "
                          f"{float(p['target_share'])}, replay cap {float(p['replay_share'])}), fewer than min_rows "
                          f"{p['min_rows']}", "add training rows, raise target_share (at most 0.5), or lower "
                          "min_rows (or size); rows are never repeated to reach a count")
        picked = [r for pool, rows, n in (("target", tgt, a), ("other", oth, b))
                  for r in sorted(rows, key=lambda r: _rank(seed, pool, r))[:n]] + rep[:c]
        picked.sort(key=lambda r: _rank(seed, "order", r))
        out = [{"question": r["input"], "answer": normalise(r["label"])} for r in picked]
        mix = {"seed": seed, "targets": list(targets), "target_share_asked": float(p["target_share"]),
               "replay_share_asked": float(p["replay_share"]), "size_cap": p["size"], "min_rows": p["min_rows"],
               "n_train_rest": len(rest), "n_target_available": len(tgt), "n_other_available": len(oth),
               "n_replay_available": len(rep), "n_replay_dropped": len(rep_all) - len(rep),
               "n_target": a + sum(rep_t[:c]), "n_replay_target": sum(rep_t[:c]), "n_other": b, "n_replay": c,
               "target_share": round((a + sum(rep_t[:c])) / len(out), 6), "replay_share": round(c / len(out), 6),
               "train_rest_sha256": ctx.inputs["train_rest"].sha256,
               "failure_report_sha256": ctx.inputs["failure_report"].sha256,
               "replay_sha256": ctx.inputs["replay"].sha256}
        return {**_meta(SCHEMA_TRAIN_SET), "n": len(out), "train_jsonl_sha256": _sha256_bytes(train_jsonl(out)),
                "rows": out, "mix": mix}

    def plan(self, ctx: StageContext) -> Proposal:
        t = self._build(ctx)
        m = t["mix"]
        return Proposal(self.name, f"mix {t['n']} training rows: {m['n_target']} in the target groups "
                        f"({m['target_share']:.1%}), {m['n_other']} others, {m['n_replay']} replay rows", {},
                        {"gpu_hours": 0.0, "n": t["n"]})

    def run(self, ctx: StageContext, decision: dict) -> dict[str, ArtifactRef]:
        return {"train_set": ctx.project.write_artifact(ctx.stage or self.name, "train_set", self._build(ctx),
                                                        SCHEMA_TRAIN_SET)}

    def check(self, ctx: StageContext, outputs: dict[str, ArtifactRef]) -> list[Problem]:
        try:
            want = self._build(ctx)
        except Refused as exc:
            return list(exc.problems)
        if ctx.project.read_artifact(outputs["train_set"]) != want:
            return [Problem("TXT-7", "train_set", "the training set is not the mix of this stage's inputs and "
                            "parameters", "rerun gsm8k_build_targeted_train_set")]
        return []


class EmptyReplay:
    """The round's replay record with no rows (design 5.6, 5.8 step 6), for `gsm8k_build_targeted_train_set`, whose
    `replay` input is always wired. This release does not wire regression replay: the keeper gives only counts of a regression
    set's released rows, not the rows, so the round pipeline feeds this empty record. A replay stage with the same
    output schema takes its place in the pipeline when replay is wired."""

    name = "gsm8k_empty_replay"
    version = "0.1"
    inputs: dict[str, str] = {}
    outputs = {"replay": SCHEMA_REPLAY}
    needs: frozenset[str] = frozenset()
    params: frozenset[str] = frozenset()
    trains = False

    @staticmethod
    def _record() -> dict:
        return {**_meta(SCHEMA_REPLAY), "n": 0, "rows": []}

    def plan(self, ctx: StageContext) -> Proposal:
        return Proposal(self.name, "no replay rows: replay from the regression sets is not wired in this release", {},
                        {"gpu_hours": 0.0})

    def run(self, ctx: StageContext, decision: dict) -> dict[str, ArtifactRef]:
        return {"replay": ctx.project.write_artifact(ctx.stage or self.name, "replay", self._record(), SCHEMA_REPLAY)}

    def check(self, ctx: StageContext, outputs: dict[str, ArtifactRef]) -> list[Problem]:
        if ctx.project.read_artifact(outputs["replay"]) != self._record():
            return [Problem("TXT-7", "replay", "the replay record is not the empty record", "rerun gsm8k_empty_replay")]
        return []
