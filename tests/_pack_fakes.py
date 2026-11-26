"""Fake container work for the pack's tests: what the training job and the keeper's inference container write.

- `play_training` plays `train_grpo.py` in a job's container: it writes `samples.jsonl` through the script's own
  `GSM8KReward._log`, `memory.jsonl` with the memory callback's keys, and `checkpoint-<N>/` directories whose files
  come out 0600, then (with `chmod`) applies the script's own `chmod_checkpoint`. A model file holds
  `<profile> step <N> <name>`, so the full run's `model.safetensors` starts with `full step`.
- `play_lora_training` plays `train_grpo.py` with the LoRA flags: the same logs, adapter-only cuts, and the script's
  own `save_lora_outputs` on a fake trainer (`adapter/` for audit, `merged/` full weights).
- `play_inference` plays `generate_vllm.py` in the keeper's inference container: one canonical prediction line per
  seed and item in `/out/predictions.jsonl`, "The answer is <label>" for a model whose `model.safetensors` starts
  with `full step` (the candidate) and "The answer is 0" for any other model (the base). The labels come from an
  intake data file (`{"input", "label"}` lines) keyed by input, since the container's items carry inputs only.
- `play_generator` runs the container's own `generate_vllm.py` instead, with `oracle_vllm` as its `vllm`: answers by
  the model's lineage (`model_generation`, the `gen N` mark `play_lora_training(lineage=True)` writes) and the item's
  kind (math prompt or the multiple-choice letter prompt), for the campaign end to end.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace

from gatedtrain_pack_text_gsm8k import job

SIX = ("config.json", "generation_config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
       "chat_template.jinja")
CANDIDATE_MARK = b"full step"
# The files of Qwen/Qwen3-0.6B at the pinned commit c1899de: no chat_template.jinja, the template is the string field
# `chat_template` of tokenizer_config.json.
HF_FILES = ("config.json", "generation_config.json", "LICENSE", "merges.txt", "model.safetensors",
            "tokenizer_config.json", "tokenizer.json", "vocab.json")
HF_TEMPLATE = ("{%- for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n"
               "{%- endfor %}{%- if add_generation_prompt %}<|im_start|>assistant\n{%- if enable_thinking is defined "
               "and enable_thinking is false %}<think>\n\n</think>\n\n{%- endif %}{%- endif %} — café")


def write_hf_hub(hub: Path, template=HF_TEMPLATE) -> None:
    """A model directory in the layout of the real hub download (HF_FILES): `tokenizer_config.json` carries
    `chat_template` (left out when `template` is None), a Qwen3 `config.json`, the other files placeholders."""
    hub.mkdir(parents=True, exist_ok=True)
    for name in HF_FILES:
        (hub / name).write_text(f"hub {name}\n")
    (hub / "config.json").write_text(json.dumps({"architectures": ["Qwen3ForCausalLM"]}))
    tok = {"tokenizer_class": "Qwen2Tokenizer", "model_max_length": 131072}
    if template is not None:
        tok["chat_template"] = template
    (hub / "tokenizer_config.json").write_text(json.dumps(tok, ensure_ascii=False, indent=2), encoding="utf-8")


def load_script():
    """The pack's train_grpo.py by path (its module level imports the standard library only)."""
    spec_ = importlib.util.spec_from_file_location("pack_train_grpo_for_fakes", job.TRAIN_SCRIPT)
    mod = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(mod)
    return mod


SCRIPT = load_script()


def play_training(run_spec, host_path, *, rewards=(1.0, 0.0) * 4, texts=None, peak_gb=19.8, chmod=True) -> int:
    """The files `train_grpo.py --profile <smoke|full>` writes at the top of /out (module docstring)."""
    argv = list(run_spec.argv)
    profile = argv[argv.index("--profile") + 1]
    out = host_path("/out")
    assert host_path("/inputs/base-model/model.safetensors").is_file()
    steps, save = (10, 5) if profile == "smoke" else (100, 25)
    reward = SCRIPT.GSM8KReward(out / "samples.jsonl", 8)
    for step in range(steps):
        rows = [r for r in range(2) for _ in range(8)]
        step_texts = texts or [f"step {step} row {r} completion {i}" for r in range(2) for i in range(8)]
        reward._log(rows=rows, rewards=list(rewards) * 2, state=SimpleNamespace(global_step=step, epoch=0.0),
                    texts=step_texts)
        with open(out / "memory.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"step": step + 1, "utc": "2026-11-23T00:00:00Z", "seconds": 40.0,
                                "device_used_gb_at_step_end": 12.0, "torch_max_allocated_gb": 10.0,
                                "torch_max_reserved_gb": peak_gb if step == 3 else 11.0}) + "\n")
        if (step + 1) % save == 0:
            cut = out / f"checkpoint-{step + 1}"
            os.mkdir(cut, 0o700)
            for name in SIX + ("optimizer.pt", "trainer_state.json"):
                fd = os.open(cut / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                os.write(fd, f"{profile} step {step + 1} {name}\n".encode())
                os.close(fd)
            os.chmod(cut, 0o700)
            if chmod:
                SCRIPT.chmod_checkpoint(cut)
    print("trained", profile)
    return 0


ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "README.md")   # PeftModel.save_pretrained
MERGED_MODEL_FILES = ("config.json", "generation_config.json", "model.safetensors")  # PreTrainedModel.save_pretrained
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")  # tokenizer.save_pretrained


def _write_0600(path: Path, text: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.write(fd, text.encode())
    os.close(fd)


class FakeSaver:
    """A stand-in for a transformers / peft object whose `save_pretrained(directory)` writes `files` (mode 0600, as
    a umask 077 process would) holding `<mark> <name>`."""

    def __init__(self, files, mark):
        self.files, self.mark = files, mark

    def save_pretrained(self, directory):
        os.makedirs(directory, exist_ok=True)
        for name in self.files:
            _write_0600(Path(directory) / name, f"{self.mark} {name}\n")


class FakePeftModel(FakeSaver):
    """A PeftModel stand-in: `save_pretrained` writes the adapter files, `merge_and_unload` returns the merged base
    model (which `save_pretrained` writes as full weights)."""

    def __init__(self, mark):
        super().__init__(ADAPTER_FILES, f"{mark} adapter")
        self.merged_mark = f"{mark} merged"

    def merge_and_unload(self):
        return FakeSaver(MERGED_MODEL_FILES, self.merged_mark)


def fake_lora_trainer(mark: str):
    """What `train_grpo.save_lora_outputs` reads of a GRPOTrainer: `accelerator.unwrap_model`, `model` (a PeftModel)
    and `processing_class` (the tokenizer)."""
    return SimpleNamespace(accelerator=SimpleNamespace(unwrap_model=lambda m: m), model=FakePeftModel(mark),
                           processing_class=FakeSaver(TOKENIZER_FILES, f"{mark} tokenizer"))


_GENERATION = re.compile(rb"\bgen ([0-9]+)\b")


def model_generation(model_dir: Path) -> int:
    """The lineage of a fake model: N when its `model.safetensors` holds `gen N` (a LoRA run played with
    `lineage=True` on a base of generation N-1), else 0 (a start model)."""
    found = _GENERATION.search((Path(model_dir) / "model.safetensors").read_bytes())
    return int(found.group(1)) if found else 0


def play_lora_training(run_spec, host_path, *, rewards=(1.0, 0.0) * 4, texts=None, peak_gb=19.8, chmod=True,
                       lineage=False) -> int:
    """`train_grpo.py --profile <smoke|full> --lora-rank ...`: the samples and memory logs of `play_training`, cuts
    that hold the adapter and the training state but no full weights (TRL saves a PEFT model's adapter only), then the
    script's own `save_lora_outputs` on a fake trainer: `adapter/` and `merged/`, whose full-weight files hold
    `<profile> step <N> merged <name>` (so a merged full run starts with CANDIDATE_MARK). With `lineage`, the mark
    also names the model's generation, one more than the base's (`<profile> step <N> gen <G> merged <name>`), so
    each round of a campaign makes other bytes and the oracle (`oracle_vllm`) knows which model it runs."""
    argv = list(run_spec.argv)
    profile = argv[argv.index("--profile") + 1]
    assert "--lora-rank" in argv, argv
    out = host_path("/out")
    assert host_path("/inputs/base-model/model.safetensors").is_file()
    steps, save = (10, 5) if profile == "smoke" else (100, 25)
    mark = f"{profile} step {steps}"
    if lineage:
        mark += f" gen {model_generation(host_path('/inputs/base-model')) + 1}"
    reward = SCRIPT.GSM8KReward(out / "samples.jsonl", 8)
    for step in range(steps):
        rows = [r for r in range(2) for _ in range(8)]
        step_texts = texts or [f"step {step} row {r} completion {i}" for r in range(2) for i in range(8)]
        reward._log(rows=rows, rewards=list(rewards) * 2, state=SimpleNamespace(global_step=step, epoch=0.0),
                    texts=step_texts)
        with open(out / "memory.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"step": step + 1, "utc": "2026-11-23T00:00:00Z", "seconds": 40.0,
                                "device_used_gb_at_step_end": 12.0, "torch_max_allocated_gb": 10.0,
                                "torch_max_reserved_gb": peak_gb if step == 3 else 11.0}) + "\n")
        if (step + 1) % save == 0:
            cut = out / f"checkpoint-{step + 1}"
            os.mkdir(cut, 0o700)
            for name in ADAPTER_FILES + TOKENIZER_FILES + ("optimizer.pt", "trainer_state.json"):
                _write_0600(cut / name, f"{profile} step {step + 1} {name}\n")
            if chmod:
                SCRIPT.chmod_checkpoint(cut)
    trainer = fake_lora_trainer(mark)
    if chmod:
        SCRIPT.save_lora_outputs(trainer, out)
    else:                                   # the files as a script without the chmod would leave them
        trainer.model.save_pretrained(out / SCRIPT.ADAPTER_DIR)
        merged = trainer.model.merge_and_unload()
        merged.save_pretrained(out / SCRIPT.MERGED_DIR)
        trainer.processing_class.save_pretrained(out / SCRIPT.MERGED_DIR)
    print("trained lora", profile)
    return 0


def labels_by_input(data: Path) -> dict:
    """`{input: label}` of an intake data file (split on "\\n" only)."""
    return {row["input"]: row["label"] for row in
            (json.loads(line) for line in data.read_text(encoding="utf-8").split("\n") if line)}


def play_inference(run_spec, host_path, labels: dict, sampler_log: Path | None = None) -> int:
    """The predictions `generate_vllm.py` writes (module docstring); exit 2 for a sampler that keeps thinking on. With
    `sampler_log`, the sampler document the keeper passed is appended to it as one JSON line."""
    argv = list(run_spec.argv)
    arg = lambda flag: host_path(argv[argv.index(flag) + 1])          # noqa: E731
    doc = json.loads(arg("--sampler").read_text(encoding="utf-8"))
    if sampler_log is not None:
        with open(sampler_log, "a", encoding="utf-8") as f:
            f.write(json.dumps(doc, sort_keys=True) + "\n")
    if doc["sampler"].get("enable_thinking") is not False:
        return 2
    items = [json.loads(line) for line in arg("--items").read_text(encoding="utf-8").split("\n") if line]
    candidate = (arg("--model") / "model.safetensors").read_bytes().startswith(CANDIDATE_MARK)
    lines = []
    for seed in doc["seeds"]:
        for item in items:
            answer = labels[item["input"]] if candidate else "0"
            lines.append(json.dumps({"item_id": item["item_id"], "prediction": f"The answer is {answer}",
                                     "seed": seed}, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                                    allow_nan=False))
    (arg("--out") / "predictions.jsonl").write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return 0


# The oracle: what a fake model of generation G answers (`oracle_vllm`). A math item (GSM8K prompt) is answered
# right when its label is below MATH_REACH[G] (generations past the table answer every label); a multiple-choice item
# (letter prompt) is answered right when the sha256 of its input, as an integer modulo 10, is below MC_REACH[G]. So
# model_0 (G 0) gets labels below 100 and about 7 in 10 choice items; round 1's candidate (G 1) labels below 1000 and
# about 8 in 10 (better on S, R holds); round 2's candidate (G 2) every label but about 3 in 10 (better on S than G 1,
# regresses on R). Answers are deterministic, so greedy decoding's control seed (AN-26) sees the same predictions;
# under sampled decoding only the wording differs by seed (SAMPLE_MARK).
# A wrong math answer is the label plus one; a wrong letter is the next letter; a right letter comes after prose that
# names another capital letter, so the scorer must take the `<answer>` tag over the prose.
MATH_REACH = (100, 1000)
MC_REACH = (7, 8, 3)
# The first words of a sampled answer (`oracle_vllm`): the seed in words before the answer, so that the scorers read
# the same number or letter whatever the seed.
SAMPLE_MARK = "Sample under seed {seed}. "
CHAT_USER, CHAT_ASSISTANT = "<|user|>", "<|assistant|>"


def _mc_bucket(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16) % 10


def oracle_answer(kind: str, text: str, label: str, generation: int) -> str:
    """The completion of a fake model of `generation` for an item `text` of `kind` ("math" or "mc")."""
    if kind == "math":
        right = generation >= len(MATH_REACH) or int(label) < MATH_REACH[generation]
        return f"Add the two numbers. The answer is {label if right else int(label) + 1}"
    right = _mc_bucket(text) < MC_REACH[min(generation, len(MC_REACH) - 1)]
    letter = label if right else "ABCD"[("ABCD".index(label) + 1) % 4]
    return f"A first reading suggests otherwise, but the best choice is clear. <answer>{letter}</answer>"


def oracle_vllm(script, labels: dict, log: Path | None = None) -> types.ModuleType:
    """A stand-in `vllm` module for the real `generate_vllm.py` (`script`, the loaded file): `LLM(model=...)` reads
    the model's generation (`model_generation`), the tokenizer wraps the user message, and `generate` recovers each
    item's raw input from the prompt the script built (the letter prompt means a multiple-choice item, whose input is
    the sentinel line and the body; the math prompt a math item) and answers by `oracle_answer` with the label of that
    input in `labels`. An unknown prompt or input raises. With `log`, each `generate` call appends one JSON line of
    counts and engine facts (never an input or answer)."""
    math_head, (mc_head, mc_tail) = script.PROMPT.split("{}")[0], script.MC_PROMPT.split("{}")
    mod = types.ModuleType("vllm")

    class SamplingParams:
        def __init__(self, temperature=1.0, top_p=1.0, max_tokens=16, seed=None):
            self.temperature, self.top_p, self.max_tokens, self.seed = temperature, top_p, max_tokens, seed

    class Tokenizer:
        @staticmethod
        def apply_chat_template(messages, *, tokenize, add_generation_prompt, enable_thinking):
            assert (tokenize, add_generation_prompt, enable_thinking) == (False, True, False)
            [message] = messages
            return CHAT_USER + message["content"] + CHAT_ASSISTANT

    class LLM:
        def __init__(self, model, **kwargs):
            self.generation, self.kwargs = model_generation(Path(model)), kwargs

        def get_tokenizer(self):
            return Tokenizer()

        def generate(self, prompts, params):
            # The generator's two paths: greedy (temperature 0) passes no seed; sampled passes the seed with the
            # requests, and a sampled answer differs by seed in its wording (SAMPLE_MARK), never in its correctness.
            sampled = params.temperature > 0
            assert (params.seed is not None) == sampled, "a sampled request without a seed, or a greedy one with one"
            mark = SAMPLE_MARK.format(seed=params.seed) if sampled else ""
            counts = {"math": 0, "mc": 0}
            outs = []
            for prompt in prompts:
                assert prompt.startswith(CHAT_USER) and prompt.endswith(CHAT_ASSISTANT), "not the chat template"
                content = prompt[len(CHAT_USER):-len(CHAT_ASSISTANT)]
                if content.startswith(mc_head):
                    assert content.endswith(mc_tail), "a letter prompt without its closing instruction"
                    kind, text = "mc", f"{script.MC4_SENTINEL}\n{content[len(mc_head):len(content) - len(mc_tail)]}"
                elif content.startswith(math_head):
                    kind, text = "math", content[len(math_head):]
                else:
                    raise AssertionError("a prompt that is neither the math nor the letter prompt")
                counts[kind] += 1
                completion = SimpleNamespace(text=mark + oracle_answer(kind, text, labels[text], self.generation))
                outs.append(SimpleNamespace(outputs=[completion]))
            if log is not None:
                with open(log, "a", encoding="utf-8") as f:
                    f.write(json.dumps({**counts, "generation": self.generation, "seed": params.seed,
                                        "temperature": params.temperature,
                                        "greedy_engine": self.kwargs.get("max_num_seqs") == 1
                                        and self.kwargs.get("enable_prefix_caching") is False}) + "\n")
            return outs

    mod.LLM, mod.SamplingParams = LLM, SamplingParams
    return mod


GENERATOR_FLAGS = ("--items", "--sampler", "--model", "--out")


def play_generator(run_spec, host_path, labels: dict, log: Path | None = None) -> int:
    """Run the container's own `generate_vllm.py` (the file mounted at the script's container path, loaded by path)
    in this process with `oracle_vllm` as `vllm`, its paths translated to the host. The process environment and
    `sys.modules["vllm"]` are restored afterwards."""
    argv = list(run_spec.argv)
    [script_path] = [a for a in argv if a.endswith("/generate_vllm.py")]
    spec_ = importlib.util.spec_from_file_location("pack_generate_vllm_in_fake_container", host_path(script_path))
    script = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(script)
    args = [x for flag in GENERATOR_FLAGS for x in (flag, str(host_path(argv[argv.index(flag) + 1])))]
    saved_env, saved_vllm = dict(os.environ), sys.modules.get("vllm")
    sys.modules["vllm"] = oracle_vllm(script, labels, log)
    try:
        return script.main(args)
    finally:
        os.environ.clear()
        os.environ.update(saved_env)
        if saved_vllm is None:
            sys.modules.pop("vllm", None)
        else:
            sys.modules["vllm"] = saved_vllm
