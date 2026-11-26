"""The LoRA update stage (`gsm8k_update_lora`, design 5.7): the job's LoRA profiles, the training script's LoRA path
and the stage's hand-off of merged full weights; plus the runtime lock that now holds peft.

No test starts Docker, reads a GPU or imports torch, trl or peft: the backend is gatedtrain's `LocalBackend` on
`FakeRuntime` (the layout of test_stages.py), whose handler plays the LoRA job with `_pack_fakes.play_lora_training`
(it runs the script's own `save_lora_outputs` on a fake trainer). The script's dry run runs on stand-in `trl` and
`peft` modules that record what the script passes them.
"""

import dataclasses
import hashlib
import json
import os
import shutil
import stat
import sys
import tempfile
import tomllib
import types
import unittest
from pathlib import Path
from unittest import mock

from gatedtrain.ainative import backend
from gatedtrain.ainative.backend import job_problems
from gatedtrain.ainative.trust_stages import SCHEMA_MODEL_REF
from gatedtrain.canonical import canonical_json, sha256_bytes
from gatedtrain.errors import Refused

from _pack_fakes import ADAPTER_FILES, SCRIPT, SIX, fake_lora_trainer, play_lora_training
from gatedtrain_pack_text_gsm8k import job, stages
from gatedtrain_pack_text_gsm8k.stages import Smoke, Train, UpdateLora
from test_stages import IMAGE, _Layout, mode

PACKAGE = Path(job.__file__).resolve().parent
# The runtime lock before peft was added (the recipe's lock, test_job.py before this task) and the pin added.
LOCK_SHA256_BEFORE_PEFT = "392e60284236dd963a52a15bcd684fc225e5b7492f5c482108f64f7328cd68e7"
PEFT_PIN = "0.21.2"


def lock_without_peft(text: str) -> str:
    """The lock text with every peft line removed: the root project's dependency and requirement lines and the
    `[[package]]` block of peft (up to the next block)."""
    out = text.replace('    { name = "peft" },\n', "", 1)
    out = out.replace(f'    {{ name = "peft", specifier = "=={PEFT_PIN}" }},\n', "", 1)
    start = out.index('[[package]]\nname = "peft"\n')
    end = out.index("[[package]]\n", start + 1)
    return out[:start] + out[end:]


def keeper_files_sha256(files):
    """The keeper's form of a model's file set (gatedtrain keeper state `_declared_files`: sorted [name, sha256]
    pairs), hashed as canonical JSON; computed here independently of the stage."""
    return sha256_bytes(canonical_json(sorted([os.path.basename(f["path"]), f["sha256"]] for f in files)))


class LoraLayout(_Layout):
    def play(self, run_spec, host_path) -> int:
        if "--lora-rank" not in run_spec.argv:
            return super().play(run_spec, host_path)
        self.seen_train.append(host_path("/inputs/train.jsonl").read_bytes())
        return play_lora_training(run_spec, host_path, rewards=self.rewards, texts=self.texts, peak_gb=self.peak_gb,
                                  chmod=self.chmod)

    def ready(self):
        """The inputs of an update after a smoke PASS of the LoRA smoke profile (the update requires it, P5)."""
        inputs = self.upto_recipe()
        _, out = self.lora_smoke(inputs)
        return {**inputs, "smoke": out["smoke"]}

    def lora_smoke(self, inputs, profile="lora_smoke"):
        ctx = self.ctx("smoke", inputs, {**self.params, "profile": profile}, gpu=True)
        return ctx, Smoke().run(ctx, {})

    def update(self, inputs, params=None):
        ctx = self.ctx("update_lora", inputs, {**self.params, **(params or {})}, gpu=True)
        return ctx, UpdateLora().run(ctx, {})


# ---------------------------------------------------------------------------------------------------------------------
# job.py: the LoRA profiles
# ---------------------------------------------------------------------------------------------------------------------

class LoraJobTests(LoraLayout):
    def lora_job(self, profile="lora_full", seed=42):
        inputs = self.backend.new_output_dir("train-inputs-x")
        for name, src in (("train.jsonl", None), ("prompt.txt", job.PROMPT_FILE), ("train_grpo.py", job.TRAIN_SCRIPT)):
            (inputs / name).write_bytes(b'{"question": "q", "answer": "1"}\n' if src is None else src.read_bytes())
        base = self.backend.new_output_dir("base-model")
        (base / "config.json").write_text("{}")
        j = job.train_job(profile=profile, image=IMAGE, python_dir=self.python, inputs_dir=inputs, base_dir=base,
                          seed=seed, runtime_dir=self.runtime)
        return dataclasses.replace(j, output_dir=str(self.backend.new_output_dir(j.label, key=j.key())))

    def test_lora_profile_job_flags(self):
        lora = job.LORA
        for profile, script_profile in (("lora_smoke", "smoke"), ("lora_full", "full")):
            j = self.lora_job(profile, seed=7)
            self.assertEqual(j.argv[1:], (
                "/inputs/train_grpo.py", "--profile", script_profile, "--out", "/out", "--seed", "7",
                "--lora-rank", str(lora["rank"]), "--lora-alpha", str(lora["alpha"]),
                "--lora-targets", ",".join(lora["targets"]), "--learning-rate", repr(lora["learning_rate"])))
            self.assertEqual((j.network, j.gpu, j.profile, j.training_seed), ("none", True, script_profile, 7))
            self.assertEqual((j.gpu_hours_est, j.time_limit_s),
                             (job.PROFILES[script_profile]["gpu_hours_est"],
                              job.PROFILES[script_profile]["time_limit_s"]))
            self.assertEqual(job_problems(j, self.cfg), [])
            # No host path in the flags or the environment: only the interpreter (argv[0], the runtime's identity
            # mount) names a host directory.
            for text in list(j.argv[1:]) + list(j.env.values()):
                self.assertNotIn(str(self.tmp), text)
                self.assertFalse(text.startswith(os.path.expanduser("~")), text)
            self.assertTrue(j.argv[0].startswith(str(self.runtime) + "/"))

    def test_lora_profiles_copy_the_full_parameter_estimates(self):
        self.assertEqual(job.LORA_PROFILES, ("lora_smoke", "lora_full"))
        self.assertEqual(job.FULL_PARAMETER_PROFILES, ("smoke", "full"))
        for lora_profile, profile in zip(job.LORA_PROFILES, job.FULL_PARAMETER_PROFILES):
            spec = job.PROFILES[lora_profile]
            self.assertEqual(spec["script_profile"], profile)
            self.assertIs(spec["lora"], job.LORA)
            for key in ("gpu_hours_est", "time_limit_s"):
                self.assertEqual(spec[key], job.PROFILES[profile][key])
        self.assertEqual((job.PROFILES["lora_smoke"]["gpu_hours_est"], job.PROFILES["lora_full"]["gpu_hours_est"]),
                         (0.25, 1.5))

    def test_lora_settings(self):
        self.assertEqual((job.LORA["rank"], job.LORA["alpha"], job.LORA["learning_rate"]), (16, 32, 5e-5))
        self.assertEqual(job.LORA["targets"], ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
                                               "down_proj"))
        self.assertEqual(job.LORA["learning_rate"], 10 * SCRIPT.COMMON["learning_rate"])

    def test_job_argv_parses_in_the_script(self):
        """The script reads exactly the job's LoRA settings back (parse_args, resolve_settings)."""
        for profile in job.LORA_PROFILES:
            j = self.lora_job(profile)
            s = SCRIPT.resolve_settings(SCRIPT.parse_args(list(j.argv[2:])))
            self.assertEqual(s["lora"], {"r": job.LORA["rank"], "lora_alpha": job.LORA["alpha"],
                                         "target_modules": list(job.LORA["targets"]), **SCRIPT.LORA_FIXED})
            self.assertEqual(s["learning_rate"], job.LORA["learning_rate"])
            self.assertEqual(s["max_steps"], SCRIPT.PROFILES[job.PROFILES[profile]["script_profile"]]["max_steps"])

    def test_full_parameter_jobs_unchanged(self):
        j = self.lora_job("full", seed=7)
        self.assertEqual(j.argv[1:], ("/inputs/train_grpo.py", "--profile", "full", "--out", "/out", "--seed", "7"))
        self.assertEqual(j.label, "grpo-full")


class RuntimeLockTests(LoraLayout):
    def test_runtime_lock_sha_is_in_job_key(self):
        """check_runtime hashes the lock; the runtime directory is a read-only mount whose small files the job key
        fingerprints by content, so the lock's sha256 is in the key, and the lock before peft gives another key and
        is refused against this pack."""
        lock = job.LOCK_FILE.read_bytes()
        mounts = job.train_job(profile="lora_full", image=IMAGE, python_dir=self.python,
                               inputs_dir=self.backend.new_output_dir("in"), base_dir=self.backend.new_output_dir("b"),
                               seed=1, runtime_dir=self.runtime).mounts
        fp = backend.input_fingerprint(mounts)
        [runtime_fp] = [m for m in fp if m["container"] == str(self.runtime)]
        [entry] = [e for e in runtime_fp["entries"] if e[0] == "uv.lock"]
        self.assertEqual(entry[1:3], ["file", len(lock)])
        self.assertIn(hashlib.sha256(lock).hexdigest(), entry[3])
        # The lock before peft: another fingerprint, so another key; and check_runtime refuses it.
        old = lock_without_peft(lock.decode("utf-8")).encode("utf-8")
        self.assertEqual(hashlib.sha256(old).hexdigest(), LOCK_SHA256_BEFORE_PEFT)
        self.assertNotEqual(hashlib.sha256(lock).hexdigest(), LOCK_SHA256_BEFORE_PEFT)
        (self.runtime / "uv.lock").write_bytes(old)
        with self.assertRaises(Refused) as cm:
            job.check_runtime(self.runtime)
        self.assertRule(cm, "TXT-4", job.lock_sha256())
        # The same mounts over the runtime directory with the old lock: another fingerprint, hence another key.
        self.assertNotEqual(backend.input_fingerprint(mounts), fp)

    def test_lock_adds_only_peft(self):
        """Removing peft's lines from the lock gives the lock before this task byte for byte: the resolution changed
        no other pin and added no other package."""
        text = job.LOCK_FILE.read_text(encoding="utf-8")
        self.assertIn(f'[[package]]\nname = "peft"\nversion = "{PEFT_PIN}"\nsource = {{ registry = '
                      '"https://pypi.org/simple" }', text)
        self.assertEqual(hashlib.sha256(lock_without_peft(text).encode("utf-8")).hexdigest(), LOCK_SHA256_BEFORE_PEFT)
        block = text[text.index('[[package]]\nname = "peft"\n'):]
        block = block[:block.index("\n[[package]]")]
        self.assertIn("sha256:", block)                                     # hash-locked wheel and sdist

    def test_pyproject_pins_peft_with_provenance(self):
        doc = tomllib.loads((PACKAGE / "runtime" / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertIn(f"peft=={PEFT_PIN}", doc["project"]["dependencies"])
        text = (PACKAGE / "runtime" / "pyproject.toml").read_text(encoding="utf-8")
        for needle in ("PyPI", "2026-11-25", "owner-approved", "uv lock"):
            self.assertIn(needle, text)


# ---------------------------------------------------------------------------------------------------------------------
# train_grpo.py: the LoRA path
# ---------------------------------------------------------------------------------------------------------------------

class FakeGRPOConfig:
    """Records the keyword arguments; `to_dict` returns them (trl's GRPOConfig is a dataclass with `to_dict`)."""

    def __init__(self, **kw):
        self.kw = kw
        self.shuffle_dataset, self.seed = kw["shuffle_dataset"], kw["seed"]

    def to_dict(self):
        return dict(self.kw)


class FakeLoraConfig:
    """peft's LoraConfig keeps `target_modules` as a set (seen on peft 0.21.2), so `to_dict` returns a set there."""

    def __init__(self, **kw):
        self.kw = kw

    def to_dict(self):
        return {**self.kw, "target_modules": set(self.kw["target_modules"])}


def fake_modules():
    trl = types.ModuleType("trl")
    trl.GRPOConfig = FakeGRPOConfig
    peft = types.ModuleType("peft")
    peft.LoraConfig = FakeLoraConfig
    peft.__version__ = PEFT_PIN
    return {"trl": trl, "peft": peft}


class ScriptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        (self.tmp / "train.jsonl").write_text('{"question": "What is 2 + 3?", "answer": "5"}\n', encoding="utf-8")
        shutil.copyfile(PACKAGE / "prompt.txt", self.tmp / "prompt.txt")

    def dry_run(self, *extra):
        out = self.tmp / "out"
        argv = ["--profile", "smoke", "--out", str(out), "--dry-run", "--train-file", str(self.tmp / "train.jsonl"),
                "--prompt-file", str(self.tmp / "prompt.txt"), *extra]
        with mock.patch.dict(sys.modules, fake_modules()), mock.patch("sys.stdout", new=open(os.devnull, "w")) as so:
            self.addCleanup(so.close)
            rc = SCRIPT.main(argv)
        self.assertEqual(rc, 0)
        return json.loads((out / "run_args.json").read_text(encoding="utf-8"))

    def test_dry_run_records_the_lora_config(self):
        ra = self.dry_run("--lora-rank", "16", "--lora-alpha", "32", "--lora-targets", "v_proj,q_proj",
                          "--learning-rate", "5e-05")
        want = {"r": 16, "lora_alpha": 32, "target_modules": ["v_proj", "q_proj"], **SCRIPT.LORA_FIXED}
        self.assertEqual(ra["settings"]["lora"], want)
        self.assertEqual(ra["peft_config"], {**want, "target_modules": ["q_proj", "v_proj"]})   # the set, sorted
        self.assertEqual(ra["peft_version"], PEFT_PIN)
        self.assertEqual(ra["lora_outputs"], {"adapter": SCRIPT.ADAPTER_DIR, "merged": SCRIPT.MERGED_DIR})
        self.assertEqual(ra["grpo_config"]["learning_rate"], 5e-05)
        # TRL merges the adapter into the policy before each vLLM weight sync and unmerges it after; the config keeps
        # colocated vLLM with sleep mode, as the full-parameter run.
        self.assertEqual((ra["grpo_config"]["vllm_mode"], ra["grpo_config"]["vllm_enable_sleep_mode"]),
                         ("colocate", True))

    def test_dry_run_without_lora_is_full_parameter(self):
        ra = self.dry_run()
        self.assertNotIn("lora", ra["settings"])
        for key in ("peft_config", "peft_version", "lora_outputs"):
            self.assertNotIn(key, ra)

    def test_lora_flags_go_together(self):
        for extra in (["--lora-rank", "16"], ["--lora-rank", "16", "--lora-alpha", "32"],
                      ["--lora-targets", "q_proj"]):
            with self.subTest(extra=extra), mock.patch("sys.stderr", new=open(os.devnull, "w")) as se:
                self.addCleanup(se.close)
                with self.assertRaises(SystemExit):
                    SCRIPT.parse_args(["--profile", "smoke", "--out", "/out", *extra])

    def test_lora_values_refused(self):
        for extra in (["--lora-rank", "0", "--lora-alpha", "32", "--lora-targets", "q_proj"],
                      ["--lora-rank", "16", "--lora-alpha", "0", "--lora-targets", "q_proj"],
                      ["--lora-rank", "16", "--lora-alpha", "32", "--lora-targets", "q_proj,,v_proj"],
                      ["--lora-rank", "16", "--lora-alpha", "32", "--lora-targets", "q proj"]):
            with self.subTest(extra=extra):
                with self.assertRaises(SystemExit):
                    SCRIPT.resolve_settings(SCRIPT.parse_args(["--profile", "smoke", "--out", "/out", *extra]))

    def test_merge_scaling_is_the_reference_formula(self):
        """use_rslora False and fan_in_fan_out False: peft's scaling is alpha / r (lora_merge.merge_lora)."""
        self.assertEqual(SCRIPT.LORA_FIXED, {"lora_dropout": 0.0, "bias": "none", "use_rslora": False,
                                             "fan_in_fan_out": False, "task_type": "CAUSAL_LM"})

    def test_output_dirs_are_the_stage_constants(self):
        self.assertEqual((SCRIPT.ADAPTER_DIR, SCRIPT.MERGED_DIR), (stages.LORA_ADAPTER_DIR, stages.LORA_MERGED_DIR))

    def test_save_lora_outputs_writes_adapter_and_merged_full_weights(self):
        out = self.tmp / "out"
        out.mkdir()
        SCRIPT.save_lora_outputs(fake_lora_trainer("full step 100"), out)
        self.assertEqual(sorted(os.listdir(out)), sorted([SCRIPT.ADAPTER_DIR, SCRIPT.MERGED_DIR]))
        self.assertEqual(sorted(os.listdir(out / SCRIPT.MERGED_DIR)), sorted(SIX))
        self.assertEqual(sorted(os.listdir(out / SCRIPT.ADAPTER_DIR)), sorted(ADAPTER_FILES))
        self.assertEqual((out / "merged" / "model.safetensors").read_text(), "full step 100 merged model.safetensors\n")
        for d in (out / "merged", out / "adapter"):
            self.assertEqual(mode(d), 0o755)
            for name in os.listdir(d):
                self.assertEqual(mode(d / name), 0o644)

    def test_save_lora_outputs_refuses_an_existing_output(self):
        out = self.tmp / "out"
        (out / SCRIPT.MERGED_DIR).mkdir(parents=True)
        with self.assertRaises(SystemExit):
            SCRIPT.save_lora_outputs(fake_lora_trainer("x"), out)

    def test_trainer_gets_the_peft_config(self):
        text = (PACKAGE / "train_grpo.py").read_text(encoding="utf-8")
        self.assertIn("peft_config=peft_config,", text)
        self.assertIn("save_lora_outputs(trainer, out)", text)


# ---------------------------------------------------------------------------------------------------------------------
# stages.py: gsm8k_update_lora
# ---------------------------------------------------------------------------------------------------------------------

class UpdateLoraShapeTests(unittest.TestCase):
    def test_declarations(self):
        self.assertEqual(UpdateLora.name, "gsm8k_update_lora")
        self.assertIs(UpdateLora.trains, True)
        self.assertEqual(UpdateLora.needs, frozenset({"gpu"}))
        self.assertEqual(UpdateLora.inputs, Train.inputs)
        self.assertEqual(UpdateLora.outputs, {"model": SCHEMA_MODEL_REF})
        # As `gsm8k_train`: the GPU architecture is the owner's param; the memory bound is the smoke stage's alone.
        self.assertEqual(UpdateLora.params, frozenset({"image", "runtime_dir", "python_dir", "cuda_arch", "profile"}))
        self.assertNotIn("base_model_dir", UpdateLora.params)


class UpdateLoraTests(LoraLayout):
    def test_update_lora_output_lists_only_deployable_files_and_full_weights(self):
        inputs = self.ready()
        ctx, out = self.update(inputs)
        m = self.proj.read_artifact(out["model"])
        self.assertEqual((m["generator"], m["label"], m["profile"]), ("text_gsm8k_vllm", "candidate", "lora_full"))
        self.assertEqual([Path(f["path"]).name for f in m["files"]], list(SIX))
        [d] = {Path(f["path"]).parent for f in m["files"]}
        self.assertEqual(d.name, stages.LORA_MERGED_DIR)
        self.assertEqual(sorted(os.listdir(d)), sorted(SIX))                  # a full-weights directory (I1)
        self.assertEqual((d / "model.safetensors").read_text(), "full step 100 merged model.safetensors\n")
        for f in m["files"]:
            p = Path(f["path"])
            self.assertEqual(f["sha256"], "sha256:" + hashlib.sha256(p.read_bytes()).hexdigest())
            self.assertEqual(mode(p), 0o644)
        base = self.proj.read_artifact(inputs["base"])
        lora = {"profile": "lora_full", "script_profile": "full", "steps": 100, "seed": stages.TRAINING_SEED,
                "rank": job.LORA["rank"], "alpha": job.LORA["alpha"], "targets": list(job.LORA["targets"]),
                "learning_rate": job.LORA["learning_rate"]}
        self.assertEqual(m["lora"], lora)
        self.assertEqual(m["update"], {"method": "lora", "params_hash": sha256_bytes(canonical_json(lora)),
                                       "base_files_sha256": keeper_files_sha256(base["files"])})
        self.assertEqual(m["job_id"], self.job_ids()[-1])
        self.assertEqual(UpdateLora().check(ctx, out), [])
        # The job ran the script with the LoRA flags of the profile.
        argv = self.rt.runs[-1].argv
        self.assertIn("--lora-rank", argv)
        self.assertEqual(argv[argv.index("--profile") + 1], "full")

    def test_cut_never_lists_adapter_files(self):
        inputs = self.ready()
        ctx, out = self.update(inputs)
        m = self.proj.read_artifact(out["model"])
        names = [Path(f["path"]).name for f in m["files"]]
        self.assertFalse([n for n in names if n.startswith("adapter")])
        self.assertFalse([f for f in m["files"] if f"/{stages.LORA_ADAPTER_DIR}/" in f["path"]])
        self.assertFalse([f for f in m["files"] if "/checkpoint-" in f["path"]])
        # The adapter stays in the job's output, for audit.
        listed = {f["path"] for f in self.backend.artifacts(m["job_id"])["files"]}
        for name in ADAPTER_FILES:
            self.assertIn(f"{stages.LORA_ADAPTER_DIR}/{name}", listed)
        # A record that lists an adapter file (or a file outside merged/) is refused by check.
        adapter_dir = Path(m["files"][0]["path"]).parent.parent / stages.LORA_ADAPTER_DIR
        for bad_files in (
                [*m["files"][:-1], {"path": str(adapter_dir / "adapter_model.safetensors"),
                                    "sha256": "sha256:" + "0" * 64}],
                [{**f, "path": str(adapter_dir / Path(f["path"]).name)} for f in m["files"]]):
            bad = self.proj.write_artifact("update_lora", "model", {**m, "files": bad_files}, SCHEMA_MODEL_REF)
            self.assertTrue(UpdateLora().check(ctx, {"model": bad}))

    def test_update_lora_check_detects_changed_file(self):
        inputs = self.ready()
        ctx, out = self.update(inputs)
        self.assertEqual(UpdateLora().check(ctx, out), [])
        m = self.proj.read_artifact(out["model"])
        p = Path(m["files"][2]["path"])
        self.assertEqual(p.name, "model.safetensors")
        p.chmod(0o644)
        p.write_text("other weights\n")
        problems = UpdateLora().check(ctx, out)
        self.assertEqual([x.rule for x in problems], ["TXT-3"])
        self.assertIn("model.safetensors", problems[0].message)

    def test_check_detects_a_changed_update_record(self):
        inputs = self.ready()
        ctx, out = self.update(inputs)
        m = self.proj.read_artifact(out["model"])
        for change in ({"update": {**m["update"], "method": "full"}},
                       {"update": {**m["update"], "params_hash": "sha256:" + "0" * 64}},
                       {"update": {**m["update"], "base_files_sha256": "sha256:" + "0" * 64}},
                       {"lora": {**m["lora"], "rank": 8}}):
            bad = self.proj.write_artifact("update_lora", "model", {**m, **change}, SCHEMA_MODEL_REF)
            self.assertTrue(UpdateLora().check(ctx, {"model": bad}), change)

    def test_lora_smoke_profile(self):
        inputs = self.ready()
        ctx, out = self.update(inputs, {"profile": "lora_smoke"})
        m = self.proj.read_artifact(out["model"])
        self.assertEqual((m["profile"], m["lora"]["script_profile"], m["lora"]["steps"]), ("lora_smoke", "smoke", 10))
        self.assertEqual(UpdateLora().check(ctx, out), [])

    def test_profile_param_refused(self):
        inputs = self.ready()
        for bad in ("full", "smoke", "lora_medium", 3):
            ctx = self.ctx("update_lora", inputs, {**self.params, "profile": bad}, gpu=True, planning=True)
            with self.assertRaises(Refused) as cm:
                UpdateLora().plan(ctx)
            self.assertRule(cm, "TXT-4", "params.profile")

    def test_plan_estimate_and_no_side_effects(self):
        inputs = self.ready()
        before = self.job_ids()
        for profile in job.LORA_PROFILES:
            ctx = self.ctx("update_lora", inputs, {**self.params, "profile": profile}, gpu=True, planning=True)
            prop = UpdateLora().plan(ctx)
            self.assertEqual(prop.estimate, {"gpu_hours": job.PROFILES[profile]["gpu_hours_est"]})
        self.assertEqual(self.job_ids(), before)

    def test_refuses_without_smoke_pass(self):
        inputs = self.upto_recipe()
        fail = self.proj.write_artifact("smoke", "smoke", {"schema": stages.SCHEMA_SMOKE, "schema_version": 1,
                                                           "verdict": "FAIL", "reasons": ["gpu_memory"]},
                                        stages.SCHEMA_SMOKE)
        with self.assertRaises(Refused) as cm:
            self.update({**inputs, "smoke": fail})
        self.assertRule(cm, "MM-38", "smoke")
        self.assertEqual(self.job_ids(), [])

    def test_missing_merged_file_refused(self):
        inputs = self.ready()
        real = self.play

        def play(run_spec, host_path):
            rc = real(run_spec, host_path)
            if "--lora-rank" in run_spec.argv:
                (host_path("/out") / stages.LORA_MERGED_DIR / "model.safetensors").unlink()
            return rc
        self.rt.handlers[IMAGE] = play
        with self.assertRaises(Refused) as cm:
            self.update(inputs)
        self.assertRule(cm, "TXT-3", stages.LORA_MERGED_DIR, "model.safetensors")

    def test_without_chmod_refused_by_hand_off(self):
        inputs = self.ready()
        self.chmod = False
        with self.assertRaises(Refused) as cm:
            self.update(inputs)
        self.assertRule(cm, "AN-22", stages.LORA_MERGED_DIR, "o+r")

    def test_refuses_a_smoke_judged_under_a_bound_the_owner_no_longer_allows(self):
        """As `gsm8k_train` (0.3.1): the smoke record's memory bound must still be one the owner's host file allows."""
        self.owner_file("gpu_mem_limit_gb = 31.5\n")
        self.peak_gb = 25.0
        inputs = self.ready()
        n = len(self.job_ids())
        self.owner_file("gpu_mem_limit_gb = 24.0\n")                     # lowered between smoke and update
        for run in (lambda: UpdateLora().plan(self.ctx("update_lora", inputs, self.params, gpu=True, planning=True)),
                    lambda: self.update(inputs)):
            with self.assertRaises(Refused) as cm:
                run()
            self.assertRule(cm, "MM-38", "no longer allows")
        self.assertEqual(len(self.job_ids()), n)
        self.owner_file("gpu_mem_limit_gb = 31.5\n")
        self.update(inputs)                                               # restored: the same record is accepted

    def test_cuda_arch_is_the_owners_param(self):
        """`cuda_arch` reaches the LoRA job's environment as `TORCH_CUDA_ARCH_LIST`, as for `gsm8k_train` (0.3.1)."""
        inputs = self.ready()
        self.update(inputs)
        before = set(self.job_ids())
        rec = json.loads((self.proj.root / "jobs" / self.job_ids()[-1] / "job.json").read_text())
        self.assertNotIn("TORCH_CUDA_ARCH_LIST", rec["job"]["env"])
        self.assertEqual(dict(self.rt.runs[-1].env), job.ENV)              # the container's whole environment
        self.update(inputs, {"cuda_arch": "9.0 9.0a"})
        [other] = [j for j in self.job_ids() if j not in before]
        rec = json.loads((self.proj.root / "jobs" / other / "job.json").read_text())
        self.assertIn("TORCH_CUDA_ARCH_LIST", rec["job"]["env"])          # the record keeps names only
        self.assertIn("--lora-rank", self.rt.runs[-1].argv)
        self.assertEqual(dict(self.rt.runs[-1].env), {**job.ENV, "TORCH_CUDA_ARCH_LIST": "9.0 9.0a"})

    def test_base_changed_refused(self):
        inputs = self.ready()
        base = self.proj.read_artifact(inputs["base"])
        Path(base["files"][2]["path"]).write_text("other weights\n")
        n = len(self.job_ids())
        with self.assertRaises(Refused) as cm:
            self.update(inputs)
        self.assertRule(cm, "TXT-2", "model.safetensors")
        self.assertEqual(len(self.job_ids()), n)


class SmokeProfileTests(LoraLayout):
    """`gsm8k_smoke` takes the job profile it smoke-trains (P5): the default is the full-parameter smoke, unchanged;
    `lora_smoke` runs the LoRA path so MM-38 covers it. An update requires the smoke of its own kind."""

    def setUp(self):
        super().setUp()
        self.argvs = []
        real = self.play

        def play(run_spec, host_path):
            self.argvs.append(list(run_spec.argv))
            return real(run_spec, host_path)
        self.rt.handlers[IMAGE] = play

    def test_profiles(self):
        self.assertEqual(Smoke.params, frozenset({"image", "runtime_dir", "python_dir", "cuda_arch", "memory_limit_gb",
                                                  "profile"}))
        self.assertEqual(stages.SMOKE_PROFILES, ("smoke", "lora_smoke"))
        self.assertEqual({p: stages.smoke_profile_for(p) for p in job.PROFILES},
                         {"smoke": "smoke", "full": "smoke", "lora_smoke": "lora_smoke", "lora_full": "lora_smoke"})

    def test_smoke_profile_default_unchanged(self):
        """Without the param the job, the plan and the record are those of the full-parameter smoke: no LoRA flag, no
        `profile` key, the same record as with `profile: smoke`."""
        inputs = self.upto_recipe()
        plan_ctx = self.ctx("smoke", inputs, self.params, gpu=True, planning=True)
        prop = Smoke().plan(plan_ctx)
        self.assertTrue(prop.summary.startswith("smoke-train 10 GRPO steps on "), prop.summary)
        self.assertEqual(prop.estimate, {"gpu_hours": job.PROFILES["smoke"]["gpu_hours_est"]})
        ctx, out = self.smoke(inputs)
        rec = self.proj.read_artifact(out["smoke"])
        self.assertNotIn("profile", rec)
        self.assertNotIn("--lora-rank", self.argvs[-1])
        self.assertEqual(self.argvs[-1][self.argvs[-1].index("--profile") + 1], "smoke")
        _, again = self.lora_smoke(inputs, profile="smoke")
        self.assertEqual(again["smoke"].sha256, out["smoke"].sha256)
        self.assertEqual(Smoke().check(ctx, out), [])

    def test_lora_smoke_runs_the_lora_path(self):
        inputs = self.upto_recipe()
        prop = Smoke().plan(self.ctx("smoke", inputs, {**self.params, "profile": "lora_smoke"}, gpu=True,
                                     planning=True))
        self.assertIn("LoRA", prop.summary)
        self.assertEqual(prop.estimate, {"gpu_hours": job.PROFILES["lora_smoke"]["gpu_hours_est"]})
        ctx, out = self.lora_smoke(inputs)
        rec = self.proj.read_artifact(out["smoke"])
        self.assertEqual((rec["profile"], rec["verdict"]), ("lora_smoke", "PASS"))
        self.assertIn("--lora-rank", self.argvs[-1])
        self.assertEqual(self.argvs[-1][self.argvs[-1].index("--profile") + 1], "smoke")
        self.assertEqual(Smoke().check(ctx, out), [])

    def test_smoke_check_ties_the_record_to_the_param(self):
        inputs = self.upto_recipe()
        lora_ctx = self.ctx("smoke_lora", inputs, {**self.params, "profile": "lora_smoke"}, gpu=True)
        lora = Smoke().run(lora_ctx, {})
        default_ctx, full = self.smoke(inputs)
        self.assertEqual(Smoke().check(lora_ctx, lora), [])
        self.assertEqual(Smoke().check(default_ctx, full), [])
        self.assertEqual([p.field for p in Smoke().check(default_ctx, lora)], ["smoke.profile"])
        self.assertEqual([p.field for p in Smoke().check(lora_ctx, full)], ["smoke.profile"])

    def test_smoke_profile_refused(self):
        inputs = self.upto_recipe()
        for bad in ("full", "lora_full", "lora_medium", 3, None):
            ctx = self.ctx("smoke", inputs, {**self.params, "profile": bad}, gpu=True, planning=True)
            with self.subTest(bad), self.assertRaises(Refused) as cm:
                Smoke().plan(ctx)
            self.assertRule(cm, "TXT-4", "params.profile")
        self.assertEqual(self.job_ids(), [])

    def test_update_lora_requires_lora_smoke(self):
        inputs = self.upto_recipe()
        _, out = self.smoke(inputs)                     # the full-parameter smoke
        n = len(self.job_ids())
        for profile in job.LORA_PROFILES:
            ctx = self.ctx("update_lora", {**inputs, "smoke": out["smoke"]}, {**self.params, "profile": profile},
                           gpu=True, planning=True)
            with self.subTest(profile), self.assertRaises(Refused) as cm:
                UpdateLora().plan(ctx)
            self.assertRule(cm, "MM-38", "inputs.smoke", "lora_smoke")
            with self.assertRaises(Refused) as cm:
                self.update({**inputs, "smoke": out["smoke"]}, {"profile": profile})
            self.assertRule(cm, "MM-38", "lora_smoke")
        self.assertEqual(len(self.job_ids()), n)

    def test_full_parameter_train_requires_full_parameter_smoke(self):
        inputs = self.upto_recipe()
        _, out = self.lora_smoke(inputs)
        n = len(self.job_ids())
        with self.assertRaises(Refused) as cm:
            self.train(inputs, out["smoke"])
        self.assertRule(cm, "MM-38", "inputs.smoke", "smoke")
        self.assertEqual(len(self.job_ids()), n)


if __name__ == "__main__":
    unittest.main()
