"""The dev split (`gsm8k_split_dev`) and the dev-set error analysis (`gsm8k_find_weaknesses`).

No test starts Docker or reads a GPU: the backend is gatedtrain's `LocalBackend` on `FakeRuntime` (the layout of
test_stages.py). The batch generator job is played either by a rule (an item is answered wrong when its question
mentions "days", right otherwise) or by the pack's real `generate_vllm.py` run on the host with the stand-in `vllm`
package of `tests/fakevllm`.
"""

import hashlib
import json
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

from gatedtrain.ainative.trust_stages import SCHEMA_MODEL_REF, SCHEMA_TRAIN_PART
from gatedtrain.canonical import canonical_json, sha256_bytes
from gatedtrain.errors import Refused

from gatedtrain_pack_text_gsm8k import stages, weakness
from gatedtrain_pack_text_gsm8k.stages import FindWeaknesses, SplitDev
from test_stages import IMAGE, SAMPLER, _Layout

FAKE_VLLM = Path(__file__).resolve().parent / "fakevllm"
DATA_DIGEST = "sha256:" + "ab" * 32


def rows_for(n, start=0, prefix="Item"):
    """Distinct GSM8K-like rows; every fourth one mentions "days" and holds six numbers (n_numbers=ge5)."""
    out = []
    for i in range(start, start + n):
        if i % 4 == 0:
            text = f"{prefix} {i}: Sam walks on days 1, 2, 3 and 4, then 5 more. How far?"
        else:
            text = f"{prefix} {i}: Sam has {3 + i % 17} marbles. How many now?"
        out.append({"input": text, "label": str(i % 1500)})
    return out


def ordered(rows, digest):
    """The split's hash order, computed here independently of the stage."""
    return sorted(rows, key=lambda r: hashlib.sha256(
        f"{digest}:{sha256_bytes(canonical_json(r['input']))}".encode()).hexdigest())


class WeaknessLayout(_Layout):
    def setUp(self):
        super().setUp()
        self.gen_mode = "rule"
        self.gen_specs = []
        self.vllm_record = Path(self.tmp) / "fakevllm-record.jsonl"
        self.labels = {}

    # -- the fake batch generator job -----------------------------------------------------------------------------

    def play(self, run_spec, host_path):
        if "/inputs/generate_vllm.py" not in run_spec.argv:
            return super().play(run_spec, host_path)
        self.gen_specs.append(run_spec)
        argv = list(run_spec.argv)
        arg = lambda flag: host_path(argv[argv.index(flag) + 1])        # noqa: E731
        if self.gen_mode == "fail":
            print("generate_vllm: engine failed")
            return 1
        if self.gen_mode == "script":
            cmd = [sys.executable, str(host_path("/inputs/generate_vllm.py"))]
            for flag in ("--items", "--sampler", "--model", "--out"):
                cmd += [flag, str(arg(flag))]
            env = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(FAKE_VLLM), "HOME": str(self.tmp),
                   "FAKEVLLM_RECORD": str(self.vllm_record)}
            proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=60)
            sys.stdout.write(proc.stdout + proc.stderr)
            return proc.returncode
        doc = json.loads(arg("--sampler").read_text(encoding="utf-8"))
        items = [json.loads(x) for x in arg("--items").read_text(encoding="utf-8").split("\n") if x]
        lines = []
        for seed in doc["seeds"]:
            for item in items:
                answer = "-1" if "days" in item["input"] else self.labels[item["input"]]
                lines.append(canonical_json({"item_id": item["item_id"], "prediction": f"The answer is {answer}",
                                             "seed": seed}) + b"\n")
        (arg("--out") / "predictions.jsonl").write_bytes(b"".join(lines))
        return 0

    # -- stage driving --------------------------------------------------------------------------------------------

    def tpart(self, rows, digest=DATA_DIGEST):
        self.labels.update({r["input"]: r["label"] for r in rows})
        rec = {"schema": SCHEMA_TRAIN_PART, "schema_version": 1, "n": len(rows), "n_duplicates_removed": 0,
               "data_sha256": digest, "rows": rows}
        return self.proj.write_artifact("intake_seal", "train_part", rec, SCHEMA_TRAIN_PART)

    def split(self, rows):
        ctx = self.ctx("split_dev", {"train_part": self.tpart(rows)})
        return ctx, SplitDev().run(ctx, {})

    def weaknesses(self, rows):
        _, _, base = self.base()                      # writes its own train part first
        self.split_ctx, split = self.split(rows)
        ctx = self.ctx("find_weaknesses", {"base": base["base"], "dev_set": split["dev_set"]}, self.params, gpu=True)
        return ctx, FindWeaknesses().run(ctx, {}), split


class DeclarationTests(unittest.TestCase):
    def test_declarations(self):
        self.assertEqual((SplitDev.name, FindWeaknesses.name), ("gsm8k_split_dev", "gsm8k_find_weaknesses"))
        self.assertEqual(SplitDev.inputs, {"train_part": SCHEMA_TRAIN_PART})
        self.assertEqual(SplitDev.outputs, {"dev_set": stages.SCHEMA_DEV_SET, "train_rest": SCHEMA_TRAIN_PART})
        self.assertEqual((SplitDev.needs, SplitDev.trains), (frozenset(), False))
        self.assertEqual(FindWeaknesses.inputs, {"base": SCHEMA_MODEL_REF, "dev_set": stages.SCHEMA_DEV_SET})
        self.assertEqual(FindWeaknesses.outputs, {"failure_report": "gatedtrain_pack_text_gsm8k.failure_report"})
        self.assertEqual((FindWeaknesses.needs, FindWeaknesses.trains), (frozenset({"gpu"}), False))
        self.assertEqual(FindWeaknesses.gpu_hours_est, stages.DEV_GPU_HOURS)

    def test_dev_estimate_covers_greedy_one_request_at_a_time(self):
        # The 0.2.0 determinism probe (README "Decoding"): two greedy passes over 399 items with max_num_seqs=1 took
        # 17 min 42 s for the base model. The dev generation is one pass over at most DEV_CAP items.
        seconds_per_item = (17 * 60 + 42) / (2 * 399)
        need_s = stages.DEV_CAP * seconds_per_item
        self.assertGreaterEqual(stages.DEV_GPU_HOURS * 3600, need_s)
        self.assertGreaterEqual(stages.DEV_TIME_LIMIT_S, 2 * need_s)          # at least twice the probe's pace
        self.assertEqual(stages.SAMPLER, stages.DECODINGS["greedy"][0])


class SplitDevTests(WeaknessLayout):
    def test_dev_split_is_deterministic_and_capped_at_500(self):
        for n, want in ((100, 20), (1000, 200), (2500, 500), (3000, 500)):
            with self.subTest(n=n):
                rows = rows_for(n)
                ctx, out = self.split(rows)
                dev = self.proj.read_artifact(out["dev_set"])
                rest = self.proj.read_artifact(out["train_rest"])
                self.assertEqual((dev["n"], len(dev["rows"])), (want, want))
                self.assertEqual(dev["rows"], ordered(rows, DATA_DIGEST)[:want])
                self.assertEqual((rest["n"], len(rest["rows"])), (n - want, n - want))
                self.assertEqual(rest["data_sha256"], DATA_DIGEST)
                again = SplitDev().run(ctx, {})
                self.assertEqual({k: r.sha256 for k, r in again.items()}, {k: r.sha256 for k, r in out.items()})
                self.assertEqual(SplitDev().check(ctx, out), [])
        # Another data digest gives another order (the order is keyed by the intake's digest, as split_data's).
        ctx =self.ctx("split_dev", {"train_part": self.tpart(rows_for(100), "sha256:" + "cd" * 32)})
        dev2 = self.proj.read_artifact(SplitDev().run(ctx, {})["dev_set"])
        self.assertEqual(dev2["rows"], ordered(rows_for(100), "sha256:" + "cd" * 32)[:20])

    def test_dev_rows_never_in_train_rest(self):
        rows = rows_for(400)
        rows.insert(7, dict(rows[300]))                # a repeated input: all its copies go with the dev row
        _, out = self.split(rows)
        dev = self.proj.read_artifact(out["dev_set"])
        rest = self.proj.read_artifact(out["train_rest"])
        dev_inputs = {r["input"] for r in dev["rows"]}
        self.assertFalse(dev_inputs & {r["input"] for r in rest["rows"]})
        distinct = {r["input"] for r in rows}
        self.assertEqual(dev_inputs | {r["input"] for r in rest["rows"]}, distinct)
        # train_rest keeps the released order of the rows it holds.
        self.assertEqual(rest["rows"], [r for r in rows if r["input"] not in dev_inputs])

    def test_too_few_rows_refused(self):
        ctx = self.ctx("split_dev", {"train_part": self.tpart(rows_for(4))})
        with self.assertRaises(Refused) as cm:
            SplitDev().run(ctx, {})
        self.assertRule(cm, "TXT-6", "dev")


class FindWeaknessesTests(WeaknessLayout):
    def test_find_weaknesses_job_flags_network_none_and_one_output(self):
        self.gen_mode = "script"                      # the real generate_vllm.py on the stand-in vLLM
        ctx, out, split = self.weaknesses(rows_for(200))
        self.assertEqual(set(out), {"failure_report"})
        self.assertEqual(len(self.gen_specs), 1)
        [spec] = self.gen_specs
        self.assertEqual((spec.image, spec.network), (IMAGE, "none"))
        self.assertTrue(spec.gpu_options)
        self.assertEqual(spec.argv[0], f"{self.runtime}/.venv/bin/python")
        self.assertEqual(spec.argv[1], "/inputs/generate_vllm.py")
        for m in spec.mounts:
            self.assertEqual(m.read_only, m.container != "/out", m)
        by_container = {m.container: Path(m.host) for m in spec.mounts}
        self.assertEqual(json.loads(by_container["/inputs/sampler.json"].read_text()),
                         {"sampler": SAMPLER, "seeds": [stages.DEV_SEED]})
        self.assertEqual(SAMPLER["decoding"], "greedy")
        # 0.2.0's generator decodes greedily one request at a time, prefix caching off, and passes no seed to vLLM.
        events = [json.loads(x) for x in self.vllm_record.read_text(encoding="utf-8").split("\n") if x]
        [llm] = [e for e in events if e["event"] == "llm"]
        self.assertEqual((llm["kwargs"]["max_num_seqs"], llm["kwargs"]["enable_prefix_caching"]), (1, False))
        [gen] = [e for e in events if e["event"] == "generate"]
        self.assertEqual((gen["sampling"]["temperature"], gen["sampling"]["seed"]), (0.0, None))
        self.assertEqual(by_container["/inputs/generate_vllm.py"].read_bytes(),
                         (Path(stages.__file__).parent / "generate_vllm.py").read_bytes())
        [job_id] = self.job_ids()
        arts = self.backend.artifacts(job_id)
        self.assertEqual([f["path"] for f in arts["files"]], ["predictions.jsonl"])
        lines = (Path(arts["output_dir"]) / "predictions.jsonl").read_text().split("\n")[:-1]
        self.assertEqual(len(lines), 40)
        report = self.proj.read_artifact(out["failure_report"])
        self.assertEqual((report["seed"], report["sampler"], report["n_dev"]), (stages.DEV_SEED, SAMPLER, 40))
        self.assertEqual(report["job_id"], job_id)
        self.assertEqual(FindWeaknesses().check(ctx, out), [])
        # A second run of the same inputs reattaches to the job: no second container, the same report.
        again = FindWeaknesses().run(ctx, {})
        self.assertEqual(len(self.gen_specs), 1)
        self.assertEqual(again["failure_report"].sha256, out["failure_report"].sha256)
        plan = FindWeaknesses().plan(self.ctx("find_weaknesses", ctx.inputs, self.params, gpu=True, planning=True))
        self.assertEqual(plan.estimate["gpu_hours"], stages.DEV_GPU_HOURS)

    def test_failure_report_matches_select_targets(self):
        ctx, out, split = self.weaknesses(rows_for(600))
        report = self.proj.read_artifact(out["failure_report"])
        dev = self.proj.read_artifact(split["dev_set"])
        rows = [{"item": {"input": r["input"], "label": r["label"]}, "correct": "days" not in r["input"]}
                for r in dev["rows"]]
        want = weakness.select_targets(rows, min_support=20, k=2, seed=stages.DEV_SEED)
        self.assertEqual((report["signal"], report["groups"], report["targets"]),
                         (want["signal"], want["groups"], want["targets"]))
        self.assertIn("n_numbers=ge5", report["targets"])
        self.assertEqual(report["n_dev"], 120)
        self.assertEqual(report["n_errors"], sum(not r["correct"] for r in rows))
        self.assertEqual((report["min_support"], report["k"]), (20, 2))
        self.assertEqual(report["base_sha256"], ctx.inputs["base"].sha256)
        self.assertEqual(report["dev_set_sha256"], ctx.inputs["dev_set"].sha256)
        self.assertTrue(re.fullmatch(r"sha256:[0-9a-f]{64}", report["code_hash"]))
        # Compact: no per-item text or model output in the report.
        text = json.dumps(report)
        self.assertNotIn("The answer is", text)
        self.assertFalse(any(r["input"] in text for r in dev["rows"]))
        self.assertEqual(FindWeaknesses().check(ctx, out), [])

    def test_no_sealed_input_in_any_output(self):
        """The stages see only the released rows; no input outside them appears in any project file, the backend's
        output root, the host work directory or a job log."""
        released = rows_for(400)
        sealed = rows_for(200, start=400, prefix="SEALED")
        ctx, out, split = self.weaknesses(released)
        pattern = re.compile("|".join(re.escape(r["input"]) for r in sealed))
        files = [p for d in (self.proj.root, self.out_root, self.work) for p in d.rglob("*") if p.is_file()]
        self.assertTrue(any(p.name == "predictions.jsonl" for p in files))
        for path in files:
            text = path.read_text(encoding="utf-8", errors="replace")
            hit = pattern.search(text)
            self.assertIsNone(hit, f"{path} holds the sealed input {hit and hit.group(0)!r}")
        [job_id] = self.job_ids()
        self.assertIsNone(pattern.search(self.backend.logs(job_id, tail=None)))

    def test_check_rejects_modified_report(self):
        ctx, out, split = self.weaknesses(rows_for(600))
        report = self.proj.read_artifact(out["failure_report"])
        g0 = report["groups"][0]
        changes = {
            "targets": {**report, "targets": list(reversed(report["targets"])) + ["question_len_bucket=long"]},
            "groups": {**report, "groups": [{**g0, "errors": g0["errors"] + 1}] + report["groups"][1:]},
            "seed": {**report, "seed": report["seed"] + 1},
            "sampler": {**report, "sampler": dict(stages.SAMPLED_SAMPLER)},    # the other decoding of the pack
            "base": {**report, "base_sha256": "sha256:" + "0" * 64},
            "job": {**report, "job_id": "j-unknown"},
            "n_dev": {**report, "n_dev": report["n_dev"] - 1},
        }
        for what, doc in changes.items():
            with self.subTest(what=what):
                ref = self.proj.write_artifact("find_weaknesses", "failure_report", doc, stages.SCHEMA_FAILURE_REPORT)
                problems = FindWeaknesses().check(ctx, {"failure_report": ref})
                self.assertTrue(problems)
                self.assertEqual({p.rule for p in problems}, {"TXT-6"})
        # A predictions file changed after the job ended is caught too.
        ref = self.proj.write_artifact("find_weaknesses", "failure_report", report, stages.SCHEMA_FAILURE_REPORT)
        self.assertEqual(FindWeaknesses().check(ctx, {"failure_report": ref}), [])
        arts = self.backend.artifacts(report["job_id"])
        pred = Path(arts["output_dir"]) / "predictions.jsonl"
        pred.write_bytes(pred.read_bytes().replace(b"The answer is -1", b"The answer is 0"))
        self.assertTrue(FindWeaknesses().check(ctx, {"failure_report": ref}))
        # The dev split's check catches a dev row moved into train_rest.
        sctx = self.split_ctx
        dev = self.proj.read_artifact(split["dev_set"])
        rest = self.proj.read_artifact(split["train_rest"])
        moved = {**rest, "rows": rest["rows"] + dev["rows"][:1], "n": rest["n"] + 1}
        bad = {"train_rest": self.proj.write_artifact("split_dev", "train_rest", moved, SCHEMA_TRAIN_PART),
               "dev_set": split["dev_set"]}
        self.assertEqual({p.rule for p in SplitDev().check(sctx, bad)}, {"TXT-6"})

    def test_failed_job_refused(self):
        self.gen_mode = "fail"
        with self.assertRaises(Refused) as cm:
            self.weaknesses(rows_for(100))
        self.assertRule(cm, "TXT-6", "ended failed")


if __name__ == "__main__":
    unittest.main()
