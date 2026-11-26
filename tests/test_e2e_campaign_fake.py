"""A self-rewriting campaign of three rounds with this pack's round pipeline (`campaign-round.yaml`), end to end on the
CPU through gatedtrain's command line (the pattern of `test_e2e_fake.py` and of gatedtrain's
`tests/test_an_campaign_e2e.py`).

Needs a gatedtrain source checkout with campaigns (0.8.0; its test harness is not in the wheel): `GATEDTRAIN_SRC`
names it, and the test skips when it is unset. That variable is the pack's existing CI workaround for gatedtrain's
test harness (`tests/_keeper.py`, `tests/fixtures/ainative/run_cli.py`), not a design: the CI checkout of gatedtrain
at a release tag is where it points.

What is real: every person's step and every stage is a subprocess of `fake_cli.py --json ...` (gatedtrain's real
command line with this pack's real entry points): `campaign create` (the target file, a regression set made by
this pack's own converter, scorer `mc_letter`, and `--deployment` with the file the pack's
`gatedtrain-pack-text-gsm8k-deployment` prints: the sampled round decoding), `confirm` (its sentence names the sampled
decoding, the temperature and the seeds), `approve`, `round-open`, `project create` / `project plan`
/ `project run` of each round project inside the campaign directory, `campaign status`, `close`, `report` and
`verify`. The keeper is a real gatedtrain keeper process (`KeeperProcess`, same user): it seals S, C and R, keeps
model_0, gives the chain head (`campaign_round_base`, read by `KeeperTrust.chain_head` in `gsm8k_use_chain_head`),
scores, gates, runs each round's regression check from `report`, closes and signs. Every pack stage of the round
pipeline runs its real code (split, chain-head search by sha256, error analysis, targeted set, recipe, smoke checks,
LoRA hand-off). The batch generator that runs in the keeper's and the backend's containers is the real
`generate_vllm.py` file the container gets (its sampler check, `build_prompt` with the multiple-choice sentinel, its
predictions writer); the scorers are the pack's (`gsm8k_answer`, `mc_letter`).

What is fake (no Docker, GPU, network or model): the containers run on gatedtrain's `FakeRuntime`; the training jobs
are played by `_pack_fakes.play_lora_training` (the script's own `save_lora_outputs` on a fake trainer: `adapter/`
and `merged/` with placeholder bytes); inside the generator, `vllm` is `_pack_fakes.oracle_vllm`, whose answers
follow a fixed rule by the model's lineage (`_pack_fakes` ORACLE): model_0 (generation 0), round 1's candidate
(generation 1: better on S, slightly better on R) and round 2's candidate (generation 2: better on S than round 1's,
much worse on R). The keeper's eval venv and the training runtime are stand-in files; `nvidia-smi` and `docker` are
trip wires. As in `test_e2e_fake.py`, the runtime directory is the host file's `[packs.text-gsm8k] runtime_dir` and the
eval interpreter the keeper's `--eval-python`: neither deprecated variable is set, so stderr stays empty.

Decoding: the keeper pins the sampled deployment at create; every round registers it (the keeper's stored
registration is checked), the keeper's arms and the dev jobs run the generator's sampled path (one pass per seed, the
seed passed with the requests; the oracle's wording differs by seed), the closing report names it, and round 1's
registration sent again with the greedy deployment is refused by the keeper's pin (AN-8).

The rounds: round 1 passes on S and R holds (accepted, the head moves to its candidate); round 2 trains on round 1's
candidate, passes on S but regresses on R (not accepted, the head stays); round 3 again starts from round 1's
candidate (not round 2's) and is not accepted for the same reason; the close tests round 1's candidate against
model_0 on C and R (PASS). `campaign verify` exits 1 for the same-user keeper alone (gatedtrain's own exit mapping,
`campaign_exit_ok`, as in gatedtrain's campaign e2e). Every command's stderr is empty, and no sealed input (S, C or
R) appears in any output, file of the campaign directory, backend output, fake daemon state or keeper log.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

from gatedtrain.ext import launch
from gatedtrain.testing.fake_runtime import FakeRuntime

from gatedtrain_pack_text_gsm8k import adapter, generate_vllm, job, regression, scenario, stages
from _pack_fakes import SAMPLE_MARK, SIX, model_generation
from fake_cli import GENERATOR_LOG_ENV, LABELS_ENV
from test_e2e_fake import SRC_ENV, TREE, TRIPWIRE, WRAPPER, base_env, gatedtrain_src, load_keeper_harness

EXIT_OK, EXIT_NOT_PASS = 0, 1
KEEPER_IMAGE = "sha256:" + "2" * 64
ROUND_MARGIN = 0.05
TARGET_ROWS = 6380              # the smallest target file a campaign at the default round MDE takes (AN-6)
REGRESSION_ROWS = regression.MIN_ROWS
JOB_STAGES = ("find_weaknesses", "smoke", "update_lora")
ROUND_STAGES = ("intake_seal", "split_dev", "use_chain_head", "preregister", "find_weaknesses", "empty_replay",
                "build_targeted_train_set", "write_recipe", "smoke", "update_lora", "evaluate_sealed", "gate",
                "report")
TARGET_ID = re.compile(r"C[0-9]{5}x")           # every target row's input starts with its own id
REGRESSION_ID = re.compile(r"M[0-9]{5}r")       # every regression question starts with its own id
ANY_ID = re.compile(r"[CM][0-9]{5}[xr]")


def target_rows() -> list[dict]:
    """GSM8K-like rows `{input, label}`: seven in ten labels below 100, two in ten 100-999, one in ten 1000 or more
    (the oracle's model_0 answers only labels below 100, round 1's candidate those below 1000)."""
    out = []
    for i in range(TARGET_ROWS):
        k = i % 10
        if k < 7:
            a, b = 2 + i % 40, 3 + (i // 40) % 50
        elif k < 9:
            a, b = 100 + i % 400, i % 300
        else:
            a, b = 1000 + i % 500, i % 700
        out.append({"input": f"C{i:05d}x: Ann has {a} apples and buys {b} more. How many apples does she have now?",
                    "label": str(a + b)})
    return out


def regression_source() -> list[dict]:
    """A synthetic multiple-choice source in the converter's layout (question, four choices, answer 0-3)."""
    return [{"question": f"M{i:05d}r: Which word was listed for entry {i}?",
             "choices": [f"alpha {i}", f"beta {i}", f"gamma {i}", f"delta {i}"], "answer": i % 4}
            for i in range(REGRESSION_ROWS)]


def jsonl(rows: list[dict]) -> str:
    return "".join(json.dumps(r) + "\n" for r in rows)


def files_of(record: dict) -> list[list[str]]:
    return sorted([Path(f["path"]).name, f["sha256"]] for f in record["files"])


@unittest.skipUnless(sys.platform == "linux", "the keeper is Linux only (Unix socket, SO_PEERCRED)")
class CampaignEndToEndTest(unittest.TestCase):
    def setUp(self) -> None:
        src = gatedtrain_src()
        if src is None:
            self.skipTest(f"{SRC_ENV} is unset: the end to end needs gatedtrain's test harness from a source checkout")
        if not (src / "src" / "gatedtrain" / "ainative" / "campaign_client.py").is_file():
            self.fail(f"{SRC_ENV} does not name a gatedtrain source checkout with campaigns (0.8.0)")
        if os.getuid() == 0 or os.getgid() in launch.docker_socket_gids():
            why = "the backend runs no container as root or in a group that owns a Docker socket"
            if os.environ.get("GATEDTRAIN_REQUIRE_CONTAINER_USER"):
                self.fail(f"GATEDTRAIN_REQUIRE_CONTAINER_USER is set, but {why}")
            self.skipTest(why)
        keeper_mod = load_keeper_harness(src)

        # Beside this file, not under /tmp: the job's identity mounts may not lie under its /tmp tmpfs.
        self.tmp = Path(os.path.realpath(tempfile.mkdtemp(prefix="tmp-campaign-e2e-", dir=Path(__file__).parent)))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        os.chmod(self.tmp, 0o755)
        self.work, self.out_root = self.tmp / "work", self.tmp / "out"
        self.runtime, self.python = self.tmp / "runtime", self.tmp / "python"
        self.eval_tree, self.person = self.tmp / "eval-tree", self.tmp / "person"
        for d in (self.work, self.out_root, self.runtime / ".venv" / "bin", self.python / TREE / "bin",
                  self.eval_tree / "venv" / "bin", self.person):
            d.mkdir(parents=True, exist_ok=True)
        for d in (self.work, self.out_root):
            d.chmod(0o755)
        interp = self.python / TREE / "bin" / "python3.12"
        interp.write_text("fake interpreter")
        (self.runtime / ".venv" / "bin" / "python").symlink_to(interp)
        (self.runtime / ".venv" / "pyvenv.cfg").write_text(f"home = {self.python / TREE / 'bin'}\n")
        shutil.copyfile(job.LOCK_FILE, self.runtime / "uv.lock")
        self.eval_python = self.eval_tree / "venv" / "bin" / "python"
        self.eval_python.write_text("fake eval interpreter")
        host_file = self.tmp / "host.toml"
        host_file.write_text(f'rootless = true\n[packs.{adapter.PACK}]\nruntime_dir = "{self.runtime}"\n')
        self.fake, self.keeper_fake = self.tmp / "fake-backend", self.tmp / "fake-keeper"
        self.fake.mkdir()
        self.keeper_fake.mkdir()
        self.mark = self.tmp / "tripwire.log"
        tripwire = self.tmp / "bin"
        tripwire.mkdir()
        for name in ("docker", "nvidia-smi"):
            (tripwire / name).write_text(TRIPWIRE.format(mark=self.mark))
            (tripwire / name).chmod(0o755)

        # The person's files, outside the campaign directory: the target data, the regression source and the start
        # model directory (exactly the six deployable files; the oracle reads model_0 as generation 0).
        self.target = self.person / "target.jsonl"
        self.target.write_text(jsonl(target_rows()), encoding="utf-8")
        self.start_dir = self.person / "start-model"
        self.start_dir.mkdir()
        for name in SIX:
            (self.start_dir / name).write_text(f"model_0 {name}\n")
        (self.start_dir / "config.json").write_text(json.dumps({"architectures": [stages.ARCHITECTURE]}))
        self.labels = self.tmp / "oracle-labels.jsonl"          # the oracle's answer key: target and R rows
        self.gen_log = self.tmp / "generator-log.jsonl"

        path = f"{tripwire}{os.pathsep}{os.environ.get('PATH', os.defpath)}"
        common = {SRC_ENV: str(src), "PATH": path, LABELS_ENV: str(self.labels), GENERATOR_LOG_ENV: str(self.gen_log)}
        env = base_env()
        env.update(common)
        env.update({launch.ENV_HOST_WORK: str(self.work), launch.ENV_OUTPUT_ROOT: str(self.out_root),
                    launch.ENV_HOST_CONFIG: str(host_file), "GATEDTRAIN_TEST_BACKEND_RUNTIME": f"fake:{self.fake}"})
        self.env = env
        self.outputs: list[str] = []
        self._n = 0

        raw = yaml.safe_load(scenario.ROUND_PIPELINE.read_text())
        refs = {s["name"]: s for s in raw["stages"]}
        for name in JOB_STAGES:
            refs[name]["params"].update(image=job.IMAGE, runtime_dir=str(self.runtime), python_dir=str(self.python))
        self.pipeline = self.person / "campaign-round.yaml"
        self.pipeline.write_text(yaml.safe_dump(raw, sort_keys=False))

        sock_dir = self.tmp / "dockerd"
        sock_dir.mkdir(mode=0o700)
        os.chmod(sock_dir, 0o700)
        (sock_dir / "docker.sock").write_bytes(b"")
        self.kp = keeper_mod.KeeperProcess(
            env={**common, "GATEDTRAIN_TEST_KEEPER_RUNTIME": f"fake:{KEEPER_IMAGE}:{self.keeper_fake}"},
            args=["--inference-image", KEEPER_IMAGE, "--docker-host", f"unix://{sock_dir / 'docker.sock'}",
                  "--eval-tree", str(self.eval_tree), "--eval-python", str(self.eval_python)])
        self.kp.__enter__()
        self.addCleanup(self.kp.__exit__, None, None, None)
        self.addCleanup(self.assert_no_tripwire)

    def assert_no_tripwire(self) -> None:
        self.assertFalse(self.mark.exists(), self.mark.read_text() if self.mark.exists() else "")

    # the command line ---------------------------------------------------------------------------------------------
    def run_cmd(self, argv: list[str]) -> subprocess.CompletedProcess:
        proc = subprocess.run(argv, cwd=self.tmp, env=self.env, capture_output=True, text=True, timeout=600)
        self.outputs += [proc.stdout, proc.stderr]
        return proc

    def cli(self, *args: str, expect: int | None = EXIT_OK) -> dict:
        proc = self.run_cmd([sys.executable, str(WRAPPER), "--json", *args])
        where = f"{args!r}\nstdout: {proc.stdout[-3000:]}\nstderr: {proc.stderr[-3000:]}"
        self.assertEqual(proc.stderr, "", where)
        self.assertEqual(proc.stdout.count("\n"), 1, where)
        doc = json.loads(proc.stdout)
        self.assertEqual((doc["schema"], doc["exit"]), ("gatedtrain.cli_result", proc.returncode), where)
        if expect is not None:
            self.assertEqual(proc.returncode, expect, where)
        return doc

    def decision(self, doc: dict) -> str:
        self._n += 1
        path = self.tmp / f"decision-{self._n}.json"
        path.write_text(json.dumps(doc))
        return str(path)

    @staticmethod
    def read(root: Path, rel: str) -> dict:
        return json.loads((root / rel).read_text())

    def deployment_file(self) -> Path:
        """The round deployment through the pack's own command (the console script's module), written to a file
        for `campaign create --deployment`, as the README tells the person."""
        proc = self.run_cmd([sys.executable, "-m", "gatedtrain_pack_text_gsm8k.deployment"])
        self.assertEqual((proc.returncode, proc.stderr), (0, ""), proc.stdout)
        path = self.person / "round-deployment.json"
        path.write_text(proc.stdout, encoding="utf-8")
        self.assertEqual(json.loads(proc.stdout), stages.round_deployment())
        return path

    def convert_regression(self) -> Path:
        """The regression set through the pack's own converter (the console script's module), with the source's
        sha256 recorded first, as the owner would."""
        src = self.person / "mc-source.jsonl"
        src.write_text(jsonl(regression_source()), encoding="utf-8")
        dst = self.person / "regression.jsonl"
        sha = hashlib.sha256(src.read_bytes()).hexdigest()
        proc = self.run_cmd([sys.executable, "-m", "gatedtrain_pack_text_gsm8k.regression", "--src", str(src),
                             "--dst", str(dst), "--expect-sha256", sha])
        self.assertEqual((proc.returncode, proc.stderr), (0, ""), proc.stdout)
        summary = json.loads(proc.stdout)
        self.assertEqual((summary["rows"], summary["sha256_checked"], summary["refused_total"]),
                         (REGRESSION_ROWS, True, 0))
        return dst

    # one round ----------------------------------------------------------------------------------------------------
    def round(self, croot: Path, n: int, head: list[list[str]], source: str) -> Path:
        """Approve and open round n, then run its project (inside the campaign directory) through the round pipeline.
        `head` is the chain head the keeper must give; `source` the place `use_chain_head` must find its bytes in."""
        self.assertEqual(self.cli("campaign", "approve", str(croot), "--yes")["data"]["round"], n)
        proj = croot / f"round{n}"
        # the goal names the round: a project's id hashes its document, whose time has one-second resolution
        self.cli("project", "create", str(proj), "--goal", f"gsm8k final answers, campaign round {n}", "--data",
                 str(self.target), "--pipeline", str(self.pipeline), "--gpu-hours", "4", "--keeper",
                 str(self.kp.socket))
        doc = self.cli("campaign", "round-open", str(croot), "--project", str(proj))
        self.assertEqual((doc["data"]["round"], sorted(doc["data"]["start_files"])), (n, head))
        decisions = {"intake_seal": {"accept_inconclusive": True},
                     "preregister": {"metric_confirmed": True, "scorer": scenario.SCORER, "margin": ROUND_MARGIN}}
        for ref in ROUND_STAGES:
            if ref == "use_chain_head":         # the plan asks the keeper's chain head and names where the bytes are
                plan = self.cli("project", "plan", str(proj), ref)
                self.assertIn(f"found in {source}, copied", json.dumps(plan["data"]))
            extra = ["--decision", self.decision(decisions[ref])] if ref in decisions else []
            # gatedtrain's exit mapping: `run gate` exits 0 on PASS only, and a round project's gate result carries
            # no status by design (the agent sees only the accepted bit), so it exits 1
            self.cli("project", "run", str(proj), ref, *extra, expect=EXIT_NOT_PASS if ref == "gate" else EXIT_OK)
            if ref == "use_chain_head":
                self.assertIn("sampled decoding (temperature 0.7, seeds 11, 12, 13, 14), as the campaign's records "
                              "show; the keeper enforces the pin (AN-8)", json.dumps(plan["data"]))
            if ref == "preregister":
                self.assert_registered_sampled(proj, mutate=n == 1)
        base = self.read(proj, "stages/use_chain_head/base.json")
        self.assertEqual(files_of(base), head)
        return proj

    def assert_registered_sampled(self, proj: Path, *, mutate: bool) -> None:
        """The keeper's stored registration of the round names the sampled deployment (the sampler, seeds 11-14 and
        four samples per item), valid without the greedy allowance. With `mutate`, the same registration with the
        greedy deployment, sent to the keeper directly as a round 1 that tried to register greedy decoding, is refused
        by the campaign's pin (AN-8, the sampler's `decoding` field first) and stores nothing."""
        from gatedtrain.errors import Refused
        from gatedtrain.registration import check_contents

        pid = self.read(proj, "trust/keeper.json")["project_id"]
        digest = self.read(proj, "stages/preregister/registration.json")["hash"]
        reg = self.kp.client.call("registration", pid, {"hash": digest})["registration"]
        self.assertEqual((reg["sampler"], reg["clause"]["eval_seeds"], reg["clause"]["samples_per_item"]),
                         (stages.SAMPLED_SAMPLER, stages.SAMPLED_SEEDS, len(stages.SAMPLED_SEEDS)))
        self.assertEqual(check_contents(reg, greedy_allowed=False), [])
        if not mutate:
            return
        greedy, seeds = stages.DECODINGS["greedy"]
        bad = {**reg, "sampler": dict(greedy),
               "clause": {**reg["clause"], "eval_seeds": list(seeds), "samples_per_item": len(seeds)}}
        self.assertEqual(check_contents(bad, greedy_allowed=True), [])         # a valid greedy registration
        with self.assertRaises(Refused) as cm:
            self.kp.client.call("register", pid, {"registration": bad})
        self.assertEqual([(p.rule, p.field) for p in cm.exception.problems],
                         [("AN-8", "registration.sampler.decoding")])
        self.assertEqual(self.kp.client.call("latest_registration", pid, {}), digest)

    def status(self, croot: Path) -> dict:
        return self.cli("campaign", "status", str(croot))["data"]

    # the end to end -----------------------------------------------------------------------------------------------
    def test_two_rounds_through_fake_keeper(self) -> None:
        reg = self.convert_regression()
        self.labels.write_text(self.target.read_text(encoding="utf-8") + reg.read_text(encoding="utf-8"),
                               encoding="utf-8")
        reg_rows = [json.loads(x) for x in reg.read_text(encoding="utf-8").split("\n") if x]
        self.assertTrue(all(r["input"].startswith(generate_vllm.MC4_SENTINEL + "\n") for r in reg_rows))

        croot = self.tmp / "campaign"
        deployment = self.deployment_file()
        doc = self.cli("campaign", "create", str(croot), "--keeper", str(self.kp.socket), "--data", str(self.target),
                       "--scorer", scenario.SCORER, "--round-margin", str(ROUND_MARGIN), "--start-model",
                       str(self.start_dir), "--max-rounds", "3", "--regression-data", str(reg), "--regression-name",
                       "mc", "--regression-scorer", scenario.MC_SCORER, "--deployment", str(deployment))
        d = doc["data"]
        self.assertEqual((d["state"], d["n_sealed_each"]), ("awaiting_confirmation", TARGET_ROWS // 4))
        self.assertEqual([(r["name"], r["scorer"], r["n_sealed"]) for r in d["regression"]],
                         [("mc", scenario.MC_SCORER, REGRESSION_ROWS // 2)])
        pinned = {**stages.round_deployment(), "samples_per_item": len(stages.SAMPLED_SEEDS)}
        self.assertEqual(d["deployment"], pinned)
        # the person's confirmation sentence names the decoding mode, the temperature and the seeds
        sentence = self.cli("campaign", "confirm", str(croot), "--yes")["data"]["sentence"]
        for words in ("sampled decoding (temperature 0.7, top_p 1, at most 1,024 new tokens, 4 samples per item "
                      "under seeds 11, 12, 13, 14)", "an estimate of the expected score under this sampler"):
            self.assertIn(words, sentence)
        status = self.status(croot)
        self.assertEqual(status["state"], "open")
        start = sorted([n, "sha256:" + hashlib.sha256((self.start_dir / n).read_bytes()).hexdigest()] for n in SIX)
        self.assertEqual(sorted(status["chain_head"]), start)

        # round 1: the chain head is model_0, found in the start model directory; better on S, R holds: accepted
        p1 = self.round(croot, 1, start, "the start model directory")
        cand1 = self.read(p1, "stages/update_lora/model.json")
        self.assertEqual(model_generation(Path(cand1["files"][0]["path"]).parent), 1)
        report1 = self.cli("project", "report", str(p1))["data"]["report"]
        self.assertEqual((report1["round"], report1["accepted"]), (1, True))
        status = self.status(croot)
        self.assertEqual(status["rounds"], [{"n": 1, "state": "settled", "accepted": True}])
        self.assertEqual(sorted(status["chain_head"]), files_of(cand1))

        # round 2: the chain head is round 1's candidate, whose bytes only round 1's model reference lists; the new
        # candidate is better on S but regresses on R: not accepted, the head stays
        p2 = self.round(croot, 2, files_of(cand1), "round project round1")
        base2 = self.read(p2, "stages/use_chain_head/base.json")
        self.assertEqual(files_of(base2), files_of(cand1))                 # round 2's base is round 1's candidate
        for f in base2["files"]:
            self.assertEqual("sha256:" + hashlib.sha256(Path(f["path"]).read_bytes()).hexdigest(), f["sha256"])
        cand2 = self.read(p2, "stages/update_lora/model.json")
        self.assertEqual(model_generation(Path(cand2["files"][0]["path"]).parent), 2)
        report2 = self.cli("project", "report", str(p2), expect=EXIT_NOT_PASS)["data"]["report"]
        self.assertEqual((report2["round"], report2["accepted"]), (2, False))
        status = self.status(croot)
        self.assertEqual(status["rounds"], [{"n": 1, "state": "settled", "accepted": True},
                                            {"n": 2, "state": "settled", "accepted": False}])
        self.assertEqual(sorted(status["chain_head"]), files_of(cand1))

        # round 3 after the rejected round: its base is round 1's candidate again (never round 2's), its bytes found
        # in round 1's model reference; it regresses on R as round 2 did: not accepted, the head stays
        p3 = self.round(croot, 3, files_of(cand1), "round project round1")
        base3 = self.read(p3, "stages/use_chain_head/base.json")
        self.assertEqual(files_of(base3), files_of(cand1))
        self.assertNotEqual(files_of(base3), files_of(cand2))
        report3 = self.cli("project", "report", str(p3), expect=EXIT_NOT_PASS)["data"]["report"]
        self.assertEqual((report3["round"], report3["accepted"]), (3, False))
        status = self.status(croot)
        self.assertEqual([(r["n"], r["accepted"]) for r in status["rounds"]], [(1, True), (2, False), (3, False)])
        self.assertEqual(sorted(status["chain_head"]), files_of(cand1))

        # the failure reports: round 1 targets the labels model_0 misses, round 2 those round 1's candidate misses
        fr1 = self.read(p1, "stages/find_weaknesses/failure_report.json")
        fr2 = self.read(p2, "stages/find_weaknesses/failure_report.json")
        self.assertEqual(sorted(fr1["targets"]), ["answer_magnitude=100-999", "answer_magnitude=ge1000"])
        self.assertEqual(fr2["targets"][0], "answer_magnitude=ge1000")
        for p in (p1, p2):
            mix = self.read(p, "stages/build_targeted_train_set/train_set.json")["mix"]
            self.assertGreater(mix["n_target"], 0)

        # the generator: every run used the real generate_vllm.py; the keeper's runs scored R items with the letter
        # prompt (sentinel) and S/C items with the math prompt, the dev runs only math items
        log = [json.loads(x) for x in self.gen_log.read_text(encoding="utf-8").split("\n") if x]
        # the keeper's arms and the dev jobs decode with the round decoding (sampled: one pass per seed, the seed
        # passed with the requests, default batching)
        self.assertFalse([e for e in log if e["greedy_engine"]])
        self.assertEqual({(e["temperature"], e["seed"]) for e in log}, {(0.7, s) for s in stages.SAMPLED_SEEDS})
        self.assertTrue(any(e["mc"] > 0 and e["math"] == 0 for e in log))
        self.assertTrue(any(e["math"] > 0 and e["mc"] == 0 for e in log))
        self.assertEqual({e["generation"] for e in log}, {0, 1, 2})
        # the dev jobs: one sampled pass under the first round seed, whose answers carry that seed's wording
        for fr in (fr1, fr2):
            self.assertEqual((fr["decoding"], fr["seed"], fr["sampler"]), ("sampled", 11, stages.SAMPLED_SAMPLER))
        dev_out = sorted(self.out_root.rglob("predictions.jsonl"))
        self.assertEqual(len(dev_out), 3)
        for path in dev_out:
            lines = [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x]
            self.assertEqual({x["seed"] for x in lines}, {stages.DEV_SEED})
            self.assertTrue(all(x["prediction"].startswith(SAMPLE_MARK.format(seed=stages.DEV_SEED)) for x in lines))

        # close: round 1's candidate against model_0 on C and R
        final = self.person / "final.json"
        final.write_text(json.dumps(cand1))
        baseline = self.person / "baseline.json"
        baseline.write_text(json.dumps(self.read(p1, "stages/use_chain_head/base.json")))
        rep = self.cli("campaign", "close", str(croot), "--final", str(final), "--baseline",
                       str(baseline))["data"]["report"]
        self.assertEqual((rep["headline"], rep["regression_guard"]), ("PASS", "checked"))
        self.assertEqual((rep["decoding"]["deployment"], rep["decoding"]["pinned_by"]), (pinned, "confirmation"))
        self.assertTrue(rep["decoding"]["text"].startswith("decoding: sampled, temperature 0.7"))
        self.assertEqual([(r["round"], r["state"], r["accepted"], r["not_accepted_by"]) for r in rep["rounds"]],
                         [(1, "passed", True, None), (2, "passed", False, "regression"),
                          (3, "passed", False, "regression")])
        self.assertIs(rep["closing"]["c"]["passed"], True)
        self.assertEqual([(r["name"], r["held"]) for r in rep["closing"]["regression"]], [("mc", True)])
        self.assertEqual(rep["final"]["files"], files_of(cand1))
        self.assertEqual(self.cli("campaign", "report", str(croot))["data"]["report"], rep)
        self.assertEqual(self.status(croot)["state"], "closed")

        # verify: every round project found and verified. The keeper runs as the test user, so the report states the
        # same-user guarantee of gatedtrain 0.7 and later (AN-27: the procedure was followed, the data not sealed) and
        # the exit is 1 for that reason alone (gatedtrain's `campaign_exit_ok`).
        from gatedtrain.ainative import signing
        from gatedtrain.ainative.keeper import modes, texts
        from gatedtrain.ainative.verify import SAME_USER_RECORDS
        from gatedtrain.ainative.verify_campaign import campaign_exit_ok
        pem = self.kp.client.call("hello", None, {})["public_pem"].encode("ascii")
        fp = signing.fingerprint(signing.load_public_pem(pem))
        doc = self.cli("campaign", "verify", str(croot), "--fingerprint", fp, expect=EXIT_NOT_PASS)
        out = doc["data"]
        self.assertEqual(doc["problems"], [])
        self.assertEqual((out["anchor"], out["headline"], out["rounds"]), ("fingerprint", "PASS", 3))
        self.assertEqual((out["projects_verified"], out["projects_not_found"]), ([1, 2, 3], []))
        self.assertEqual(out["report_guarantees"], [texts.KEEPER_OWNER_RUN_GUARANTEE])
        # gatedtrain 0.8 reads the mode from every signed record as well (the effective mode, the receipts' modes, each
        # round project's warning): all of them state same-user and nothing else, so with every mode statement
        # separate-user instead the same output would exit 0.
        self.assertEqual(out["effective_mode"], modes.SAME_USER)
        self.assertEqual(out["round_warnings"], [{"round": r, "warnings": [SAME_USER_RECORDS]} for r in (1, 2, 3)])
        self.assertFalse(campaign_exit_ok(out))
        self.assertTrue(campaign_exit_ok({**out, "report_guarantees": [texts.KEEPER_GUARANTEE],
                                          "effective_mode": modes.SEPARATE_USER, "round_warnings": [],
                                          "receipt_modes": [modes.SEPARATE_USER]}))
        doc = self.cli("campaign", "verify", str(croot), "--keeper", str(self.kp.socket), expect=EXIT_NOT_PASS)
        self.assertEqual(doc["problems"], [])

        # the jobs ran on the fake backend only: per round the dev generation, the LoRA smoke and the LoRA update
        runs = FakeRuntime(state_dir=self.fake).runs
        self.assertEqual(len(runs), 9)
        for spec in runs:
            self.assertEqual((spec.image, spec.network), (job.IMAGE, "none"))
        self.assertEqual(sum("--lora-rank" in r.argv for r in runs), 6)
        self.assert_no_sealed_input(croot)

    def assert_no_sealed_input(self, croot: Path) -> None:
        """No sealed input (S, C or R, from the keeper's sealed sets) in any CLI output, file of the campaign
        directory (round projects, job logs and records included), backend output, host work directory, fake daemon
        state or the keeper's log. Every input carries its own id, so a hit is any sealed id in any text."""
        sealed: set[str] = set()
        sets = sorted((self.kp.state / "sets").glob("*/items.json"))
        for items in sets:
            for item in json.loads(items.read_bytes()):
                sealed.update(ANY_ID.findall(item["input"])[:1])
        # self-check: the scan finds a sealed id in known-positive texts (a sentence, and the keeper's sealed sets)
        one = sorted(sealed)[0]
        self.assertEqual(sealed.intersection(ANY_ID.findall(f"see {one}, then {one}0 and x{one}y")), {one})
        for items in sets:
            self.assertTrue(sealed.intersection(ANY_ID.findall(items.read_text(encoding="utf-8"))), items)
        self.assertGreaterEqual(len({s for s in sealed if TARGET_ID.fullmatch(s)}), TARGET_ROWS // 2)
        self.assertGreaterEqual(len({s for s in sealed if REGRESSION_ID.fullmatch(s)}), REGRESSION_ROWS // 2)
        seen = {f"output {i}": t for i, t in enumerate(self.outputs)}
        seen["keeper log"] = self.kp.output()
        files = [p for d in (croot, self.out_root, self.fake, self.keeper_fake, self.work) for p in d.rglob("*")]
        self.assertTrue(any(p.name == "attempt-1.log" for p in files))
        for path in files:
            if path.is_file():
                seen[str(path.relative_to(self.tmp))] = path.read_text(encoding="utf-8", errors="replace")
        self.assertGreater(len(seen), 100)
        for where, text in seen.items():
            hits = sealed.intersection(ANY_ID.findall(text))
            self.assertEqual(hits, set(), f"{where} holds sealed inputs")


if __name__ == "__main__":
    unittest.main()
