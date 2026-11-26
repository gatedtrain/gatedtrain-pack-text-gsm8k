"""The chain-head base stage (`gsm8k_use_chain_head`, design 5.3): a campaign round's base model is the keeper's chain
head, its bytes found by name and sha256 in the campaign root's start-model hint or in an earlier round project's model
references, copied for the keeper as `gsm8k_choose_task_and_base` copies a base.

The keeper is a stand-in trust object whose `chain_head()` answers what gatedtrain's `KeeperTrust.chain_head` answers
(`[{name, sha256}]`); the campaign root is a directory holding the binding files `CampaignTrust` reads (`campaign.json`,
`keeper.pub`, `setup.json`). The backend is gatedtrain's `LocalBackend` on `FakeRuntime` (test_stages.py's layout); no
job runs, no Docker, no GPU, no network.
"""

import copy
import hashlib
import os
import shutil
import stat
from pathlib import Path
from unittest import mock

from gatedtrain.ainative import signing
from gatedtrain.ainative.backend import LocalBackend
from gatedtrain.ainative.campaign_client import BINDING, BINDING_SCHEMA, PUBLIC_KEY, RECORDS, SETUP, SETUP_SCHEMA
from gatedtrain.ainative.pipeline import PipelineSpec, StageRef, pipeline_problems
from gatedtrain.ainative.project import create_project
from gatedtrain.ainative.stage import builtin_stages
from gatedtrain.ainative.trust_stages import SCHEMA_DEPLOYMENT, SCHEMA_MODEL_REF
from gatedtrain.canonical import canonical_json
from gatedtrain.errors import Problem, Refused

from _pack_fakes import SIX
from gatedtrain_pack_text_gsm8k import stages
from gatedtrain_pack_text_gsm8k.stages import UseChainHead
from test_stages import CLOCK, _Layout, mode

CAMPAIGN_ID = "sha256:" + "c" * 64


def sha(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def write_model(d: Path, mark: str) -> list[dict]:
    """The six deployable files of a model holding `<mark> <name>`; the keeper's form `[{name, sha256}]`."""
    d.mkdir(parents=True, exist_ok=True)
    out = []
    for name in SIX:
        data = f"{mark} {name}\n".encode()
        (d / name).write_bytes(data)
        os.chmod(d / name, 0o644)
        out.append({"name": name, "sha256": sha(data)})
    return out


class FakeKeeper:
    """`ctx.trust` of a round project: `chain_head()` as gatedtrain's `KeeperTrust.chain_head` (K15)."""

    def __init__(self, head=None, refuse: Refused | None = None):
        self.head, self.refuse, self.calls = head, refuse, 0

    def chain_head(self):
        self.calls += 1
        if self.refuse is not None:
            raise self.refuse
        return copy.deepcopy(self.head)


class ChainLayout(_Layout):
    """A campaign root (binding, key copy, setup record with the start-model hint) holding the round project, whose
    backend writes under the layout's output root."""

    def setUp(self):
        super().setUp()
        self.croot = self.tmp / "campaign"
        self.croot.mkdir(mode=0o700)
        keyfile = self.tmp / "keeper.key"
        signing.generate_key(keyfile)
        public = signing.load_private_key(keyfile).public_key()
        (self.croot / PUBLIC_KEY).write_bytes(signing.public_pem(public))
        (self.croot / BINDING).write_bytes(canonical_json({
            "schema": BINDING_SCHEMA, "schema_version": 1, "socket": str(self.tmp / "keeper.sock"),
            "fingerprint": signing.fingerprint(public), "campaign_id": CAMPAIGN_ID}))
        self.start = self.tmp / "start-model"
        self.start_files = write_model(self.start, "start")
        self.write_setup(self.start)
        self.data = self.tmp / "data.jsonl"
        self.round_project(1)

    def write_setup(self, start_dir):
        doc = {"schema": SETUP_SCHEMA, "schema_version": 1, "campaign_id": CAMPAIGN_ID}
        if start_dir is not None:
            doc["start_model_dir"] = str(start_dir)
        (self.croot / SETUP).write_bytes(canonical_json(doc))

    def round_project(self, n, root=None):
        """The round project `round<n>` inside the campaign root (the round number in the goal, K12 G2) and its
        backend; it becomes the layout's project."""
        root = root or self.croot / f"round{n}"
        self.proj = create_project(root, goal=f"campaign round {n}", data=self.data, pipeline="campaign-round.yaml",
                                   budget={"gpu_hours": 10.0, "llm_usd": 0})
        self.backend = LocalBackend(self.proj, self.rt, host=self.cfg, sleep=lambda s: None, clock=lambda: CLOCK)
        return self.proj

    def model_ref(self, proj, stage, files, label="candidate"):
        """A model reference artifact in `proj` listing `files` (`[(path, sha256)]`)."""
        rec = {"schema": SCHEMA_MODEL_REF, "schema_version": 1, "generator": stages.GENERATOR, "label": label,
               "files": [{"path": str(p), "sha256": s} for p, s in files]}
        return proj.write_artifact(stage, "model", rec, SCHEMA_MODEL_REF)

    def ctx(self, ref="use_chain_head", inputs=None, params=None, *, gpu=False, planning=False, trust=None):
        c = super().ctx(ref, inputs or {}, params, gpu=gpu, planning=planning)
        c.trust = trust
        return c

    def use(self, head, params=None):
        ctx = self.ctx(trust=FakeKeeper(head), params=params)
        return ctx, UseChainHead().run(ctx, {})

    def base_dir(self) -> Path:
        return self.out_root / f"gatedtrain-{self.backend.project_hex()[:12]}" / stages.BASE_DIR

    def assertNoBase(self):
        self.assertFalse((self.proj.root / "stages" / "use_chain_head").exists())
        d = self.base_dir()
        self.assertEqual(sorted(os.listdir(d)) if d.exists() else [], [])


class DeclarationTests(ChainLayout):
    def test_declarations(self):
        c = UseChainHead
        self.assertEqual(c.name, "gsm8k_use_chain_head")
        self.assertEqual(c.inputs, {})
        self.assertEqual(c.outputs, {"deployment": SCHEMA_DEPLOYMENT, "base": SCHEMA_MODEL_REF})
        self.assertEqual(c.params, frozenset())
        self.assertEqual(c.needs, frozenset())
        self.assertFalse(c.trains)
        # The search bounds (stages.py, with their reasons): above Qwen3-0.6B's ~2.4 GB float32 weights, above a ~1 KB
        # model reference, above the few dozen records of a round project.
        self.assertEqual((stages.MAX_MODEL_FILE_BYTES, stages.MAX_RECORD_BYTES, stages.MAX_SCANNED_RECORDS),
                         (64 << 30, 1 << 20, 10_000))

    def test_base_comes_from_keeper_head_not_from_params(self):
        """No param names the base: the pipeline check refuses `base_model_dir` as unknown, and the stage itself
        refuses any param (a hand-built context) before it reads a file."""
        registry = {**builtin_stages(), UseChainHead.name: UseChainHead}
        spec = PipelineSpec("p", [StageRef("use_chain_head", UseChainHead.name, {"base_model_dir": str(self.start)})])
        problems = [p for p in pipeline_problems(spec, registry) if p.field.startswith("stages[0].params")]
        self.assertEqual([(p.rule, p.field) for p in problems], [("AN-4", "stages[0].params.base_model_dir")])
        self.assertIn("does not accept the param", problems[0].message)
        other = self.tmp / "agent-model"
        write_model(other, "agent")
        keeper = FakeKeeper(self.start_files)
        for planning in (True, False):
            ctx = self.ctx(trust=keeper, params={"base_model_dir": str(other)}, planning=planning)
            with self.assertRaises(Refused) as cm:
                (UseChainHead().plan if planning else lambda c: UseChainHead().run(c, {}))(ctx)
            self.assertRule(cm, "TXT-6", "params", "base_model_dir")
        self.assertNoBase()


class ChainHeadTests(ChainLayout):
    def test_round1_head_is_declared_start(self):
        """Round 1: the keeper's head is the start files declared at create; the bytes come from the start-model hint
        and are copied (mode 0644) into the backend's base-model directory, listed in DEPLOYABLE order."""
        keeper = FakeKeeper(self.start_files)
        ctx = self.ctx(trust=keeper)
        out = UseChainHead().run(ctx, {})
        base = self.proj.read_artifact(out["base"])
        self.assertEqual({k: base[k] for k in ("schema", "schema_version", "generator", "label")},
                         {"schema": SCHEMA_MODEL_REF, "schema_version": 1, "generator": stages.GENERATOR,
                          "label": "base"})
        self.assertEqual(set(base), {"schema", "schema_version", "generator", "label", "files"})
        want = {f["name"]: f["sha256"] for f in self.start_files}
        self.assertEqual([Path(f["path"]).name for f in base["files"]], list(stages.DEPLOYABLE))
        self.assertEqual({Path(f["path"]).name: f["sha256"] for f in base["files"]}, want)
        for f in base["files"]:
            p = Path(f["path"])
            self.assertEqual(p.parent, self.base_dir())
            self.assertEqual((mode(p), stat.S_ISLNK(os.lstat(p).st_mode)), (0o644, False))
            self.assertEqual(sha(p.read_bytes()), f["sha256"])
            self.assertNotEqual(p.parent, self.start)
        dep = self.proj.read_artifact(out["deployment"])
        self.assertEqual((dep["schema"], dep["sampler"], dep["eval_seeds"]),
                         (SCHEMA_DEPLOYMENT, stages.SAMPLED_SAMPLER, stages.SAMPLED_SEEDS))
        self.assertEqual(UseChainHead().check(ctx, out), [])
        self.assertEqual(keeper.calls, 1)
        # A rerun leaves identical copies as they are (same inode), as ChooseTaskAndBase does.
        ino = os.stat(base["files"][2]["path"]).st_ino
        out2 = UseChainHead().run(self.ctx(trust=keeper), {})
        self.assertEqual(out2["base"].sha256, out["base"].sha256)
        self.assertEqual(os.stat(base["files"][2]["path"]).st_ino, ino)

    def test_earlier_round_model_is_used_for_round2(self):
        """Round 2 after an accepted round 1: the head is round 1's candidate; its bytes come from round 1's model
        reference (a file the start directory also holds under the same name is used only when its hash matches)."""
        r1 = self.proj
        merged = self.tmp / "out-r1" / "merged"
        head = write_model(merged, "round1 merged")
        head[3] = self.start_files[3]                   # tokenizer.json unchanged by training
        (merged / SIX[3]).write_bytes((self.start / SIX[3]).read_bytes())
        self.model_ref(r1, "update_lora", [(merged / n, f["sha256"]) for n, f in zip(SIX, head)])
        self.round_project(2)
        ctx, out = self.use(head)
        base = self.proj.read_artifact(out["base"])
        self.assertEqual({Path(f["path"]).name: f["sha256"] for f in base["files"]},
                         {f["name"]: f["sha256"] for f in head})
        for f in base["files"]:
            self.assertEqual(sha(Path(f["path"]).read_bytes()), f["sha256"])
            self.assertEqual(Path(f["path"]).parent, self.base_dir())
        self.assertEqual(UseChainHead().check(ctx, out), [])

    def test_agent_supplied_directory_cannot_become_base(self):
        """Review Focus 2 at pack level: other bytes cannot become the base. An agent's directory as the start hint, an
        earlier round's model reference listing other files, or one that lists the keeper's hashes for other bytes:
        every case is refused and nothing is written."""
        head = write_model(self.tmp / "keeper-only", "round1 merged")      # the head's bytes exist nowhere we look
        shutil.rmtree(self.tmp / "keeper-only")
        agent = self.tmp / "agent-model"
        agent_files = write_model(agent, "agent")
        self.write_setup(agent)
        self.model_ref(self.proj, "update_lora", [(agent / f["name"], f["sha256"]) for f in agent_files])
        lying = self.tmp / "lying"
        write_model(lying, "agent again")
        self.model_ref(self.proj, "train", [(lying / f["name"], f["sha256"]) for f in head])   # keeper's hashes
        self.round_project(2)
        with self.assertRaises(Refused) as cm:
            self.use(head)
        self.assertRule(cm, "TXT-6", "chain_head", "fix")
        for f in head:
            self.assertIn(f["name"], str(cm.exception))
        self.assertNoBase()
        # The keeper's head is the agent's files only if the keeper says so: then they are used.
        ctx, out = self.use(agent_files)
        self.assertEqual(UseChainHead().check(ctx, out), [])

    def test_any_sha_mismatch_refuses_without_partial_base(self):
        changed = self.start / SIX[2]
        changed.write_bytes(b"other weights\n")
        with self.assertRaises(Refused) as cm:
            self.use(self.start_files)
        self.assertRule(cm, "TXT-6", "chain_head", SIX[2])
        self.assertNotIn(SIX[0], cm.exception.problems[0].message)
        self.assertNoBase()

    def test_missing_bytes_refuse(self):
        self.write_setup(None)                                         # a root without the hint, no earlier round
        with self.assertRaises(Refused) as cm:
            self.use(self.start_files)
        self.assertRule(cm, "TXT-6", "chain_head")
        self.assertNoBase()
        (self.start / SIX[5]).unlink()                                  # the hint, one file gone
        self.write_setup(self.start)
        with self.assertRaises(Refused) as cm:
            self.use(self.start_files)
        self.assertRule(cm, "TXT-6", SIX[5])
        self.assertNoBase()

    def test_symlinked_files_are_not_followed(self):
        real = self.tmp / "real"
        real.mkdir()
        target = self.start / SIX[0]
        shutil.move(target, real / SIX[0])
        target.symlink_to(real / SIX[0])                               # same bytes, through a link
        with self.assertRaises(Refused) as cm:
            self.use(self.start_files)
        self.assertRule(cm, "TXT-6", SIX[0])
        self.assertNoBase()
        # A linked start directory is not followed either.
        shutil.move(real / SIX[0], target.with_name(SIX[0] + ".x"))
        target.unlink()
        os.rename(target.with_name(SIX[0] + ".x"), target)
        link = self.tmp / "start-link"
        link.symlink_to(self.start, target_is_directory=True)
        self.write_setup(link)
        with self.assertRaises(Refused) as cm:
            self.use(self.start_files)
        self.assertRule(cm, "TXT-6", "chain_head")
        # A linked earlier-round reference file is not followed.
        self.write_setup(None)
        fake = self.tmp / "via-link"
        fake.mkdir()
        for f in self.start_files:
            (fake / f["name"]).symlink_to(self.start / f["name"])
        self.model_ref(self.proj, "update_lora", [(fake / f["name"], f["sha256"]) for f in self.start_files])
        self.round_project(2)
        with self.assertRaises(Refused) as cm:
            self.use(self.start_files)
        self.assertRule(cm, "TXT-6", "chain_head")
        self.assertNoBase()

    def test_unexpected_names_refused(self):
        """The keeper's head must be exactly the six deployable files (the base reference's consumers read those):
        an extra, a missing, a repeated or an odd name is refused before any file is read."""
        extra = self.start_files + [{"name": "LICENSE", "sha256": sha(b"x")}]
        cases = {"extra": extra, "missing": self.start_files[:5],
                 "repeated": self.start_files[:5] + [dict(self.start_files[0])],
                 "odd": self.start_files[:5] + [{"name": "../chat_template.jinja",
                                                 "sha256": self.start_files[5]["sha256"]}],
                 "not a list": {"files": self.start_files}, "bad hash": self.start_files[:5] +
                 [{"name": SIX[5], "sha256": "md5:00"}]}
        for what, head in cases.items():
            with self.subTest(what), mock.patch.object(stages, "_candidate", side_effect=AssertionError("read")):
                with self.assertRaises(Refused) as cm:
                    self.use(head)
                self.assertRule(cm, "TXT-6", "chain_head")
                self.assertIn("fix", str(cm.exception))
        self.assertNoBase()

    def test_oversized_candidate_is_not_hashed(self):
        with mock.patch.object(stages, "MAX_MODEL_FILE_BYTES", 4):
            with self.assertRaises(Refused) as cm:
                self.use(self.start_files)
        self.assertRule(cm, "TXT-6", "chain_head")
        self.assertNoBase()

    def test_oversized_or_too_many_records_bound_the_scan(self):
        """An earlier round's model reference is read only up to MAX_RECORD_BYTES, and a campaign directory with more
        than MAX_SCANNED_RECORDS records is refused, never searched in part."""
        ref = self.model_ref(self.proj, "update_lora", [(self.start / f["name"], f["sha256"])
                                                        for f in self.start_files])
        size = (self.proj.root / ref.path).stat().st_size
        self.write_setup(None)
        self.round_project(2)
        with mock.patch.object(stages, "MAX_RECORD_BYTES", size - 1):
            with self.assertRaises(Refused) as cm:
                self.use(self.start_files)
        self.assertRule(cm, "TXT-6", "chain_head", "0 other round project")
        self.assertNoBase()
        with mock.patch.object(stages, "MAX_SCANNED_RECORDS", 0):
            with self.assertRaises(Refused) as cm:
                self.use(self.start_files)
        self.assertRule(cm, "TXT-6", "campaign", "fix")
        self.assertNoBase()
        with mock.patch.object(stages, "MAX_RECORD_BYTES", size), mock.patch.object(stages, "MAX_SCANNED_RECORDS", 1):
            ctx, out = self.use(self.start_files)                       # at the bounds: found in round 1's record
        self.assertEqual(UseChainHead().check(ctx, out), [])

    def test_check_detects_a_changed_copy(self):
        ctx, out = self.use(self.start_files)
        base = self.proj.read_artifact(out["base"])
        os.chmod(base["files"][0]["path"], 0o600)
        self.assertEqual({p.rule for p in UseChainHead().check(ctx, out)}, {"TXT-6"})

    def test_plan_names_the_source_and_has_no_side_effects(self):
        ctx = self.ctx(trust=FakeKeeper(self.start_files), planning=True)
        prop = UseChainHead().plan(ctx)
        self.assertEqual(prop.choices, {"task": "gsm8k", "sampler": stages.SAMPLED_SAMPLER,
                                        "eval_seeds": stages.SAMPLED_SEEDS})
        self.assertEqual(prop.estimate, {"gpu_hours": 0.0})
        self.assertIn("chain head", prop.summary)
        self.assertIn("start model", prop.summary)
        self.assertNoBase()


# The pack's 0.1.0 sampler and seeds (v0.1.0 stages.py `SAMPLER`, `EVAL_SEEDS`), copied here as test data: the
# sampled round decoding must be exactly the mode the 0.1.0 runs registered.
V010_SAMPLER = {"name": "vllm", "temperature": 0.7, "top_p": 1.0, "max_new_tokens": 1024, "enable_thinking": False}
V010_SEEDS = [11, 12, 13, 14]


class RoundDecodingTests(ChainLayout):
    """The round decoding (owner decision 2026-11-25, option A): a pack constant, sampled, the 0.1.0 sampler and
    seeds; `use_chain_head` deploys it in every round and takes no param to change it."""

    def confirm(self, deployment, *, key=None, campaign_id=CAMPAIGN_ID):
        """Append to the campaign's records a `campaign_confirmation` envelope as the keeper signs it (the
        confirmation values, with `deployment` only when the campaign was created with one), signed by `key` (default:
        the key the campaign is bound to)."""
        record = {"campaign_id": campaign_id, "sentence": "I confirm.", "peer_uid": os.getuid(), "utc": "x"}
        if deployment is not None:
            record["deployment"] = {"sampler": dict(deployment[0]), "eval_seeds": list(deployment[1]),
                                    "samples_per_item": len(deployment[1])}
        env = signing.sign(key or signing.load_private_key(self.tmp / "keeper.key"), "campaign_confirmation",
                           record)
        with open(self.croot / RECORDS, "ab") as f:
            f.write(canonical_json(env) + b"\n")

    def test_round_deployment_is_sampled(self):
        """ROUND_DECODING is `sampled`; the round deployment is the 0.1.0 sampler and seeds, with no `decoding` key
        (gatedtrain reads its absence as sampled), and the keeper's own deployment checks accept it as gatedtrain's
        `campaign create --deployment` and the campaign open check it."""
        from gatedtrain.ainative.keeper import texts
        from gatedtrain.registration import check_deployment
        self.assertEqual(stages.ROUND_DECODING, "sampled")
        self.assertEqual(stages.DECODINGS[stages.ROUND_DECODING], (stages.SAMPLED_SAMPLER, stages.SAMPLED_SEEDS))
        self.assertEqual((stages.SAMPLED_SAMPLER, stages.SAMPLED_SEEDS), (V010_SAMPLER, V010_SEEDS))
        dep = stages.round_deployment()
        self.assertEqual(dep, {"sampler": V010_SAMPLER, "eval_seeds": V010_SEEDS})
        self.assertNotIn("decoding", dep["sampler"])
        dep["sampler"]["temperature"] = 0                               # a copy: the constants stay as they are
        self.assertEqual(stages.SAMPLED_SAMPLER["temperature"], 0.7)
        dep = stages.round_deployment()
        self.assertEqual(check_deployment(dep, greedy_allowed=False), [])
        self.assertEqual(check_deployment(dep), [])                     # as the keeper checks it at campaign open
        # the keeper pins it with the samples per item following from the seeds (the e2e reads the pinned form back)
        self.assertEqual([t for _, t in texts.decoding_tokens({**dep, "samples_per_item": len(dep["eval_seeds"])})],
                         ["sampled decoding", "temperature 0.7", "4 samples per item"])
        # the use_chain_head deployment record is the same sampler and seeds
        ctx, out = self.use(self.start_files)
        rec = self.proj.read_artifact(out["deployment"])
        self.assertEqual({k: rec[k] for k in ("sampler", "eval_seeds")}, dep)

    def test_still_takes_no_params(self):
        """Option A: no `decoding` param. gatedtrain's pipeline check refuses it as unknown (AN-4), and the stage
        refuses it from a hand-built context before it reads a file (TXT-6)."""
        self.assertEqual(UseChainHead.params, frozenset())
        registry = {**builtin_stages(), UseChainHead.name: UseChainHead}
        spec = PipelineSpec("p", [StageRef("use_chain_head", UseChainHead.name, {"decoding": "greedy"})])
        problems = [p for p in pipeline_problems(spec, registry) if p.field.startswith("stages[0].params")]
        self.assertEqual([(p.rule, p.field) for p in problems], [("AN-4", "stages[0].params.decoding")])
        for planning in (True, False):
            ctx = self.ctx(trust=FakeKeeper(self.start_files), params={"decoding": "greedy"}, planning=planning)
            with self.assertRaises(Refused) as cm:
                (UseChainHead().plan if planning else lambda c: UseChainHead().run(c, {}))(ctx)
            self.assertRule(cm, "TXT-6", "params", "decoding")
        self.assertNoBase()

    def test_check_refuses_greedy_round_deployment(self):
        ctx, out = self.use(self.start_files)
        self.assertEqual(UseChainHead().check(ctx, out), [])
        rec = self.proj.read_artifact(out["deployment"])
        for sampler, seeds in (stages.DECODINGS["greedy"], (stages.SAMPLED_SAMPLER, [11])):
            with self.subTest(sampler=sampler, seeds=seeds):
                bad = self.proj.write_artifact("use_chain_head", "deployment",
                                               {**rec, "sampler": dict(sampler), "eval_seeds": list(seeds)},
                                               SCHEMA_DEPLOYMENT)
                problems = UseChainHead().check(ctx, {**out, "deployment": bad})
                self.assertEqual([(p.rule, p.field) for p in problems], [("TXT-6", "deployment")])

    def test_confirmed_deployment_must_be_the_round_decoding(self):
        """A campaign created with `--deployment` holds it in its signed confirmation (kept in the campaign's
        records.jsonl): a deployment other than the pack's round decoding refuses the stage at plan and at run, before
        a file is read or written, naming both; the keeper would refuse the round's registration anyway (AN-8)."""
        self.confirm(stages.DECODINGS["greedy"])
        for planning in (True, False):
            ctx = self.ctx(trust=FakeKeeper(self.start_files), planning=planning)
            with mock.patch.object(stages, "_candidate", side_effect=AssertionError("read")), \
                    self.assertRaises(Refused) as cm:
                (UseChainHead().plan if planning else lambda c: UseChainHead().run(c, {}))(ctx)
            self.assertRule(cm, "TXT-6", "deployment", "greedy", "sampled", "--deployment", "fix")
        self.assertNoBase()

    def test_confirmed_sampled_deployment_is_named_in_the_plan(self):
        self.confirm(stages.DECODINGS["sampled"])
        prop = UseChainHead().plan(self.ctx(trust=FakeKeeper(self.start_files), planning=True))
        self.assertIn("sampled decoding", prop.summary)
        self.assertIn("as the campaign's records show; the keeper enforces the pin (AN-8)", prop.summary)
        self.assertNotIn("pins it", prop.summary)
        ctx, out = self.use(self.start_files)
        self.assertEqual(UseChainHead().check(ctx, out), [])

    def test_unknown_confirmed_deployment_is_not_checked(self):
        """Nothing the pack can check: no records, a confirmation without a deployment (a campaign created without
        `--deployment`: round 1's registration pins the round decoding), a confirmation of another campaign or one
        signed by another key (not the keeper's: ignored). The stage runs and its plan says what pins the decoding."""
        prop = UseChainHead().plan(self.ctx(trust=FakeKeeper(self.start_files), planning=True))
        self.assertIn("no signed campaign confirmation", prop.summary)
        other = self.tmp / "other.key"
        signing.generate_key(other)
        self.confirm(stages.DECODINGS["greedy"], key=signing.load_private_key(other))
        self.confirm(stages.DECODINGS["greedy"], campaign_id="sha256:" + "d" * 64)
        prop = UseChainHead().plan(self.ctx(trust=FakeKeeper(self.start_files), planning=True))
        self.assertIn("no signed campaign confirmation", prop.summary)
        self.confirm(None)
        prop = UseChainHead().plan(self.ctx(trust=FakeKeeper(self.start_files), planning=True))
        self.assertIn("the keeper pins what round 1's first granted attempt registers; this stage cannot check "
                      "that pin", prop.summary)
        ctx, out = self.use(self.start_files)
        self.assertEqual(UseChainHead().check(ctx, out), [])

    def test_deeply_nested_record_line_is_skipped(self):
        """A records line nested too deep for the JSON parser (RecursionError) is skipped like any other line that is
        not a signed confirmation; the confirmation after it is still found."""
        depth = 200_000
        with open(self.croot / RECORDS, "ab") as f:
            f.write(b'{"kind": "campaign_confirmation", "x": ' + b"[" * depth + b"]" * depth + b"}\n")
        prop = UseChainHead().plan(self.ctx(trust=FakeKeeper(self.start_files), planning=True))
        self.assertIn("no signed campaign confirmation", prop.summary)
        self.confirm(stages.DECODINGS["greedy"])
        with self.assertRaises(Refused) as cm:
            UseChainHead().plan(self.ctx(trust=FakeKeeper(self.start_files), planning=True))
        self.assertRule(cm, "TXT-6", "deployment")

    def test_campaign_records_read_is_bounded(self):
        """The records are read only up to MAX_CAMPAIGN_RECORDS_BYTES (over it: refused, never read in part), and
        never through a link."""
        self.confirm(stages.DECODINGS["sampled"])
        size = (self.croot / RECORDS).stat().st_size
        with mock.patch.object(stages, "MAX_CAMPAIGN_RECORDS_BYTES", size - 1):
            with self.assertRaises(Refused) as cm:
                UseChainHead().plan(self.ctx(trust=FakeKeeper(self.start_files), planning=True))
        self.assertRule(cm, "TXT-6", "campaign", "fix")
        with mock.patch.object(stages, "MAX_CAMPAIGN_RECORDS_BYTES", size):
            UseChainHead().plan(self.ctx(trust=FakeKeeper(self.start_files), planning=True))
        (self.croot / RECORDS).unlink()
        (self.croot / RECORDS).symlink_to(self.tmp / "keeper.key")      # a link is not followed
        with self.assertRaises(Refused) as cm:
            UseChainHead().plan(self.ctx(trust=FakeKeeper(self.start_files), planning=True))
        self.assertRule(cm, "TXT-6", "campaign")
        self.assertNoBase()


class OutsideCampaignTests(ChainLayout):
    def test_stage_refuses_outside_campaign(self):
        """TXT-6 with a `fix:` when the project is not inside a campaign root, when the trust backend has no chain
        head (the in-process backend, an older keeper client), and when the keeper refuses (not enrolled)."""
        self.proj = create_project(self.tmp / "lone", goal="g", data=self.data, pipeline="p.yaml",
                                   budget={"gpu_hours": 10.0, "llm_usd": 0})
        self.backend = LocalBackend(self.proj, self.rt, host=self.cfg, sleep=lambda s: None, clock=lambda: CLOCK)
        keeper = FakeKeeper(self.start_files)
        with self.assertRaises(Refused) as cm:
            UseChainHead().run(self.ctx(trust=keeper), {})
        self.assertRule(cm, "TXT-6", "campaign")
        self.assertTrue(cm.exception.problems[0].fix)
        self.assertIn("fix:", str(cm.exception))
        self.round_project(1, self.croot / "round1b")
        for trust in (None, object()):
            with self.assertRaises(Refused) as cm:
                UseChainHead().run(self.ctx(trust=trust), {})
            self.assertRule(cm, "TXT-6", "chain_head", "keeper")
        keeper = FakeKeeper(refuse=Refused([Problem("AN-27", "project", "not enrolled", "enrol it")]))
        with self.assertRaises(Refused) as cm:
            UseChainHead().run(self.ctx(trust=keeper), {})
        self.assertEqual([p.rule for p in cm.exception.problems], ["TXT-6", "AN-27"])
        self.assertIn("fix:", str(cm.exception))
        self.assertNoBase()

    def test_project_beside_the_campaign_files_must_be_a_plain_directory(self):
        link = self.croot / "round-link"
        link.symlink_to(self.proj.root, target_is_directory=True)
        self.proj = type(self.proj).load(link)
        with self.assertRaises(Refused) as cm:
            UseChainHead().run(self.ctx(trust=FakeKeeper(self.start_files)), {})
        self.assertRule(cm, "TXT-6", "campaign")


class CraftedSourceTests(ChainLayout):
    """Review fix round 1: a crafted record or a changing source refuses (TXT-6 with a fix), never crashes, never
    leaves a partial base, and never blocks a later round whose bytes exist elsewhere."""

    def crafted_ref(self, paths):
        """Round 1's record listing `paths` with the keeper's hashes, the real bytes in a second ref after it."""
        rec = {"schema": SCHEMA_MODEL_REF, "schema_version": 1, "generator": stages.GENERATOR, "label": "candidate",
               "files": [{"path": p, "sha256": f["sha256"]} for p, f in zip(paths, self.start_files)]}
        self.proj.write_artifact("a_crafted", "model", rec, SCHEMA_MODEL_REF)

    def test_crafted_paths_are_skipped_not_crashing(self):
        """In an earlier round's record, paths with NUL, a newline, a tab or DEL and a relative path are skipped and
        counted (5); an overlong path reaches the OS, which refuses it (ENAMETOOLONG: no candidate). The stage refuses
        with a fix instead of crashing, and the real bytes listed by another record are still found."""
        self.write_setup(None)
        bad = ["/x\u0000y/" + SIX[0], "/x\ny/" + SIX[1], "/x\ty/" + SIX[2], "/x\u007fy/" + SIX[3],
               "/" + "a" * 5000 + "/" + SIX[4], "relative/" + SIX[5]]
        self.crafted_ref(bad)
        r1 = self.proj
        self.round_project(2)
        with self.assertRaises(Refused) as cm:
            self.use(self.start_files)                                  # nothing else holds the bytes
        self.assertRule(cm, "TXT-6", "chain_head", "fix", "5 listed path(s) skipped")
        self.assertNoBase()
        self.model_ref(r1, "update_lora", [(self.start / f["name"], f["sha256"]) for f in self.start_files])
        ctx, out = self.use(self.start_files)
        self.assertEqual(UseChainHead().check(ctx, out), [])

    def test_value_errors_in_paths_are_refusals(self):
        """A path the OS refuses with ValueError (NUL) where it is opened or listed: the start hint (a setup record
        written by hand), a hashed candidate and a copied source."""
        self.assertIsNone(stages._candidate(Path("/x\u0000y")))
        self.assertFalse(stages._plain_dir(Path("/x\u0000y")))
        with self.assertRaises(Refused) as cm:
            stages._copy_checked(Path("/x\u0000y"), self.tmp / "dst", self.start_files[0]["sha256"], 1)
        self.assertRule(cm, "TXT-6", "chain_head", "fix")
        with mock.patch("gatedtrain.ainative.campaign_client.CampaignTrust.start_model_dir",
                        return_value=Path("/x\u0000y")):
            with self.assertRaises(Refused) as cm:
                self.use(self.start_files)
        self.assertRule(cm, "TXT-6", "chain_head")
        self.assertNoBase()

    def test_counts_name_skipped_records(self):
        self.write_setup(None)
        big = self.proj.root / "stages" / "huge"
        big.mkdir(parents=True)
        (big / "model.json").write_bytes(b"{not json")
        self.model_ref(self.proj, "other", [(self.tmp / "nowhere" / SIX[0], self.start_files[0]["sha256"])])
        self.round_project(2)
        with self.assertRaises(Refused) as cm:
            self.use(self.start_files)
        self.assertRule(cm, "TXT-6", "1 other round project(s)", "1 model reference(s)",
                        "1 record(s) skipped")

    def test_source_that_grows_after_hashing_is_refused(self):
        real = UseChainHead._resolve

        def grow(stage, ctx):
            out = real(stage, ctx)
            with open(self.start / SIX[2], "ab") as f:
                f.write(b"more")
            return out
        with mock.patch.object(UseChainHead, "_resolve", grow), self.assertRaises(Refused) as cm:
            self.use(self.start_files)
        self.assertRule(cm, "TXT-6", SIX[2], "fix")
        self.assertNoBase()

    def test_refusal_mid_copy_removes_what_it_wrote(self):
        """The third file changes after the search: the two copies already written are removed again."""
        real = UseChainHead._resolve

        def change(stage, ctx):
            out = real(stage, ctx)
            (self.start / SIX[2]).write_bytes(b"other weights, same name\n"[:len(f"start {SIX[2]}\n")])
            return out
        with mock.patch.object(UseChainHead, "_resolve", change), self.assertRaises(Refused) as cm:
            self.use(self.start_files)
        self.assertRule(cm, "TXT-6", SIX[2], "changed while it was copied")
        self.assertNoBase()

    def test_kept_copy_with_another_link_is_replaced(self):
        """A kept identical copy is reused only when it has one link: a hard link elsewhere could change it later."""
        _, out = self.use(self.start_files)
        p = Path(self.proj.read_artifact(out["base"])["files"][0]["path"])
        os.link(p, self.tmp / "alias")
        ino = os.stat(p).st_ino
        self.use(self.start_files)
        self.assertNotEqual(os.stat(p).st_ino, ino)
        self.assertEqual(os.stat(p).st_nlink, 1)

    def test_same_file_listed_many_times_is_hashed_once(self):
        """Five records list the same wrong files under the keeper's hashes (and one of them through a hard link):
        each file is hashed once."""
        self.write_setup(None)
        agent = self.tmp / "agent-model"
        write_model(agent, "agent")
        os.link(agent / SIX[2], self.tmp / "alias.safetensors")
        (self.tmp / "aliasdir").mkdir()
        os.rename(self.tmp / "alias.safetensors", self.tmp / "aliasdir" / SIX[2])
        for i in range(5):
            self.model_ref(self.proj, f"copy{i}", [(agent / f["name"], f["sha256"]) for f in self.start_files])
        self.model_ref(self.proj, "copy5", [(self.tmp / "aliasdir" / SIX[2], self.start_files[2]["sha256"])])
        self.round_project(2)
        real = stages._candidate
        with mock.patch.object(stages, "_candidate", side_effect=real) as spy, self.assertRaises(Refused):
            self.use(self.start_files)
        self.assertEqual(spy.call_count, len(SIX))

    def test_directory_listings_are_bounded(self):
        for i in range(5):
            (self.croot / f"junk{i}").mkdir()
        with mock.patch.object(stages, "MAX_DIR_ENTRIES", 3):
            self.write_setup(None)
            with self.assertRaises(Refused) as cm:
                self.use(self.start_files)
        self.assertRule(cm, "TXT-6", "campaign", "fix")
        self.assertNoBase()

    def test_wrong_head_names_need_a_new_campaign(self):
        with self.assertRaises(Refused) as cm:
            self.use(self.start_files[:5])
        self.assertRule(cm, "TXT-6", "chain_head", "new campaign", "signed")
