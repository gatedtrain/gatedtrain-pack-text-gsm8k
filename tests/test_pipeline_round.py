"""The campaign round pipeline (`campaign-round.yaml`, design 5.3, 5.7, 5.8) and the empty replay stage that feeds it.

The pipeline is checked by gatedtrain's own validator (`pipeline_problems`) over the built-in trust stages and this
pack's stages. No job runs.
"""

import tomllib
import unittest
from pathlib import Path
from unittest import mock

from gatedtrain.ainative import stage as stage_mod
from gatedtrain.ainative.pipeline import PipelineSpec, load_pipeline, pipeline_problems
from gatedtrain.ainative.project import create_project
from gatedtrain.ainative.stage import StageContext

import gatedtrain_pack_text_gsm8k
from gatedtrain_pack_text_gsm8k import scenario, stages
from test_scenario import STAGE_CLASSES, _EP

PACKAGE = Path(gatedtrain_pack_text_gsm8k.__file__).resolve().parent
REPO = PACKAGE.parent.parent
CAMPAIGN_STAGES = (stages.SplitDev, stages.FindWeaknesses, stages.BuildTargetedTrainSet, stages.UpdateLora,
                   stages.UseChainHead, stages.EmptyReplay)
ORDER = ["intake_seal", "split_dev", "use_chain_head", "preregister", "find_weaknesses", "empty_replay",
         "build_targeted_train_set", "write_recipe", "smoke", "update_lora", "evaluate_sealed", "gate", "report"]
JOB_PARAMS = {"image": None, "runtime_dir": None, "python_dir": None}


def registry():
    eps = [_EP(c.name, c, f"gatedtrain_pack_text_gsm8k.stages:{c.__name__}") for c in STAGE_CLASSES + CAMPAIGN_STAGES]
    with mock.patch.object(stage_mod, "_plugin_entry_points", lambda: eps):
        return stage_mod.stage_registry()


class RoundPipelineTests(unittest.TestCase):
    def setUp(self):
        self.path = scenario.ROUND_PIPELINE
        self.spec = load_pipeline(self.path)
        self.refs = {r.name: r for r in self.spec.stages}

    def test_round_pipeline_validates(self):
        self.assertEqual(self.path, PACKAGE / "campaign-round.yaml")
        self.assertEqual(pipeline_problems(self.spec, registry()), [])
        self.assertEqual([r.name for r in self.spec.stages], ORDER)
        self.assertEqual(self.spec.training_stages, ())
        r = self.refs
        self.assertEqual({k: r[k].stage for k in ORDER if not k.startswith(("intake", "prereg", "evaluate", "gate",
                                                                                 "report"))},
                         {"split_dev": "gsm8k_split_dev", "use_chain_head": "gsm8k_use_chain_head",
                          "find_weaknesses": "gsm8k_find_weaknesses", "empty_replay": "gsm8k_empty_replay",
                          "build_targeted_train_set": "gsm8k_build_targeted_train_set",
                          "write_recipe": "gsm8k_write_recipe", "smoke": "gsm8k_smoke",
                          "update_lora": "gsm8k_update_lora"})
        # The base is the keeper's chain head everywhere; no stage takes a base directory.
        self.assertEqual(r["use_chain_head"].params, {})
        self.assertEqual(r["use_chain_head"].inputs, {})
        for name in ("find_weaknesses", "smoke", "update_lora"):
            self.assertEqual(r[name].inputs["base"], "use_chain_head.base")
        self.assertEqual(r["preregister"].inputs["base_model"], "use_chain_head.base")
        self.assertEqual(r["preregister"].inputs["deployment"], "use_chain_head.deployment")
        self.assertEqual(r["evaluate_sealed"].inputs["baseline_model"], "use_chain_head.base")
        self.assertEqual(r["evaluate_sealed"].inputs["candidate_model"], "update_lora.model")
        # The LoRA smoke before the LoRA update (MM-38 on the LoRA path); the full LoRA profile is pinned.
        self.assertEqual(r["smoke"].params, {**JOB_PARAMS, "profile": "lora_smoke"})
        self.assertEqual(r["update_lora"].params, {**JOB_PARAMS, "profile": "lora_full"})
        self.assertEqual(r["update_lora"].inputs["smoke"], "smoke.smoke")
        self.assertEqual(r["find_weaknesses"].params, JOB_PARAMS)
        # Training rows exclude the dev set; replay is the empty record in this release.
        self.assertEqual(r["build_targeted_train_set"].inputs, {
            "train_rest": "split_dev.train_rest", "failure_report": "find_weaknesses.failure_report",
            "replay": "empty_replay.replay"})
        self.assertEqual(r["write_recipe"].inputs, {"train_set": "build_targeted_train_set.train_set"})
        self.assertEqual(r["split_dev"].inputs, {"train_part": "intake_seal.train_part"})
        for name in ("smoke", "update_lora"):
            self.assertEqual(r[name].inputs["train_set"], "build_targeted_train_set.train_set")
        text = self.path.read_text()
        for word in ("--pipeline", "this release feeds build_targeted_train_set the empty replay record", "replay"):
            self.assertIn(word, text)

    def test_find_weaknesses_must_follow_preregister(self):
        """The plan's order (find_weaknesses before preregister) is refused by the framework: a stage that needs the
        GPU counts as training (AN-4), so find_weaknesses comes after preregister."""
        stages_ = list(self.spec.stages)
        i, j = ORDER.index("preregister"), ORDER.index("find_weaknesses")
        stages_[i], stages_[j] = stages_[j], stages_[i]
        problems = pipeline_problems(PipelineSpec(self.spec.name, stages_), registry())
        self.assertEqual({p.rule for p in problems}, {"AN-4"})
        self.assertTrue(any("preregister must come before every training stage" in p.message for p in problems))

    def test_base_model_dir_param_refused(self):
        stages_ = [s if s.name != "use_chain_head" else type(s)(s.name, s.stage, {"base_model_dir": "/x"}, s.inputs)
                   for s in self.spec.stages]
        problems = pipeline_problems(PipelineSpec(self.spec.name, stages_), registry())
        self.assertEqual([(p.rule, p.field) for p in problems],
                         [("AN-4", f"stages[{ORDER.index('use_chain_head')}].params.base_model_dir")])

    def test_package_data(self):
        cfg = tomllib.loads((REPO / "pyproject.toml").read_text())
        self.assertIn("campaign-round.yaml", cfg["tool"]["setuptools"]["package-data"]["gatedtrain_pack_text_gsm8k"])
        eps = cfg["project"]["entry-points"]["gatedtrain.stages"]
        self.assertEqual(eps["gsm8k_use_chain_head"], "gatedtrain_pack_text_gsm8k.stages:UseChainHead")
        self.assertEqual(eps["gsm8k_empty_replay"], "gatedtrain_pack_text_gsm8k.stages:EmptyReplay")

    def test_readme_states_replay_is_not_wired(self):
        flat = " ".join((REPO / "README.md").read_text().split())
        self.assertIn("campaign-round.yaml", flat)
        self.assertIn("replay from the regression sets is not wired in this release", flat)

    def test_readme_start_model_directory_and_plan_cost(self):
        """The start model directory: exactly the six deployable files, named; the hub download is not one; how to
        prepare it; the plan's hashing cost is a known limit."""
        flat = " ".join((REPO / "README.md").read_text().split())
        section = flat[flat.index("## Campaign rounds"):]
        for name in stages.DEPLOYABLE:
            self.assertIn(f"`{name}`", section)
        for words in ("exactly the six deployable files", "Hugging Face download", "a new campaign",
                      "chat_template.jinja"):
            self.assertIn(words, section)
        limits = flat[flat.index("## Limits"):]
        self.assertIn("hashes the chain head's files", limits)


class EmptyReplayTests(unittest.TestCase):
    def setUp(self):
        import shutil
        import tempfile
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        (self.tmp / "d.jsonl").write_text("{}\n")
        self.proj = create_project(self.tmp / "p", goal="g", data=self.tmp / "d.jsonl", pipeline="p.yaml",
                                   budget={"gpu_hours": 1.0, "llm_usd": 0})

    def test_declarations_and_record(self):
        c = stages.EmptyReplay
        self.assertEqual((c.name, c.inputs, c.outputs, c.params, c.needs, c.trains),
                         ("gsm8k_empty_replay", {}, {"replay": stages.SCHEMA_REPLAY}, frozenset(), frozenset(),
                          False))
        ctx = StageContext(self.proj, {}, {}, None, None, stage="empty_replay")
        prop = c().plan(ctx)
        self.assertEqual(prop.estimate, {"gpu_hours": 0.0})
        self.assertIn("no replay rows", prop.summary)
        out = c().run(ctx, {})
        rec = self.proj.read_artifact(out["replay"])
        self.assertEqual(rec, {"schema": stages.SCHEMA_REPLAY, "schema_version": 1, "n": 0, "rows": []})
        self.assertEqual(c().check(ctx, out), [])
        bad = self.proj.write_artifact("empty_replay", "replay", {**rec, "rows": [{"input": "q", "label": "1"}],
                                                                  "n": 1}, stages.SCHEMA_REPLAY)
        self.assertEqual({p.rule for p in c().check(ctx, {"replay": bad})}, {"TXT-7"})


if __name__ == "__main__":
    unittest.main()
