"""The targeted training set (`gsm8k_build_targeted_train_set`). No job runs: the stage is host-side."""

import json
import unittest

from gatedtrain.ainative.trust_stages import SCHEMA_TRAIN_PART
from gatedtrain.errors import Refused

from gatedtrain_pack_text_gsm8k import groups, stages
from gatedtrain_pack_text_gsm8k.stages import BuildTargetedTrainSet, SplitDev, train_jsonl
from test_stages import _Layout
from test_stages_weakness import DATA_DIGEST, rows_for

TARGET = "n_numbers=ge5"        # in rows_for, every fourth row (six numbers) belongs to it
KEY = "gatedtrain_pack_text_gsm8k"


def is_target(row):
    return f"n_numbers={groups.group_keys(row)['n_numbers']}" == TARGET


class TargetedLayout(_Layout):
    def rest(self, rows):
        rec = {"schema": SCHEMA_TRAIN_PART, "schema_version": 1, "n": len(rows), "n_duplicates_removed": 0,
               "data_sha256": DATA_DIGEST, "n_dev_excluded": 0, "rows": rows}
        return self.proj.write_artifact("split_dev", "train_rest", rec, SCHEMA_TRAIN_PART)

    def report(self, targets=(TARGET,)):
        rec = {"schema": stages.SCHEMA_FAILURE_REPORT, "schema_version": 1, "signal": "dev-errors",
               "groups": [], "targets": list(targets), "n_dev": 100, "n_errors": 40}
        return self.proj.write_artifact("find_weaknesses", "failure_report", rec, stages.SCHEMA_FAILURE_REPORT)

    def replay(self, rows):
        rec = {"schema": stages.SCHEMA_REPLAY, "schema_version": 1, "n": len(rows), "rows": rows}
        return self.proj.write_artifact("regression_replay", "replay", rec, stages.SCHEMA_REPLAY)

    def build(self, rows, replay_rows=(), params=None, targets=(TARGET,)):
        ctx = self.ctx("targeted", {"train_rest": self.rest(rows), "failure_report": self.report(targets),
                                    "replay": self.replay(list(replay_rows))}, params or {"min_rows": 1})
        out = BuildTargetedTrainSet().run(ctx, {})
        return ctx, out, self.proj.read_artifact(out["train_set"])


class DeclarationTests(unittest.TestCase):
    def test_declarations(self):
        c = BuildTargetedTrainSet
        self.assertEqual(c.name, "gsm8k_build_targeted_train_set")
        self.assertEqual(c.inputs, {"train_rest": SCHEMA_TRAIN_PART, "failure_report": stages.SCHEMA_FAILURE_REPORT,
                                    "replay": stages.SCHEMA_REPLAY})
        self.assertEqual(c.outputs, {"train_set": stages.SCHEMA_TRAIN_SET})
        self.assertEqual(c.params, frozenset({"target_share", "replay_share", "seed", "size", "min_rows"}))
        self.assertFalse(c.trains)


class MixTests(TargetedLayout):
    def test_target_share_at_most_50_percent(self):
        rows = rows_for(400)
        for share in (0.5, 0.4, 0.1):
            with self.subTest(share=share):
                _, _, ts = self.build(rows, params={"target_share": share, "min_rows": 1})
                tgt = sum(1 for r in ts["rows"] if is_target({"input": r["question"], "label": r["answer"]}))
                self.assertLessEqual(tgt / ts["n"], share)
                self.assertEqual(ts["mix"]["n_target"], tgt)
                self.assertEqual(ts["n"], 400 if share >= 0.25 else ts["n"])   # all rows when targets fit the cap
        for bad in (0.51, 1, -0.1, 0, True, "0.4"):
            with self.subTest(bad=bad), self.assertRaises(Refused) as cm:
                self.build(rows, params={"target_share": bad, "min_rows": 1})
            self.assertEqual(cm.exception.problems[0].field, "params.target_share")

    def test_scarce_targets_give_a_lower_share_not_a_refusal(self):
        rows = rows_for(400)                     # 100 target rows (25 %), cap 40 %: every row is used
        _, _, ts = self.build(rows, params={"min_rows": 400})
        self.assertEqual((ts["n"], ts["mix"]["n_target"], ts["mix"]["n_other"]), (400, 100, 300))
        self.assertEqual(ts["mix"]["target_share"], 0.25)
        self.assertEqual(len({r["question"] for r in ts["rows"]}), ts["n"])       # nothing twice

    def test_abundant_targets_are_sampled_down(self):
        rows = rows_for(100) + [{"input": f"Many {i}: 1, 2, 3, 4, 5, 6 apples?", "label": "5"} for i in range(300)]
        _, _, ts = self.build(rows, params={"target_share": 0.2, "min_rows": 1})
        self.assertLessEqual(ts["mix"]["n_target"], 0.2 * ts["n"])
        self.assertEqual(ts["mix"]["target_share"], round(ts["mix"]["n_target"] / ts["n"], 6))

    def test_replay_share_at_most_10_percent(self):
        rows = rows_for(400)
        replay = rows_for(100, start=5000, prefix="Old")
        _, _, ts = self.build(rows, replay, params={"min_rows": 1})
        old = [r for r in ts["rows"] if r["question"].startswith("Old")]
        self.assertGreater(len(old), 0)
        self.assertLessEqual(len(old) / ts["n"], 0.10)
        self.assertEqual(ts["mix"]["n_replay"], len(old))
        for bad in (0.11, -0.01, 1):
            with self.subTest(bad=bad), self.assertRaises(Refused) as cm:
                self.build(rows, replay, params={"replay_share": bad, "min_rows": 1})
            self.assertEqual(cm.exception.problems[0].field, "params.replay_share")
        _, _, none = self.build(rows, replay, params={"replay_share": 0, "min_rows": 1})
        self.assertEqual(none["mix"]["n_replay"], 0)

    def test_replay_rows_in_target_groups_count_toward_the_cap(self):
        rows = rows_for(100) + [{"input": f"Many {i}: 1, 2, 3, 4, 5, 6 apples?", "label": "5"} for i in range(300)]
        replay = [{"input": f"Old {i}: 1, 2, 3, 4, 5, 6 pears?", "label": "7"} for i in range(100)]
        _, _, ts = self.build(rows, replay, params={"target_share": 0.2, "min_rows": 1})
        tgt = sum(1 for r in ts["rows"] if is_target({"input": r["question"], "label": r["answer"]}))
        self.assertEqual(ts["mix"]["n_target"], tgt)
        self.assertGreater(ts["mix"]["n_replay_target"], 0)
        self.assertLessEqual(tgt / ts["n"], 0.2)

    def test_replay_may_be_empty_and_repeats_of_training_rows_are_dropped(self):
        rows = rows_for(200)
        _, _, ts = self.build(rows, rows[:10] + rows_for(3, start=9000, prefix="Old"), params={"min_rows": 1})
        self.assertEqual(ts["mix"]["n_replay_available"], 3)
        self.assertEqual(ts["mix"]["n_replay_dropped"], 10)
        self.assertEqual(len({r["question"] for r in ts["rows"]}), ts["n"])
        _, _, empty = self.build(rows, [], params={"min_rows": 1})
        self.assertEqual(empty["mix"]["n_replay"], 0)

    def test_dev_rows_absent(self):
        rows = rows_for(300)
        part = self.proj.write_artifact("intake_seal", "train_part", {
            "schema": SCHEMA_TRAIN_PART, "schema_version": 1, "n": len(rows), "n_duplicates_removed": 0,
            "data_sha256": DATA_DIGEST, "rows": rows}, SCHEMA_TRAIN_PART)
        split = SplitDev().run(self.ctx("split_dev", {"train_part": part}), {})
        dev = {r["input"] for r in self.proj.read_artifact(split["dev_set"])["rows"]}
        self.assertTrue(dev)
        ctx = self.ctx("targeted", {"train_rest": split["train_rest"], "failure_report": self.report(),
                                    "replay": self.replay([])}, {"min_rows": 1})
        ts = self.proj.read_artifact(BuildTargetedTrainSet().run(ctx, {})["train_set"])
        self.assertFalse(dev & {r["question"] for r in ts["rows"]})

    def test_deterministic_given_seed(self):
        rows = rows_for(400)
        out = [self.build(rows, params={"seed": s, "min_rows": 1})[1]["train_set"].sha256 for s in (1, 1, 2)]
        self.assertEqual(out[0], out[1])
        self.assertNotEqual(out[0], out[2])
        shuffled = self.build(list(reversed(rows)), params={"seed": 1, "min_rows": 1})[2]
        same = self.build(rows, params={"seed": 1, "min_rows": 1})[2]
        self.assertEqual(same["rows"], shuffled["rows"])                # input order is irrelevant

    def test_row_count_meets_profile_minimum(self):
        self.assertEqual(stages.MIN_TRAIN_ROWS, 2690)
        rows = rows_for(400)
        _, _, ts = self.build(rows, params={"min_rows": 400})
        self.assertGreaterEqual(ts["n"], 400)
        with self.assertRaises(Refused) as cm:                  # 401 would need a duplicated row
            self.build(rows, params={"min_rows": 401})
        p = cm.exception.problems[0]
        self.assertEqual((p.rule, p.field), ("TXT-7", "params.min_rows"))
        self.assertTrue(p.fix)
        with self.assertRaises(Refused) as cm:                  # the default is the plan's 2,690
            self.build(rows, params={"seed": 0})
        self.assertEqual(cm.exception.problems[0].field, "params.min_rows")

    def test_size_caps_the_mix(self):
        _, _, ts = self.build(rows_for(400), params={"size": 100, "min_rows": 1})
        self.assertEqual(ts["n"], 100)
        self.assertEqual(ts["mix"]["n_target"], 40)             # the 40 % cap of 100 rows
        with self.assertRaises(Refused) as cm:
            self.build(rows_for(400), params={"size": 0, "min_rows": 1})
        self.assertEqual(cm.exception.problems[0].field, "params.size")

    def test_rows_in_any_target_group_count_as_target_rows(self):
        rows = rows_for(400)
        two = (TARGET, "answer_magnitude=lt10")             # overlapping groups across dimensions
        _, _, ts = self.build(rows, params={"target_share": 0.5, "min_rows": 1}, targets=two)
        want = sum(1 for r in ts["rows"] if any(f"{d}={v}" in two for d, v in groups.group_keys(
            {"input": r["question"], "label": r["answer"]}).items()))
        self.assertEqual(ts["mix"]["n_target"], want)
        self.assertLessEqual(want / ts["n"], 0.5)

    def test_refuses_without_targets_or_target_rows(self):
        with self.assertRaises(Refused) as cm:
            self.build(rows_for(100), targets=())
        self.assertEqual(cm.exception.problems[0].field, "inputs.failure_report.targets")
        with self.assertRaises(Refused) as cm:
            self.build(rows_for(100), targets=("n_numbers=le2x",))
        self.assertEqual(cm.exception.problems[0].field, "inputs.train_rest.rows")

    def test_output_rows_have_train_jsonl_shape(self):
        _, _, ts = self.build(rows_for(100))
        for r in ts["rows"]:
            self.assertEqual(set(r), {"question", "answer"})
        self.assertEqual(ts["schema"], stages.SCHEMA_TRAIN_SET)
        self.assertEqual(ts["n"], len(ts["rows"]))
        self.assertEqual(ts["train_jsonl_sha256"], stages._sha256_bytes(train_jsonl(ts["rows"])))
        for line in train_jsonl(ts["rows"]).decode().splitlines():
            self.assertEqual(set(json.loads(line)), {"question", "answer"})
        for r in ts["rows"]:
            self.assertEqual(r["answer"], stages.normalise(r["answer"]))


class CheckTests(TargetedLayout):
    def test_check_accepts_the_output_and_rejects_changes(self):
        ctx, out, ts = self.build(rows_for(200))
        self.assertEqual(BuildTargetedTrainSet().check(ctx, out), [])
        for name, mutate in (("rows", lambda d: d["rows"].pop()),
                             ("answer", lambda d: d["rows"][0].update(answer="999999")),
                             ("mix", lambda d: d["mix"].update(n_target=0))):
            with self.subTest(name):
                doc = json.loads(json.dumps(ts))
                mutate(doc)
                ref = self.proj.write_artifact("targeted", "train_set", doc, stages.SCHEMA_TRAIN_SET)
                problems = BuildTargetedTrainSet().check(ctx, {"train_set": ref})
                self.assertTrue(problems)
                self.assertEqual(problems[0].rule, "TXT-7")

    def test_plan_reports_the_mix(self):
        ctx, _, ts = self.build(rows_for(200))
        prop = BuildTargetedTrainSet().plan(ctx)
        self.assertEqual(prop.estimate["n"], ts["n"])
        self.assertEqual(prop.estimate["gpu_hours"], 0.0)


if __name__ == "__main__":
    unittest.main()
