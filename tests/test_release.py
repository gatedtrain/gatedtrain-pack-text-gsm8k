"""The release candidate 0.4.0 (self-rewriting campaign stages): one version in the package and its metadata, the
gatedtrain range it needs (0.8: campaigns, the keeper's chain head) and the release notes the README must carry."""

import tomllib
import unittest
from pathlib import Path

import gatedtrain_pack_text_gsm8k

REPO = Path(gatedtrain_pack_text_gsm8k.__file__).resolve().parent.parent.parent
VERSION = "0.4.0"                       # 0.3.1 is the public release before the campaign stages
GATEDTRAIN_PIN = "gatedtrain>=0.8,<0.9"
# The gatedtrain release CI tests against: its tag for the source checkout (the end to end's harness) and the same
# version from PyPI.
GATEDTRAIN_TAG, GATEDTRAIN_TESTED = "v0.8.0", "gatedtrain==0.8.0"


def flat_readme() -> str:
    return " ".join((REPO / "README.md").read_text(encoding="utf-8").split())


class ReleaseTests(unittest.TestCase):
    def test_one_version(self):
        project = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]
        self.assertEqual((project["version"], gatedtrain_pack_text_gsm8k.__version__), (VERSION, VERSION))

    def test_gatedtrain_pin(self):
        project = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]
        self.assertEqual(project["dependencies"], [GATEDTRAIN_PIN])
        self.assertIn(f"`{GATEDTRAIN_PIN}`", flat_readme().split("## ")[0])

    def test_install_lines_name_the_release_tag(self):
        text = (REPO / "README.md").read_text(encoding="utf-8")
        tags = [line.split("@v")[1].split('"')[0] for line in text.splitlines()
                if "gatedtrain-pack-text-gsm8k@v" in line]
        self.assertEqual(tags, [VERSION, VERSION])

    def test_ci_tests_against_the_gatedtrain_release(self):
        import yaml
        flow = yaml.safe_load((REPO / ".github" / "workflows" / "test.yml").read_text())
        steps = flow["jobs"]["test"]["steps"]
        refs = [s["with"]["ref"] for s in steps if str(s.get("with", {}).get("repository")).endswith("/gatedtrain")]
        self.assertEqual(refs, [GATEDTRAIN_TAG])
        installs = [s["run"] for s in steps if "pip install" in s.get("run", "")]
        self.assertEqual(len(installs), 1)
        self.assertIn(f'"{GATEDTRAIN_TESTED}"', installs[0])
        notes = flat_readme()
        notes = notes[notes.index(f"## Changes in {VERSION}"):]
        self.assertIn(f"CI tests against gatedtrain {GATEDTRAIN_TAG}", notes[:notes.index("## ", 3)])
        self.assertNotIn("until then", notes[:notes.index("## ", 3)])      # a temporary state is no release note
        self.assertNotIn("until then", (REPO / ".github" / "workflows" / "test.yml").read_text())

    def test_evaluation_time_limit_is_a_known_limit(self):
        """Greedy decoding runs one request at a time; the keeper's batch limit per arm (1,200 s) fits about 450 items
        at the measured pace, and a campaign's default sets (1,595 items) do not fit. The release notes, the round
        pipeline's header and the converter say so, with the smaller-set option and the open owner decisions."""
        from gatedtrain_pack_text_gsm8k import scenario
        self.assertEqual(scenario.TIME_LIMIT_S, 1200)
        pace = (17 * 60 + 42) / (2 * 399)                   # measured: two greedy passes over 399 items
        self.assertEqual(int(scenario.TIME_LIMIT_S / (2 * pace)), 450)
        self.assertAlmostEqual(1595 / (scenario.TIME_LIMIT_S / (2 * pace)), 3.5, delta=0.1)
        self.assertLess(2 * 399 * pace, scenario.TIME_LIMIT_S * 0.9)        # 399 items: more than 10 % margin
        flat = flat_readme()
        notes = flat[flat.index(f"## Changes in {VERSION}"):]
        notes = notes[:notes.index("## ", 3)]
        for words in ("1,200 s", "AN-25", "about 1.33 s", "17 min 42 s", "about 450 items", "1,595", "3.5",
                      "--round-mde 0.10 --regression-margin 0.10", "399 items per set", "measured", "derived",
                      "sampled decoding", "open owner decisions", "letter prompt", "merged", "unmeasured"):
            with self.subTest(words=words):
                self.assertIn(words, notes)
        header = (REPO / "src" / "gatedtrain_pack_text_gsm8k" / "campaign-round.yaml").read_text()
        header = " ".join(line.lstrip("# ") for line in header.splitlines() if line.startswith("#"))
        for words in ("1,200 s", "1,595", "--round-mde 0.10 --regression-margin 0.10", "README"):
            with self.subTest(header=words):
                self.assertIn(words, header)

    def test_converter_min_rows_is_the_plan_at_margin_0_05(self):
        """MIN_ROWS is the regression plan's row count at the default margin 0.05 (gatedtrain's own sizing); its
        comment says smaller sets at a larger margin need fewer rows."""
        from gatedtrain.ainative import sealed_eval
        from gatedtrain.ainative.alpha_investing import PLANNING_ALPHA
        from gatedtrain_pack_text_gsm8k import regression
        self.assertEqual(regression.DEFAULT_MARGIN, 0.05)
        self.assertEqual(regression.MIN_ROWS,
                         sealed_eval.regression_size(PLANNING_ALPHA, margin=regression.DEFAULT_MARGIN)["rows"])
        self.assertEqual(sealed_eval.regression_size(PLANNING_ALPHA, margin=0.10)["n_needed"], 399)
        src = " ".join((REPO / "src" / "gatedtrain_pack_text_gsm8k" / "regression.py").read_text().split())
        self.assertIn("1,200 s", src)
        self.assertIn("margin 0.10", src)

    def test_release_notes(self):
        flat = flat_readme()
        notes = flat[flat.index(f"## Changes in {VERSION}"):]
        notes = notes[:notes.index("## ", 3)]
        for words in (
                # what is new
                "gatedtrain 0.8", "campaign-round.yaml", "gsm8k_split_dev", "gsm8k_find_weaknesses",
                "gsm8k_build_targeted_train_set", "gsm8k_update_lora", "gsm8k_use_chain_head", "gsm8k_empty_replay",
                "lora_smoke", "REGRESSION_SETS", "gatedtrain-pack-text-gsm8k-regression", "mc_letter",
                "[gatedtrain-mc4]",
                # what changes for an existing user
                "generator hash differs from the 0.1.0 and the 0.2.0 generators", "peft", "rebuild",
                "--start-model", "exactly the six deployable files",
                # known limits
                "replay from the regression sets is not wired", "not yet run on a GPU", "vLLM",
                "LoRA settings", "not measured", "2.4 GB", "float32", "greedy determinism", "not probed",
                "default regression set", "not verified"):
            with self.subTest(words=words):
                self.assertIn(words, notes)


if __name__ == "__main__":
    unittest.main()
