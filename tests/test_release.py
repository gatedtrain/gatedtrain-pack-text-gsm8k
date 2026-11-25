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
# version from PyPI. The owner tags and publishes it; until then CI cannot pass (README "Changes in 0.3.0").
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
