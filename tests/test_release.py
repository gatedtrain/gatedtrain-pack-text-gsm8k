"""Release 0.4.0 (self-rewriting campaign stages): one version in the package and its metadata, the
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


# The release notes of the sampled round decoding live under a heading that names the work, not a version, so that a
# merge with another release's notes renames only the version heading.
SAMPLED_NOTES = "Sampled campaign decoding"


def flat_readme() -> str:
    return " ".join((REPO / "README.md").read_text(encoding="utf-8").split())


def section(title: str) -> str:
    """The flattened README section under `## <title>`, up to the next `## ` heading."""
    flat = flat_readme()
    text = flat[flat.index(f"## {title} "):]
    return text[:text.index("## ", 3)]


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
        """Campaign rounds decode sampled (ROUND_DECODING): a default set of 1,595 items under four seeds fits the
        keeper's 1,200 s per-arm limit about six times over at the G2 pace. The release notes and the round pipeline's
        header state the mode and its estimand, the arithmetic (measured versus derived), how to create the campaign
        with the pack's deployment file, that the earlier greedy advice of 399 items per set was wrong, and G3's
        greedy pace of a trained model."""
        from gatedtrain_pack_text_gsm8k import scenario, stages
        self.assertEqual(scenario.TIME_LIMIT_S, 1200)
        self.assertEqual(stages.ROUND_DECODING, "sampled")
        # measured in G2 (base model, keeper container flags): 0.0274 s per sampled generation over 200 items, 17-19 s
        # from the container's start to the engine being ready
        pace, startup = stages.DEV_SAMPLED_S_PER_GENERATION, 19
        arm = 1595 * len(stages.ROUND_SEEDS) * pace                         # derived, extrapolated from 200 items
        self.assertEqual((round(arm), round(arm + startup)), (175, 194))
        self.assertLess(6 * (arm + startup), scenario.TIME_LIMIT_S)
        # greedy, two passes (the registered seed and AN-26's control seed) at G2's keeper-container pace 1.499 s,
        # with start-up and teardown: the 399-item advice of the earlier notes runs over the limit
        greedy_399 = 2 * 399 * 1.499 + startup + 2
        self.assertEqual(round(greedy_399), 1217)
        self.assertGreater(greedy_399, scenario.TIME_LIMIT_S)
        # G3: a trained, merged float32 model ran about 1.8 s per greedy generation; 200 items per set keep a 30 %
        # margin, 277 (G3's sets) do not
        self.assertLess(2 * 200 * 1.8 + startup, scenario.TIME_LIMIT_S / 1.3)
        self.assertGreater(2 * 277 * 1.8 + startup, scenario.TIME_LIMIT_S / 1.3)
        notes = section(SAMPLED_NOTES)
        for words in ("1,200 s", "AN-25", "sampled decoding", "temperature 0.7", "four seeds", "0.0274 s", "1,595",
                      "about 175 s", "about 194 s", "200 items", "extrapolated", "expected score",
                      "not bitwise reproducible", "AN-26", "about 1,217 s", "wrong", "about 1.8 s",
                      "about 200 items per set", "0.73", "measured", "derived", "--deployment",
                      "gatedtrain-pack-text-gsm8k-deployment", "letter prompt", "Measured since",
                      "(no sampled campaign round measured)"):
            with self.subTest(words=words):
                self.assertIn(words, notes)
        self.assertNotIn("about 1,060 s", notes)                            # the wrong derivation is gone
        header = (REPO / "src" / "gatedtrain_pack_text_gsm8k" / "campaign-round.yaml").read_text()
        header = " ".join(" ".join(line.lstrip("# ") for line in header.splitlines() if line.startswith("#")).split())
        for words in ("1,200 s", "1,595", "sampled decoding", "expected score", "--deployment",
                      "gatedtrain-pack-text-gsm8k-deployment", "about 194 s", "about 1,217 s", "README"):
            with self.subTest(header=words):
                self.assertIn(words, header)
        self.assertNotIn("--round-mde 0.10 --regression-margin 0.10", header)

    def test_dev_group_ranking_is_a_known_limit(self):
        """G2 findings A1 and A2 on the target selection: the deficit (dev mean minus the Wilson lower bound) ranks a
        small group above a weaker large one, and ties go by key order. Recorded as known limits, not changed."""
        notes = section(SAMPLED_NOTES)
        for words in ("Wilson lower bound", "smaller groups", "ties", "key order", "not changed"):
            with self.subTest(words=words):
                self.assertIn(words, notes)

    def test_sampled_notes_name_the_work_not_a_version(self):
        """The sampled work's notes: what is new, the GPU hours per round consistent with the stage budgets (marked
        measured and derived), and its anchor in the round pipeline's header and the Campaign rounds section."""
        from gatedtrain_pack_text_gsm8k import stages
        notes = section(SAMPLED_NOTES)
        for words in ("ROUND_DECODING", "gatedtrain-pack-text-gsm8k-deployment", "--deployment"):
            self.assertIn(words, notes)
        self.assertNotIn(VERSION, SAMPLED_NOTES)
        # per round: S and R candidate arms (derived: 2 x (1,595 x 4 x 0.0274 s + 19 s)), the dev job's stage budget,
        # the LoRA smoke and update measured in G3
        arms = 2 * (1595 * len(stages.ROUND_SEEDS) * stages.DEV_SAMPLED_S_PER_GENERATION + 19) / 3600
        self.assertEqual(round(arms, 2), 0.11)
        self.assertEqual(round(0.11 + stages.DEV_GPU_HOURS + 0.07 + 0.56, 2), 0.80)
        for words in ("0.73", "start-up", "0.11 + 0.06 + 0.07 + 0.56", "about 0.80", "DEV_GPU_HOURS",
                      "measured in the dry-run campaign", "derived"):
            with self.subTest(gpu=words):
                self.assertIn(words, notes)
        anchor = "#sampled-campaign-decoding"
        self.assertIn(anchor, (REPO / "README.md").read_text(encoding="utf-8"))
        header = (REPO / "src" / "gatedtrain_pack_text_gsm8k" / "campaign-round.yaml").read_text()
        self.assertIn(SAMPLED_NOTES, " ".join(header.split()))

    def test_campaign_rounds_readme_on_deployment_and_verify(self):
        """Campaign rounds: without --deployment the keeper pins whatever round 1's first granted attempt registers
        and the stage cannot check it; `campaign verify` exits 1 with a same-user keeper by design."""
        rounds = section("Campaign rounds")
        for words in ("first granted attempt", "cannot check", "always create the campaign with `--deployment`",
                      "`campaign verify` exits 1", "same-user keeper", "by design", "problems"):
            with self.subTest(words=words):
                self.assertIn(words, rounds)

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
                "replay from the regression sets is not wired", "No sampled campaign round has run on a GPU", "vLLM",
                "LoRA settings", "not measured", "2.4 GB", "float32", "greedy determinism", "not probed",
                "default regression set", "not verified"):
            with self.subTest(words=words):
                self.assertIn(words, notes)

    def test_the_eval_python_variable_is_removed_everywhere_the_readme_names_it(self):
        """0.3.1 announced that `GATEDTRAIN_PACK_TEXT_GSM8K_EVAL_PYTHON` goes in 0.4.0; every mention says it was
        removed and names the keeper's `--eval-python`, none says it still works, and the 0.4.0 notes list it under the
        changes for existing users."""
        from gatedtrain_pack_text_gsm8k import scenario
        flat = flat_readme()
        at = [i for i in range(len(flat)) if flat.startswith(scenario.EVAL_PYTHON_ENV, i)]
        self.assertGreaterEqual(len(at), 3)
        for i in at:
            near = flat[max(0, i - 200):i + 200]
            with self.subTest(near=near):
                self.assertIn("removed in pack 0.4.0", near)
                self.assertIn("--eval-python", near)
                self.assertNotIn("still works", near)
        notes = flat[flat.index(f"## Changes in {VERSION}"):]
        notes = notes[:notes.index("## ", 3)]
        users = notes[notes.index("Changes for existing users"):]
        self.assertIn(scenario.EVAL_PYTHON_ENV, users[:users.index("Known limits")])

    def test_readme_anchors_resolve_and_the_change_sections_are_in_order(self):
        """Every in-page link names a heading (GitHub's slug); the release sections run 0.4.0, 0.3.2, 0.3.1, 0.3.0,
        0.2.0, each with its own heading, none marked unreleased; the 0.4.0 notes say they include 0.3.2."""
        import re
        text = (REPO / "README.md").read_text(encoding="utf-8")
        def headings_of(md: str) -> list[str]:
            """Markdown headings outside fenced code blocks (a `# ` comment line in a shell block is no heading)."""
            prose = re.sub(r"^ *```.*?^ *```[^\n]*$", "", md, flags=re.M | re.S)
            return re.findall(r"^#{1,6} (.+)$", prose, flags=re.M)
        self.assertEqual(headings_of("## A\n```sh\n# a comment\n```\n  ```\n# indented block\n  ```\n## B\n"), ["A", "B"])
        headings = headings_of(text)
        slugs = {re.sub(r"[^a-z0-9 _-]", "", h.strip().lower()).replace(" ", "-") for h in headings}
        for anchor in re.findall(r"\]\(#([^)]+)\)", text):
            with self.subTest(anchor=anchor):
                self.assertIn(anchor, slugs)
        for anchor in ("changes-in-040", "changes-in-032", "changes-in-031", "changes-in-030", "changes-in-020",
                       "sampled-campaign-decoding", "campaign-rounds", "regression-sets"):
            self.assertIn(anchor, slugs)
        order = [h for h in headings if h.startswith("Changes")]
        self.assertEqual(order, ["Changes in 0.4.0", "Changes in 0.3.2", "Changes in 0.3.1", "Changes in 0.3.0",
                                 "Changes in 0.2.0"])
        self.assertNotIn("Unreleased", text)
        notes = section(f"Changes in {VERSION}")
        for words in ("[Changes in 0.3.2](#changes-in-032)", "gatedtrain setup eval-tree", "gatedtrain 0.8 contains"):
            with self.subTest(includes=words):
                self.assertIn(words, notes)

    def test_public_wording_has_no_private_labels(self):
        """The README, every shipped source file of the package and the empty replay stage's plan text describe what
        was measured in plain words: no work labels (G1-G3, milestones), no 'release candidate' or 'this branch'."""
        import re
        from gatedtrain_pack_text_gsm8k import stages
        package = REPO / "src" / "gatedtrain_pack_text_gsm8k"
        texts = [("README.md", (REPO / "README.md").read_text(encoding="utf-8"))]
        texts += [(str(f.relative_to(package)), f.read_text(encoding="utf-8")) for f in sorted(package.rglob("*"))
                  if f.suffix in (".py", ".yaml", ".toml", ".md") and "__pycache__" not in f.parts]
        plan = stages.EmptyReplay().plan(None).summary
        self.assertIn("not wired in this release", plan)
        texts.append(("EmptyReplay.plan", plan))
        for name, text in texts:
            flat = " ".join(text.split())
            # work labels (G1-G3, issue ids such as G-20), milestones, and references to unpublished plans
            for pattern in (r"\bG-?[0-9]+\b", r"[Mm]ilestone", r"release candidate", r"this branch",
                            r"[Cc]ampaign plan", r"\bthe plan records\b"):
                with self.subTest(file=name, pattern=pattern):
                    self.assertEqual(re.findall(pattern, flat), [])

    def test_known_limits_of_the_dev_job_and_the_gpu_runs(self):
        """The dev job's environment may differ from the keeper's sealed inference (cuda_arch, venv, image); what ran on
        a GPU is listed (the sampled generator in probes, no sampled campaign round); the memory bound applies to
        update_lora and the dev job reads the owner's host file."""
        flat = flat_readme()
        notes = flat[flat.index(f"## Changes in {VERSION}"):]
        notes = notes[:notes.index("## ", 3)]
        for words in ("TORCH_CUDA_ARCH_LIST", "the keeper's sealed inference does not set it",
                      "not the same build environment", "No sampled campaign round has run on a GPU", "generator-level probes",
                      "1,595 items"):
            with self.subTest(notes=words):
                self.assertIn(words, notes)
        self.assertNotIn("tested on the CPU only", notes)
        params = section("The pipeline params")
        self.assertIn("`check`, `train` and `update_lora` refuse a record whose bound", params)
        rounds = section("Campaign rounds")
        for words in ("not the same build environment", "gpu_mem_limit_gb", "malformed"):
            with self.subTest(rounds=words):
                self.assertIn(words, rounds)
        self.assertNotIn("sees the decoder of the sealed tests", rounds)

    def test_readme_states_the_measured_gpu_facts(self):
        """What ran on a GPU is stated as measured: the trained candidate's sampled pace (1,595 items x 4 seeds, 156.6 s,
        0.0217 s per generation, 147 answers at the 1,024-token cap), the letter prompt under the campaign sampler, the
        sampled dev job through the backend (500 rows, 53 s, 0.01 GPU hours); only a sampled campaign round has not run.
        The removed variable's effect is said as it is; the generator is registered by pack and name."""
        flat = flat_readme()
        notes = flat[flat.index(f"## Changes in {VERSION}"):]
        notes = notes[:notes.index("## ", 3)]
        sampled = section(SAMPLED_NOTES)
        for words in ("156.6 s", "0.0217 s per generation", "147", "1,024-token cap", "53 s", "0.01 GPU hours",
                      "500 dev rows"):
            with self.subTest(notes=words):
                self.assertIn(words, notes + sampled)
        for words in ("A trained model's pace under sampled decoding, and the letter prompt under sampling, are not "
                      "measured", "A sampled dev job through the backend is not yet measured"):
            self.assertNotIn(words, flat)
        self.assertIn("letter prompt was measured under the campaign sampler", notes + sampled)
        for words in ("every scorer lookup", "fails to import", "(ValueError)", "journal"):
            with self.subTest(removed=words):
                self.assertIn(words, notes)
        # each pace with its basis: generation only (start-up excluded) or the whole container run (start-up included);
        # 6,380 generations = 1,595 items x 4 seeds (validation runs V1, V2: total, start-up and generation seconds)
        gens = 1595 * 4
        for total, startup, basis_gen, basis_all in ((123.5, 27.4, "0.0151 s per generation, start-up excluded",
                                                      "0.0194 s per generation with start-up"),
                                                     (156.6, 17.9, "0.0217 s per generation, start-up excluded",
                                                      "0.0245 s per generation with start-up")):
            self.assertEqual(f"{(total - startup) / gens:.4f}", basis_gen.split()[0])
            self.assertEqual(f"{total / gens:.4f}", basis_all.split()[0])
            for words in (basis_gen, basis_all):
                with self.subTest(basis=words):
                    self.assertIn(words, sampled)
        self.assertNotIn("0.0151 s per generation, start-up included", flat)
        self.assertNotIn("LoRA settings (rank 16, alpha 32, all seven projections, learning rate 5e-5) are not measured",
                         flat)
        gpu = section("Settings that depend on the GPU")
        self.assertNotIn("the generator's hash is registered", gpu)
        self.assertIn("signed environment record", gpu)


if __name__ == "__main__":
    unittest.main()
