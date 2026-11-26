"""The generator's two prompts: the math prompt is unchanged for every item without the sentinel, and an item that
starts with the multiple-choice sentinel gets the letter prompt."""

import hashlib
import json
import unittest
from pathlib import Path

from gatedtrain_pack_text_gsm8k import generate_vllm as gen

FIXTURES = Path(__file__).parent / "fixtures"
# Recorded from the generator BEFORE the sentinel change (0.1.0 behaviour), and derived again from the public 0.2.0
# generator (same values: 0.2.0 changed the engine and sampling arguments, not the prompt): sha256 over every GSM8K
# fixture question's formatted prompt (utf-8, each followed by one NUL byte), and over the bare template.
ANCHOR_CORPUS_SHA256 = "9ad1293adf42ba7512c96d10f927040663050cd0feacfac932d839aab8a56594"
ANCHOR_TEMPLATE_SHA256 = "1d67598989ff8bbffbf52e9a9a4312a2c308a2f3f5090965b69fe5d07f50cb28"
# sha256 of the letter prompt's template (utf-8) as MEASURED for tag compliance (README, "How a multiple-choice item
# is prompted"). A new text needs a new measurement on the base and a trained model before this value changes.
MC_PROMPT_SHA256 = "9f2ed3fbab8a6bf982374df6c6e108926e3bb3439641a3ae754c82a08fd08aa7"
# The answer form the scorer `mc_letter` reads; the letter prompt states it before and after the question.
ANSWER_FORM = "<answer>X</answer>"
BODY = "Which gas is most abundant?\nA. Oxygen\nB. Nitrogen\nC. Argon\nD. Neon"
REPO = Path(gen.__file__).resolve().parent.parent.parent


def corpus():
    out = []
    for name in ("gsm8k-mini", "gsm8k-groups"):
        for line in (FIXTURES / f"{name}.jsonl").read_text(encoding="utf-8").split("\n"):
            if line:
                out.append(json.loads(line)["question"])
    return out


class PromptTests(unittest.TestCase):
    def test_math_prompts_are_byte_identical_to_0_1_0(self):
        qs = corpus()
        self.assertEqual(len(qs), 16)
        h = hashlib.sha256()
        for q in qs:
            h.update(gen.build_prompt(q).encode("utf-8") + b"\0")
        self.assertEqual(h.hexdigest(), ANCHOR_CORPUS_SHA256)
        self.assertEqual(hashlib.sha256(gen.PROMPT.encode("utf-8")).hexdigest(), ANCHOR_TEMPLATE_SHA256)

    def test_sentinel_item_gets_the_letter_prompt_and_loses_the_sentinel_line(self):
        prompt = gen.build_prompt(f"{gen.MC4_SENTINEL}\n{BODY}")
        self.assertEqual(prompt, gen.MC_PROMPT.format(BODY))
        self.assertNotIn(gen.MC4_SENTINEL, prompt)
        self.assertIn("<answer>", prompt)
        self.assertIn(BODY, prompt)
        self.assertNotIn("The answer is", prompt)

    def test_sentinel_not_at_the_very_start_does_not_trigger(self):
        for text in (f" {gen.MC4_SENTINEL}\n{BODY}", f"\n{gen.MC4_SENTINEL}\n{BODY}", f"x {gen.MC4_SENTINEL}\n{BODY}",
                     f"{gen.MC4_SENTINEL} {BODY}", gen.MC4_SENTINEL, gen.MC4_SENTINEL.upper() + "\n" + BODY):
            with self.subTest(text=text):
                self.assertEqual(gen.build_prompt(text), gen.PROMPT.format(text))

    def test_non_string_items_keep_the_base_behaviour(self):
        for value in (7, None, ["x"], {"q": 1}):
            with self.subTest(value=value):
                self.assertEqual(gen.build_prompt(value), gen.PROMPT.format(value))

    def test_sentinel_is_one_ascii_line(self):
        self.assertTrue(gen.MC4_SENTINEL.isascii())
        self.assertNotIn("\n", gen.MC4_SENTINEL)
        self.assertTrue(gen.MC4_SENTINEL)

    def test_letter_prompt_is_the_measured_one(self):
        self.assertEqual(hashlib.sha256(gen.MC_PROMPT.encode("utf-8")).hexdigest(), MC_PROMPT_SHA256)

    def test_letter_prompt_has_one_slot_and_states_the_form_before_and_after_the_question(self):
        self.assertEqual(gen.MC_PROMPT.count("{}"), 1)
        head, tail = gen.MC_PROMPT.split("{}")
        self.assertNotIn("{", head + tail)
        self.assertNotIn("}", head + tail)
        self.assertIn(ANSWER_FORM, head)
        self.assertIn(ANSWER_FORM, tail)
        self.assertTrue(gen.MC_PROMPT.isascii())

    def test_braces_in_a_question_are_inert(self):
        """`str.format` reads only the template: braces in an item's text reach the model as they are."""
        body = "Is {} or {0} or {x} or }{ or {{ the set {1, 2}?\nA. a\nB. b\nC. c\nD. d"
        head, tail = gen.MC_PROMPT.split("{}")
        self.assertEqual(gen.build_prompt(f"{gen.MC4_SENTINEL}\n{body}"), head + body + tail)
        math_head, math_tail = gen.PROMPT.split("{}")
        self.assertEqual(gen.build_prompt(body), math_head + body + math_tail)

    def test_readme_records_the_generator_hash(self):
        """The release notes name the hash of this generator file (`sha256:<hex>`, the form gatedtrain's
        `file_sha256` reports), which changes with every prompt change."""
        digest = "sha256:" + hashlib.sha256(Path(gen.__file__).read_bytes()).hexdigest()
        self.assertIn(f"`{digest}`", (REPO / "README.md").read_text(encoding="utf-8"))

    def test_readme_states_how_the_generator_file_reaches_the_records(self):
        """A registration names the generator by pack and name only; the file's content reaches the keeper's signed
        environment record (per-distribution `files_sha256`). The notes must not claim a generator hash in the
        registration."""
        flat = " ".join((REPO / "README.md").read_text(encoding="utf-8").split())
        self.assertNotIn("names another generator hash", flat)
        self.assertIn("environment record", flat)
        self.assertIn("`files_sha256`", flat)


class ScriptTests(unittest.TestCase):
    """The script itself sends the built prompt to the chat template (stand-in vLLM)."""

    def test_script_uses_build_prompt(self):
        """Both decodings of the pack (0.2.0: greedy by default, sampled kept) send the built prompts; the greedy
        sampler runs vLLM one request at a time with prefix caching off and passes no seed."""
        import os, subprocess, sys, tempfile, shutil
        from gatedtrain_pack_text_gsm8k import stages
        for decoding, (sampler, _) in stages.DECODINGS.items():
            with self.subTest(decoding=decoding):
                tmp = Path(tempfile.mkdtemp())
                self.addCleanup(shutil.rmtree, tmp, True)
                (tmp / "out").mkdir()
                (tmp / "model").mkdir()
                items = [{"item_id": 0, "input": "What is 2 + 3?"},
                         {"item_id": 1, "input": f"{gen.MC4_SENTINEL}\n{BODY}"}]
                (tmp / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")
                (tmp / "sampler.json").write_text(json.dumps({"sampler": sampler, "seeds": [1]}))
                record = tmp / "rec.jsonl"
                env = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(Path(__file__).parent / "fakevllm"),
                       "FAKEVLLM_RECORD": str(record), "HOME": str(tmp)}
                res = subprocess.run([sys.executable, str(Path(gen.__file__)), "--items", str(tmp / "items.jsonl"),
                                      "--sampler", str(tmp / "sampler.json"), "--model", str(tmp / "model"),
                                      "--out", str(tmp / "out")], capture_output=True, text=True, env=env, cwd=tmp,
                                     timeout=60)
                self.assertEqual(res.returncode, 0, res.stderr)
                events = [json.loads(x) for x in record.read_text().split("\n")[:-1]]
                sent = [d["messages"][0]["content"] for d in events if d["event"] == "chat_template"]
                self.assertEqual(sent, [gen.PROMPT.format("What is 2 + 3?"), gen.MC_PROMPT.format(BODY)])
                [llm] = [d for d in events if d["event"] == "llm"]
                [run] = [d for d in events if d["event"] == "generate"]
                if decoding == "greedy":
                    self.assertEqual((llm["kwargs"]["max_num_seqs"], llm["kwargs"]["enable_prefix_caching"]),
                                     (1, False))
                    self.assertEqual(run["sampling"]["seed"], None)
                else:
                    self.assertNotIn("max_num_seqs", llm["kwargs"])
                    self.assertEqual(run["sampling"]["seed"], 1)

if __name__ == "__main__":
    unittest.main()
