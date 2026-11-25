"""The generator's two prompts: the math prompt is unchanged for every item without the sentinel, and an item that
starts with the multiple-choice sentinel gets the letter prompt."""

import hashlib
import json
import unittest
from pathlib import Path

from gatedtrain_pack_text_gsm8k import generate_vllm as gen

FIXTURES = Path(__file__).parent / "fixtures"
# Recorded from the generator BEFORE the sentinel change (0.1.0 behaviour): sha256 over every GSM8K fixture question's
# formatted prompt (utf-8, each followed by one NUL byte), and over the bare template.
ANCHOR_CORPUS_SHA256 = "9ad1293adf42ba7512c96d10f927040663050cd0feacfac932d839aab8a56594"
ANCHOR_TEMPLATE_SHA256 = "1d67598989ff8bbffbf52e9a9a4312a2c308a2f3f5090965b69fe5d07f50cb28"
BODY = "Which gas is most abundant?\nA. Oxygen\nB. Nitrogen\nC. Argon\nD. Neon"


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


class ScriptTests(unittest.TestCase):
    """The script itself sends the built prompt to the chat template (stand-in vLLM)."""

    def test_script_uses_build_prompt(self):
        import os, subprocess, sys, tempfile, shutil
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        (tmp / "out").mkdir()
        (tmp / "model").mkdir()
        items = [{"item_id": 0, "input": "What is 2 + 3?"}, {"item_id": 1, "input": f"{gen.MC4_SENTINEL}\n{BODY}"}]
        (tmp / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")
        (tmp / "sampler.json").write_text(json.dumps({"sampler": {"name": "vllm", "temperature": 0.0, "top_p": 1.0,
                                          "max_new_tokens": 64, "enable_thinking": False}, "seeds": [1]}))
        record = tmp / "rec.jsonl"
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(Path(__file__).parent / "fakevllm"),
               "FAKEVLLM_RECORD": str(record), "HOME": str(tmp)}
        res = subprocess.run([sys.executable, str(Path(gen.__file__)), "--items", str(tmp / "items.jsonl"),
                              "--sampler", str(tmp / "sampler.json"), "--model", str(tmp / "model"),
                              "--out", str(tmp / "out")], capture_output=True, text=True, env=env, cwd=tmp, timeout=60)
        self.assertEqual(res.returncode, 0, res.stderr)
        sent = [d["messages"][0]["content"] for d in map(json.loads, record.read_text().split("\n")[:-1])
                if d["event"] == "chat_template"]
        self.assertEqual(sent, [gen.PROMPT.format("What is 2 + 3?"), gen.MC_PROMPT.format(BODY)])


if __name__ == "__main__":
    unittest.main()
