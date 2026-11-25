"""Regression set pointers, the `mc_letter` scorer registration and the converter."""

import hashlib
import io
import json
import re
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib import metadata
from pathlib import Path

from gatedtrain.canonical import file_sha256
from gatedtrain.errors import Refused

import gatedtrain_pack_text_gsm8k
from gatedtrain_pack_text_gsm8k import answer, generate_vllm, regression, scenario

PACKAGE = Path(gatedtrain_pack_text_gsm8k.__file__).resolve().parent
LETTERS = "ABCD"


def mmlu_row(i, answer_value=None, **extra):
    row = {"question": f"Question number {i}?", "subject": "x",
           "choices": [f"c{i}a", f"c{i}b", f"c{i}c", f"c{i}d"], "answer": i % 4 if answer_value is None else answer_value}
    row.update(extra)
    return row


class ConvertTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.src, self.dst = self.tmp / "src.jsonl", self.tmp / "dst.jsonl"

    def write(self, rows, raw=None):
        text = raw if raw is not None else "".join(json.dumps(r) + "\n" for r in rows)
        self.src.write_text(text, encoding="utf-8")

    def test_converts_to_sentinel_string_input_and_letter_label(self):
        self.write([mmlu_row(i) for i in range(regression.MIN_ROWS)])
        summary = regression.convert(self.src, self.dst)
        self.assertEqual((summary["rows"], summary["duplicates"], summary["refused"]), (regression.MIN_ROWS, 0, []))
        rows = [json.loads(x) for x in self.dst.read_text(encoding="utf-8").split("\n") if x]
        self.assertEqual(len(rows), regression.MIN_ROWS)
        self.assertEqual(rows[1], {"input": f"{generate_vllm.MC4_SENTINEL}\nQuestion number 1?\nA. c1a\nB. c1b\nC. c1c\nD. c1d",
                                   "label": "B"})
        self.assertEqual(set(rows[0]), {"input", "label"})
        self.assertTrue(all(isinstance(r["input"], str) for r in rows))
        # the prompt built from the converted row is the letter prompt, and the label is what the scorer reads
        self.assertIn("<answer>", generate_vllm.build_prompt(rows[1]["input"]))
        self.assertTrue(answer.label_ok_mc(rows[1]["label"]))

    def test_accepts_letter_answers_and_arc_shape(self):
        rows = [mmlu_row(i, "C") for i in range(regression.MIN_ROWS - 1)]
        rows.append({"question": "arc?", "choices": {"text": ["a", "b", "c", "d"], "label": ["A", "B", "C", "D"]},
                     "answerKey": "D"})
        self.write(rows)
        regression.convert(self.src, self.dst)
        last = json.loads(self.dst.read_text(encoding="utf-8").split("\n")[-2])
        self.assertEqual(last["label"], "D")

    def test_convert_refuses_short_file_with_count(self):
        self.write([mmlu_row(i) for i in range(100)])
        with self.assertRaises(Refused) as ctx:
            regression.convert(self.src, self.dst)
        msg = str(ctx.exception)
        self.assertIn("100", msg)
        self.assertIn(f"{regression.MIN_ROWS:,}", msg)
        self.assertIn("more", msg)
        self.assertFalse(self.dst.exists())

    def test_short_count_is_after_duplicates(self):
        self.write([mmlu_row(i % 10) for i in range(regression.MIN_ROWS + 50)])
        with self.assertRaises(Refused) as ctx:
            regression.convert(self.src, self.dst)
        self.assertIn("10 ", str(ctx.exception))

    def test_convert_refuses_bad_line_by_number(self):
        rows = [mmlu_row(i) for i in range(5)]
        lines = [json.dumps(r) for r in rows]
        lines[2] = "{not json"
        lines[4] = json.dumps({**rows[4], "choices": ["only", "three", "x"]})
        self.write(None, raw="\n".join(lines) + "\n")
        summary = regression.convert(self.src, self.dst)
        self.assertEqual(summary["rows"], 0)
        self.assertEqual([r["line"] for r in summary["refused"]], [3, 5])
        self.assertFalse(self.dst.exists())
        self.assertNotIn("three", json.dumps(summary))        # no row content in refusals

    def test_bad_labels_are_refused_by_line(self):
        for bad in (4, -1, "E", True, [], 1.5):
            with self.subTest(bad=bad):
                self.write([mmlu_row(0), mmlu_row(1, bad)])
                summary = regression.convert(self.src, self.dst)
                self.assertEqual([r["line"] for r in summary["refused"]], [2])

    def test_duplicates_counted_conflicts_refused(self):
        self.write([mmlu_row(0), mmlu_row(0), mmlu_row(1)])
        with self.assertRaises(Refused) as ctx:           # short, but only after duplicates are counted
            regression.convert(self.src, self.dst)
        self.assertIn("2 ", str(ctx.exception))
        self.write([mmlu_row(0, 0), mmlu_row(0, 1)])
        summary = regression.convert(self.src, self.dst)
        self.assertEqual([r["line"] for r in summary["refused"]], [2])

    def test_dedup_is_by_rendered_input_hash(self):
        a = mmlu_row(0)
        same_stem = {**mmlu_row(0), "choices": ["w", "x", "y", "z"], "answer": 2}
        rendered = regression._parse(json.dumps(a))[1]
        self.assertEqual(regression.input_hash(rendered), hashlib.sha256(rendered.encode("utf-8")).hexdigest())
        self.write([a, same_stem, a] + [mmlu_row(i) for i in range(1, regression.MIN_ROWS)])
        summary = regression.convert(self.src, self.dst)
        self.assertEqual((summary["rows"], summary["duplicates"]), (regression.MIN_ROWS + 1, 1))   # two rows for one stem

    def test_same_rendered_input_with_two_labels_is_refused_by_line(self):
        self.write([mmlu_row(0, 0), mmlu_row(0, 1)])
        summary = regression.convert(self.src, self.dst)
        self.assertEqual([r["line"] for r in summary["refused"]], [2])
        self.assertNotIn("c0a", json.dumps(summary))

    def test_refused_list_is_capped_but_counted(self):
        self.write(None, raw="not json\n" * (regression.MAX_REFUSED_SHOWN + 25))
        summary = regression.convert(self.src, self.dst)
        self.assertEqual(len(summary["refused"]), regression.MAX_REFUSED_SHOWN)
        self.assertEqual(summary["refused_total"], regression.MAX_REFUSED_SHOWN + 25)
        self.assertEqual(summary["refused"][-1]["line"], regression.MAX_REFUSED_SHOWN)
        self.assertFalse(self.dst.exists())

    def test_oversized_source_refused_before_reading(self):
        self.write([mmlu_row(0)])
        old = regression.MAX_SOURCE_BYTES
        regression.MAX_SOURCE_BYTES = 10
        self.addCleanup(setattr, regression, "MAX_SOURCE_BYTES", old)
        with self.assertRaises(Refused) as ctx:
            regression.convert(self.src, self.dst)
        self.assertIn("larger", str(ctx.exception))

    def test_output_follows_umask_and_leaves_no_temp_file(self):
        import os, stat
        self.write([mmlu_row(i) for i in range(regression.MIN_ROWS)])
        old = os.umask(0o077)
        try:
            regression.convert(self.src, self.dst)
        finally:
            os.umask(old)
        self.assertEqual(stat.S_IMODE(self.dst.stat().st_mode), 0o600)
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()), ["dst.jsonl", "src.jsonl"])

    def test_crash_while_writing_leaves_no_destination(self):
        from unittest import mock
        self.write([mmlu_row(i) for i in range(regression.MIN_ROWS)])
        with mock.patch.object(regression.os, "fsync", side_effect=OSError("disk")):
            with self.assertRaises(OSError):
                regression.convert(self.src, self.dst)
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()), ["src.jsonl"])

    def test_existing_dst_refused_and_empty_src_refused(self):
        self.dst.write_text("x", encoding="utf-8")
        self.write([mmlu_row(0)])
        with self.assertRaises(Refused):
            regression.convert(self.src, self.dst)
        self.dst.unlink()
        self.write(None, raw="")
        with self.assertRaises(Refused):
            regression.convert(self.src, self.dst)

    def test_expected_sha256(self):
        self.write([mmlu_row(i) for i in range(regression.MIN_ROWS)])
        real = hashlib.sha256(self.src.read_bytes()).hexdigest()
        with self.assertRaises(Refused) as ctx:
            regression.convert(self.src, self.dst, expect_sha256="0" * 64)
        self.assertIn("sha256", str(ctx.exception))
        self.assertFalse(self.dst.exists())
        with self.assertRaises(Refused):
            regression.convert(self.src, self.dst, expect_sha256="nothex")
        ok = regression.convert(self.src, self.dst, expect_sha256=real.upper())
        self.assertEqual((ok["src_sha256"], ok["sha256_checked"]), (real, True))
        self.dst.unlink()
        unchecked = regression.convert(self.src, self.dst)
        self.assertEqual((unchecked["src_sha256"], unchecked["sha256_checked"]), (real, False))

    def test_cli(self):
        self.write([mmlu_row(i) for i in range(regression.MIN_ROWS)])
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = regression.main(["--src", str(self.src), "--dst", str(self.dst)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out.getvalue())["rows"], regression.MIN_ROWS)
        self.assertIn("record", err.getvalue())               # tells the owner to record the sha256
        self.dst.unlink()
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = regression.main(["--src", str(self.src), "--dst", str(self.dst), "--expect-sha256", "1" * 64])
        self.assertEqual(code, 3)


class PointerTests(unittest.TestCase):
    def test_regression_sets_declares_licence_and_min_rows(self):
        self.assertIsInstance(scenario.REGRESSION_SETS, list)
        self.assertTrue(scenario.REGRESSION_SETS)
        for entry in scenario.REGRESSION_SETS:
            with self.subTest(name=entry.get("name")):
                for key in ("name", "source_pointer", "archive_sha256", "converter", "scorer", "licence", "min_rows"):
                    self.assertIn(key, entry)
                self.assertTrue(entry["licence"].strip())
                self.assertGreaterEqual(entry["min_rows"], 3190)
                self.assertEqual(entry["min_rows"], regression.MIN_ROWS)
                self.assertEqual(entry["scorer_params"], {})
                self.assertEqual(entry["margin"], regression.DEFAULT_MARGIN)
                self.assertEqual(regression.DEFAULT_MARGIN, 0.05)
                self.assertIn(entry["scorer"], scenario.SCORERS)
                self.assertEqual(entry["converter"], "gatedtrain-pack-text-gsm8k-regression")
                # a hash is never invented: either absent and flagged for the owner, or a real sha256 marked recorded
                if entry["archive_sha256"] is None:
                    self.assertEqual(entry["archive_sha256_status"], "owner-to-record")
                else:
                    self.assertRegex(entry["archive_sha256"], r"^[0-9a-f]{64}$")
                    self.assertEqual(entry["archive_sha256_status"], "recorded")
        names = [e["name"] for e in scenario.REGRESSION_SETS]
        self.assertEqual(len(names), len(set(names)))

    def test_scorer_registered_with_code_hash(self):
        entry = scenario.SCORERS["mc_letter"]
        self.assertIs(entry["fn"], answer.score_mc)
        self.assertEqual(entry["code_sha256"], file_sha256(Path(answer.__file__).resolve()))
        self.assertEqual(entry["id"], "mc_letter@0.1")
        self.assertEqual((entry["direction"], entry["range"]), ("higher_is_better", [0, 1]))
        self.assertIs(entry["label_ok"], answer.label_ok_mc)
        self.assertEqual(scenario.SCORERS["gsm8k_answer"]["id"], "gsm8k_answer@0.1")
        self.assertIn("mc_letter", scenario.SCENARIO.scorers)

    def test_pack_ships_no_data_files(self):
        allowed_suffix = {".py", ".txt", ".yaml", ".toml", ".lock"}
        for path in PACKAGE.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                with self.subTest(path=path.name):
                    self.assertIn(path.suffix, allowed_suffix)
                    self.assertLess(path.stat().st_size, 400_000)
        self.assertFalse(list(PACKAGE.rglob("*.jsonl")) + list(PACKAGE.rglob("*.parquet")) + list(PACKAGE.rglob("*.csv")))

    def test_console_script_is_declared(self):
        scripts = {ep.name: ep.value for ep in metadata.entry_points(group="console_scripts")
                   if ep.dist is not None and ep.dist.metadata["Name"] == "gatedtrain-pack-text-gsm8k"}
        self.assertEqual(scripts.get("gatedtrain-pack-text-gsm8k-regression"),
                         "gatedtrain_pack_text_gsm8k.regression:main")
        self.assertIn("gatedtrain-pack-text-gsm8k-data", scripts)


if __name__ == "__main__":
    unittest.main()
