"""Convert a multiple-choice source file to the intake format of a regression set (design 5.6), and the owner's
checklist for it.

The pack ships pointers (`scenario.REGRESSION_SETS`) and this converter, never data. The owner does, on the host:

1. Download the source named by the pointer and export it to JSONL: one object per line with `question` (string),
   `choices` (a list of exactly four strings, or the ARC form `{"text": [...], "label": [...]}`) and `answer` (an int
   0-3 or a letter A-D; ARC's `answerKey` is accepted too). This is the Hugging Face MMLU layout.
2. Run the converter. It prints the sha256 of the source file it read. Record that hash (the pointer's
   `archive_sha256` is `None` with status `owner-to-record`, because the author has no network and never invents a
   hash) and pass it back as `--expect-sha256` from then on, so a changed file is refused. Without
   `--expect-sha256` the converter still converts, reports `sha256_checked: false` and says on stderr to record the
   hash: refusing outright would block the first conversion, which is the only way to learn the hash.
3. Hand the output to `campaign add-regression` (or the keeper's regression intake) and confirm the set's hash.

Each output row is `{"input": <string>, "label": "A".."D"}`. The input is the string `generate_vllm.MC4_SENTINEL`, a
newline, the question, then `A. ...` to `D. ...` on their own lines. The sentinel makes the generator use its letter
prompt (the keeper runs one generator per model and has no per-set prompt: this is a pack-level workaround, and a
per-set prompt in the registration is the proper fix for a later version). Duplicates are found by the sha256 of the
rendered input (question and choices): the first is kept and the count is reported; the same rendered input with
another label is refused; the same stem with other choices is a different row.
Refusals name line numbers and reasons only, never row content, because the data may be sealed later. Fewer than
`MIN_ROWS` rows after de-duplication is refused with the count and the fix.

Default set (author's recollection, UNVERIFIED: verify licence and counts before relying on it): MMLU test split,
about 14,000 four-choice questions over 57 subjects, MIT licence. ARC (Challenge+Easy, about 7,700 rows, CC BY-SA
4.0) and OpenBookQA (about 5,900 rows) were the other candidates; both have some items without four choices, which
this converter refuses by line, so MMLU needs no filtering. Measured on no real file: no network was available.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from gatedtrain.errors import Problem, Refused

from .generate_vllm import MC4_SENTINEL

# The rows a regression file needs at the default margin 0.05 (DEFAULT_MARGIN): gatedtrain's regression plan seals
# 1,595 of 3,190 rows (sealed_eval.regression_size; design 5.6, minimum rows >= 3,190; a test checks the value against
# gatedtrain's sizing, so it is not changed). A larger margin needs fewer rows: margin 0.10 seals 399 of 798. Note
# (README known limits): campaign rounds decode sampled (stages.ROUND_DECODING), and 1,595 sealed items take about
# 194 s per arm against the keeper's 1,200 s evaluation limit; under greedy decoding they do not fit, and neither do
# 399 (margin 0.10). The converter asks for 3,190 rows, which serves every margin (the keeper seals only what the
# margin needs and releases the rest).
MIN_ROWS = 3190
LETTERS = "ABCD"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


# The source is read whole; MMLU's test split is a few MB, so this bound only stops a wrong or hostile file.
MAX_SOURCE_BYTES = 256 * 1024 * 1024
# The refusal list in the summary shows at most this many lines (the total is always given in `refused_total`).
MAX_REFUSED_SHOWN = 100
# d_R, the non-inferiority margin the pointer proposes (design 5.6 call); the person confirms it.
DEFAULT_MARGIN = 0.05


def input_hash(rendered: str) -> str:
    """sha256 of the rendered input string (question and choices): the key for de-duplication."""
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def _choices(row: dict) -> list[str] | None:
    ch = row.get("choices")
    if isinstance(ch, dict):
        ch = ch.get("text") if ch.get("label") in (list("ABCD"), list("1234")) else None
    if not isinstance(ch, list) or len(ch) != 4 or not all(isinstance(c, str) for c in ch):
        return None
    return ch


def _letter(value: Any) -> str | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and 0 <= value <= 3:
        return LETTERS[value]
    if isinstance(value, str) and value in tuple(LETTERS):
        return value
    if isinstance(value, str) and value in ("1", "2", "3", "4"):    # ARC's numeric keys
        return LETTERS[int(value) - 1]
    return None


def _parse(line: str) -> tuple[str, str, str] | str:
    """(question, rendered input, label) or the reason the line is refused."""
    try:
        row = json.loads(line)
    except ValueError:
        return "not valid JSON"
    if not isinstance(row, dict) or not isinstance(row.get("question"), str) or not row["question"].strip():
        return "not an object with a non-empty string 'question'"
    choices = _choices(row)
    if choices is None:
        return "'choices' is not exactly four strings"
    label = _letter(row["answer"] if "answer" in row else row.get("answerKey"))
    if label is None:
        return "the answer is not 0-3 or A-D"
    body = row["question"] + "".join(f"\n{LETTERS[i]}. {c}" for i, c in enumerate(choices))
    return row["question"], f"{MC4_SENTINEL}\n{body}", label


def _write_new(dst: Path, data: bytes) -> None:
    """Create `dst` (which must not exist) with `data`, all or nothing: written and synced to a temporary file beside
    it, then linked to `dst` (a link fails if `dst` appeared meanwhile) and the temporary name removed. The mode follows
    the owner's umask. (data.py still writes in place and sets 0644: an inconsistency kept to leave it unchanged.)"""
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o666)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, dst)
        except FileExistsError:
            raise Refused([Problem("TXT-1", "dst", "the destination file already exists",
                                   "choose a new --dst")]) from None
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass


def convert(src: Path, dst: Path, expect_sha256: str | None = None) -> dict[str, Any]:
    """Write `dst` and return `{"rows", "duplicates", "refused", "src_sha256", "sha256_checked"}`. When any line is
    refused nothing is written. Raises Refused for an existing destination, an unreadable or empty source, a source
    whose sha256 is not `expect_sha256`, or fewer than `MIN_ROWS` rows after de-duplication."""
    dst = Path(dst)
    if os.path.lexists(dst):
        raise Refused([Problem("TXT-1", "dst", "the destination file already exists", "choose a new --dst")])
    if expect_sha256 is not None:
        expect_sha256 = expect_sha256.lower()
        if not _SHA256.match(expect_sha256):
            raise Refused([Problem("TXT-1", "expect_sha256", "not a 64-digit hex sha256",
                                   "pass the hash the converter printed when you first read the file")])
    try:
        if Path(src).stat().st_size > MAX_SOURCE_BYTES:
            raise Refused([Problem("TXT-1", "src", f"the source is larger than {MAX_SOURCE_BYTES} bytes",
                                   "pass the JSONL export of one split, not an archive")])
        raw = Path(src).read_bytes()
        text = raw.decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise Refused([Problem("TXT-1", "src", f"cannot read the source as UTF-8 ({type(exc).__name__})",
                               "pass a UTF-8 JSONL file")]) from None
    digest = hashlib.sha256(raw).hexdigest()
    if expect_sha256 is not None and digest != expect_sha256:
        raise Refused([Problem("TXT-1", "src", "the source's sha256 is not the expected one (it is not the file the "
                               "owner recorded)", "download the recorded file again, or record the new hash on purpose")])
    lines = text.split("\n")  # never splitlines(): a question may hold U+2028
    if lines and lines[-1] == "":
        lines.pop()
    if not lines:
        raise Refused([Problem("TXT-1", "src", "the source file holds no row (it is empty)",
                               "pass the JSONL export, one question object per line")])
    seen: dict[str, str] = {}
    kept: list[tuple[str, str]] = []
    refused: list[dict[str, Any]] = []
    duplicates = 0
    for no, line in enumerate(lines, 1):
        got = _parse(line)
        if isinstance(got, str):
            refused.append({"line": no, "reason": got})
            continue
        question, rendered, label = got
        key = input_hash(rendered)
        if key in seen:
            if seen[key] != label:
                refused.append({"line": no, "reason": "the same question and choices have a different label on an "
                                "earlier line"})
            else:
                duplicates += 1
            continue
        seen[key] = label
        kept.append((rendered, label))
    summary = {"rows": 0, "duplicates": duplicates, "refused": refused[:MAX_REFUSED_SHOWN],
               "refused_total": len(refused), "src_sha256": digest,
               "sha256_checked": expect_sha256 is not None}
    if refused:
        return summary
    if len(kept) < MIN_ROWS:
        raise Refused([Problem("TXT-1", "src", f"only {len(kept)} distinct questions after removing {duplicates} "
                               f"duplicates; a regression set needs at least {MIN_ROWS:,}",
                               f"use a source with {MIN_ROWS - len(kept):,} more distinct questions (the full split)")])
    data = "".join(json.dumps({"input": i, "label": lab}, ensure_ascii=False) + "\n" for i, lab in kept).encode("utf-8")
    _write_new(dst, data)
    summary["rows"] = len(kept)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="gatedtrain-pack-text-gsm8k-regression", description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True, type=Path, help="JSONL export of the source (question, choices, answer)")
    ap.add_argument("--dst", required=True, type=Path, help="intake JSONL to create (must not exist)")
    ap.add_argument("--expect-sha256", help="the sha256 of --src that the owner recorded; a different file is refused")
    args = ap.parse_args(argv)
    try:
        summary = convert(args.src, args.dst, args.expect_sha256)
    except Refused as exc:
        print(str(exc), file=sys.stderr)
        return 3
    if not summary["sha256_checked"]:
        print(f"source sha256 {summary['src_sha256']}: record this hash (owner) and pass it as --expect-sha256 next time",
              file=sys.stderr)
    print(json.dumps(summary))
    return 3 if summary["refused"] else 0


if __name__ == "__main__":
    sys.exit(main())
