"""The campaign deployment file (`gatedtrain-pack-text-gsm8k-deployment`): the JSON a person passes to
`gatedtrain campaign create --deployment FILE`, so that the campaign is confirmed with the pack's round decoding from
the start. Checked with gatedtrain's own code: the command line's file reader, the registration's deployment check and
the keeper's open check. No keeper runs."""

import contextlib
import io
import json
import shutil
import tempfile
import unittest
from importlib import metadata
from pathlib import Path

from gatedtrain.canonical import canonical_json
from gatedtrain.errors import Refused

from gatedtrain_pack_text_gsm8k import deployment, stages


class DeploymentFileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="tmp-deployment-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def printed(self, argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = deployment.main(argv)
        return code, out.getvalue()

    def test_prints_the_round_deployment(self):
        code, text = self.printed([])
        self.assertEqual(code, 0)
        self.assertEqual(text.encode("utf-8"), canonical_json(stages.round_deployment()) + b"\n")
        self.assertEqual(json.loads(text), {"sampler": stages.SAMPLED_SAMPLER, "eval_seeds": stages.SAMPLED_SEEDS})

    def test_output_passes_the_keepers_checks(self):
        """What the person writes to a file is what gatedtrain's `campaign create --deployment` reads, and the
        registration's deployment check and the keeper's open check accept it (a sampled deployment, valid without the
        greedy allowance)."""
        from gatedtrain import cli
        from gatedtrain.ainative.keeper.state import KeeperState
        from gatedtrain.registration import check_deployment
        _, text = self.printed([])
        path = self.tmp / "round-deployment.json"
        path.write_text(text, encoding="utf-8")
        read = cli._campaign_deployment(str(path))
        self.assertEqual(read, stages.round_deployment())
        self.assertEqual(check_deployment(read, greedy_allowed=False), [])
        self.assertEqual(KeeperState._campaign_deployment(read)["samples_per_item"], len(stages.SAMPLED_SEEDS))
        # the mutation: a greedy sampler with four seeds is refused by the same check (REG-GREEDY)
        bad = {**read, "sampler": dict(stages.GREEDY_SAMPLER)}
        self.assertTrue(check_deployment(bad))
        with self.assertRaises(Refused):
            KeeperState._campaign_deployment(bad)

    def test_takes_no_arguments(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            deployment.main(["--decoding", "greedy"])
        self.assertEqual(cm.exception.code, 2)

    def test_console_script_is_declared(self):
        scripts = {ep.name: ep.value for ep in metadata.entry_points(group="console_scripts")
                   if ep.dist is not None and ep.dist.metadata["Name"] == "gatedtrain-pack-text-gsm8k"}
        self.assertEqual(scripts.get("gatedtrain-pack-text-gsm8k-deployment"),
                         "gatedtrain_pack_text_gsm8k.deployment:main")


if __name__ == "__main__":
    unittest.main()
