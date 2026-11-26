"""`gatedtrain-pack-text-gsm8k-deployment`: print the deployment of this pack's campaign rounds as JSON
`{sampler, eval_seeds}` (`stages.round_deployment()`, the round decoding `stages.ROUND_DECODING`).

The person writes it to a file and passes that file to `gatedtrain campaign create --deployment FILE`: the campaign
confirmation then names the decoding mode, and the keeper pins this deployment from the start, so every round's
registration (which `gsm8k_use_chain_head` builds from the same constant) must equal it. gatedtrain itself holds no
pack constant; this command is where the pack states its round decoding.
"""

from __future__ import annotations

import argparse
import sys

from gatedtrain.canonical import canonical_json

from .stages import ROUND_DECODING, round_deployment


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="gatedtrain-pack-text-gsm8k-deployment",
        description=f"Print the deployment of the pack's campaign rounds ({ROUND_DECODING} decoding) as JSON, for "
                    "`gatedtrain campaign create --deployment FILE`.")
    ap.parse_args(argv)
    sys.stdout.write(canonical_json(round_deployment()).decode("utf-8") + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
