"""Small CLI for the values a manifest needs.

    python -m triplicate hash <path>     # weights digest, for --weights-sha256
    python -m triplicate id <manifest>   # run id of a written manifest
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from triplicate.manifest import Manifest, sha256_file


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="triplicate", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    hash_cmd = sub.add_parser("hash", help="SHA-256 of a file")
    hash_cmd.add_argument("path", type=Path)

    id_cmd = sub.add_parser("id", help="run id of a manifest on disk")
    id_cmd.add_argument("path", type=Path)

    args = parser.parse_args(argv)

    if args.command == "hash":
        if not args.path.is_file():
            print(f"not a file: {args.path}", file=sys.stderr)
            return 1
        print(sha256_file(args.path))
        return 0

    if args.command == "id":
        print(Manifest.read(args.path).run_id)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
