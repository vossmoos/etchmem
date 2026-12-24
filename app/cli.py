"""
Command line helpers.

    python -m app.cli validate [folder]   check a configuration folder; exit 1 on problems
    python -m app.cli keygen [name]       print a new key for an agent or a UI operator

`validate` is meant for the configuration repository's CI: a change that does
not pass here would be refused by a running etchmem as well (which then keeps
the last good configuration).
"""
from __future__ import annotations

import argparse
import os
import secrets
import sys


def _validate(folder: str) -> int:
    from app.configstream import read_folder
    if not os.path.isdir(folder):
        print(f"{folder}: no such folder", file=sys.stderr)
        return 1
    snap, problems = read_folder(folder, os.path.join(folder, "ext"))
    for p in problems:
        print(f"error: {p}", file=sys.stderr)
    reg = snap.registry
    print(f"{folder}: {len(reg.specs)} properties, {len(reg.entities)} subject types, "
          f"{len(reg.sources)} sources, {len(snap.collections)} collections, "
          f"{len(snap.agents)} agents")
    if problems:
        print(f"{len(problems)} problem(s)", file=sys.stderr)
        return 1
    print("ok")
    return 0


def _keygen(name: str | None) -> int:
    from app.configstream import agent_key
    key = "etch_" + secrets.token_urlsafe(32)
    if name:
        env = agent_key(name).upper()
        print(f"# agent:    ETCHMEM_AGENT__{env}__KEY={key}")
        print(f"# operator: ETCHMEM_UI_TOKEN__{env}={key}")
        print("# Set ONE of the two in etchmem's environment, and give the key to that "
              "agent or person.")
    else:
        print(key)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="etchmem")
    sub = parser.add_subparsers(dest="command", required=True)
    v = sub.add_parser("validate", help="check a configuration folder")
    v.add_argument("folder", nargs="?", default=None)
    k = sub.add_parser("keygen", help="print a new key")
    k.add_argument("name", nargs="?", default=None)
    args = parser.parse_args(argv)
    if args.command == "validate":
        from app.config import settings
        return _validate(args.folder or settings.config_dir or "./config")
    return _keygen(args.name)


if __name__ == "__main__":
    sys.exit(main())
