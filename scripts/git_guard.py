"""Antigravity PreToolUse guard for ODDSLOCK.

Reads the hook payload from stdin as JSON and returns a decision on stdout.
Denies `git add` / `git stage` / `git commit -a` commands that stage local
scratch outputs (reports/, screenshots/, clv_report*) or blanket-stage the
working tree (., ./, -A, --all, -u, --update), while allowing explicit dot-paths
like `.agents/hooks.json` or `.gitignore`.
Allows everything else.
"""

from __future__ import annotations

import json
import re
import shlex
import sys

SEGMENT_SPLIT_RE = re.compile(r"(?:&&|\|\||[;\n|])")
BLANKET_ADD_ARGS = {".", "./", "-A", "--all", "-u", "--update"}
FORBIDDEN_DIR_NAMES = {"reports", "screenshots"}
GIT_GLOBAL_OPTS_WITH_VALUE = {"-C", "-c", "--git-dir", "--work-tree", "--namespace"}


def _tokenize(segment: str) -> list[str]:
    try:
        return shlex.split(segment)
    except ValueError:
        return segment.split()


def _is_forbidden_path(token: str) -> str | None:
    norm = token.replace("\\", "/").strip()
    if norm in BLANKET_ADD_ARGS:
        return norm
    if "clv_report" in norm:
        return "clv_report"
    trimmed = norm.lstrip("./")
    parts = [p for p in trimmed.split("/") if p]
    if parts and parts[0] in FORBIDDEN_DIR_NAMES:
        return f"{parts[0]}/"
    return None


def _check_segment(segment: str) -> str | None:
    tokens = _tokenize(segment)
    if not tokens:
        return None

    # Locate the `git` invocation (ignoring leading env assignments like FOO=bar)
    idx = 0
    while idx < len(tokens) and "=" in tokens[idx] and not tokens[idx].startswith("-"):
        idx += 1
    if idx >= len(tokens) or tokens[idx] != "git":
        return None
    idx += 1

    # Skip git global options before the subcommand (e.g. `git -C repo add ...`)
    while idx < len(tokens) and tokens[idx].startswith("-"):
        opt = tokens[idx]
        idx += 1
        if opt in GIT_GLOBAL_OPTS_WITH_VALUE and idx < len(tokens):
            idx += 1

    if idx >= len(tokens):
        return None

    subcmd = tokens[idx]
    args = tokens[idx + 1 :]

    if subcmd in ("add", "stage"):
        for arg in args:
            if arg == "--":
                continue
            # Combined short flags such as `-Au` or `-Av`
            if arg.startswith("-") and not arg.startswith("--") and len(arg) > 2:
                if "A" in arg[1:] or "u" in arg[1:]:
                    return arg
                continue
            bad = _is_forbidden_path(arg)
            if bad:
                return bad
    elif subcmd == "commit":
        ci = 0
        while ci < len(args):
            arg = args[ci]
            ci += 1
            if arg == "--":
                break
            if arg in ("-m", "-F", "-C", "-c", "-t"):
                ci += 1
                continue
            if arg in ("-a", "--all"):
                return arg
            # Combined short flags like `-am` or `-aS`
            if arg.startswith("-") and not arg.startswith("--") and "a" in arg[1:]:
                return arg

    return None


def evaluate_command(command: str) -> tuple[str, str | None]:
    """Return ('allow', None) or ('deny', reason) for a shell command string."""
    for segment in SEGMENT_SPLIT_RE.split(command):
        bad = _check_segment(segment)
        if bad:
            return (
                "deny",
                (
                    "ODDSLOCK: never stage local scratch outputs or blanket-stage the repo "
                    f"({bad!r} in: {command[:200]}). "
                    "Stage only source files, e.g. git add api/server.py"
                ),
            )
    return ("allow", None)


def main() -> None:
    try:
        payload = json.load(sys.stdin)
    except Exception:
        print(json.dumps({"decision": "allow"}))
        return

    tool_call = payload.get("toolCall") or {}
    args = tool_call.get("args") or {}
    command = (
        args.get("CommandLine")
        or args.get("commandLine")
        or args.get("command")
        or ""
    )

    if tool_call.get("name") == "run_command" and command:
        decision, reason = evaluate_command(command)
        if decision == "deny":
            print(json.dumps({"decision": "deny", "reason": reason}))
            return

    print(json.dumps({"decision": "allow"}))


if __name__ == "__main__":
    main()
