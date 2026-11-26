"""Host-side checks for dependency drift, especially dependency version drift.
Run every time before publishing a new version of this RL eval and after bumping verifiers.

    uv run python -m sqlite_query_tuning.checks

The Dockerfile's offline gate proves the image can bootstrap a harness WITHOUT a network,
which is the property a lab running an offline cluster depends on. But it proves it against
a PEP 723 header that is DUPLICATED into the Dockerfile, because the image has no copy of
verifiers to read the real one from.

That duplication is the single piece of drift the gate cannot see: bump verifiers -> get a new
dependency list in the harness program and the gate keeps happily verifying the old dependency versions.
This module here closes that hole from the host, where both copies are readable.

KNOWN GAP: this compares the dependency list only. It does not check that the commands the
Dockerfile's gate replays (`pip install -U --user uv`, `uv sync --script --no-config`) still
match what verifiers actually runs at rollout time. It has no tests of its own and is run by
hand, not in CI.
"""

import ast
import re
import sys
from pathlib import Path

_DEPENDENCIES = re.compile(r"dependencies\s*=\s*(\[[^\]]*\])")


def _deps(text: str, source: str) -> list[str]:
    """The PEP 723 dependency list out of a source file's text.

    One regex for both files on purpose: in program.py the header is a comment block, in the
    Dockerfile it is that same comment block inside shell-quoted `printf` arguments. Matching
    the assignment rather than the surrounding syntax means neither file's formatting has to
    stay stable for this check to keep working."""
    match = _DEPENDENCIES.search(text)

    if match is None:
        raise SystemExit(f"no PEP 723 `dependencies = [...]` found in {source}")
    return sorted(ast.literal_eval(match.group(1)))


def main() -> int:
    from verifiers.v1.harnesses.bash import harness as bash_harness

    program = Path(bash_harness.__file__).with_name("program.py")
    dockerfile = Path(__file__).resolve().parents[1] / "Dockerfile"

    upstream = _deps(program.read_text(), str(program))
    staged = _deps(dockerfile.read_text(), str(dockerfile))

    print(f"verifiers harness : {upstream}")
    print(f"Dockerfile gate   : {staged}")

    if upstream != staged:
        print(
            "\nDRIFT: the Dockerfile's offline gate is verifying a dependency list that no\n"
            "longer matches the harness program. The image may be missing wheels the real\n"
            "rollout needs — and the build would still pass, because the gate only checks\n"
            "its own stale copy.\n"
            f"\n  only upstream: {sorted(set(upstream) - set(staged))}"
            f"\n  only staged  : {sorted(set(staged) - set(upstream))}\n"
            "\nUpdate the gate header AND the pinned versions in the Dockerfile, rebuild, "
            "and re-run this check.",
            file=sys.stderr,
        )
        return 1

    print("\nOK — the offline gate is verifying the harness's actual dependency list.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
