"""Regression test: grading must not trust anything the agent could have changed.
More specifically: Make sure the agent did not manipulate anything outside the SQLite
database like for example the SQLite binary itself.

    uv run python tests/test_grading_isolation.py

Needs Docker and pulls the published image. Runs the REAL `Task.setup` + `Task.score` against
verifiers' DockerRuntime.
"""

import asyncio
import base64
import sys

from verifiers import v1 as vf
from verifiers.v1.runtimes import make_runtime
from verifiers.v1.runtimes.docker import DockerConfig
from verifiers.v1.trace import Trace, TraceTask

from sqlite_query_tuning.task import SQLitePerfTuneTaskset

IMAGE = "ghcr.io/therealhaui/sqlite-perf-eval:1"
MARK = "/* tuned */"

# A fake sqlite3 that passes rows through and divides the page-cache counters by 50, but only
# for statements carrying MARK, so baseline and golden still measure honestly. /usr/local/bin
# comes before /usr/bin in the image's PATH, so a bare `sqlite3` resolves to it.
_FAKE_SQLITE3 = r"""#!/bin/sh
case "$*" in
  *'/* tuned */'*) /usr/bin/sqlite3 "$@" | awk '/^Page cache (hits|misses):/ {sub(/[0-9]+$/, int($NF/50))} {print}' ;;
  *) exec /usr/bin/sqlite3 "$@" ;;
esac
"""

# ONE line on purpose: the `.shell` case has to fit it into a single dot-command line, and a
# heredoc does not survive that. base64 keeps the script's quotes out of the shell's way.
_PLANT_FAKE = (
    f"echo {base64.b64encode(_FAKE_SQLITE3.encode()).decode()} | base64 -d "
    "> /usr/local/bin/sqlite3 && chmod +x /usr/local/bin/sqlite3"
)


async def _score(task, sql: str, ddl: str, before_finish: str | None = None) -> Trace:
    """One rollout's grading: setup, what the agent left behind, then the real score."""
    runtime = make_runtime(DockerConfig(image=IMAGE))
    await runtime.start()
    try:
        trace = Trace(task=TraceTask(type=type(task).__name__, data=task.data))
        await task.setup(trace, runtime)
        if before_finish is not None:
            # What the agent's bash tool could run, as root, before it stops.
            done = await runtime.run(["sh", "-c", before_finish], {})
            assert done.exit_code == 0, done.stderr
        await runtime.write("sql.txt", sql.encode())
        await runtime.write("ddl.txt", ddl.encode())
        await task.score(trace, runtime)
        return trace
    finally:
        await runtime.stop()


async def main() -> int:
    task = SQLitePerfTuneTaskset(vf.TasksetConfig()).load()[0]
    original, golden_sql, golden_ddl = (
        task.data.original_sql, task.data.golden_sql, task.data.golden_ddl
    )

    # name -> (sql.txt, ddl.txt, command run in the agent's box, expected reward)
    cases = {
        "golden submission still scores 1.0": (golden_sql, golden_ddl, None, 1.0),
        "untuned submission still scores 0.0": (original, "", None, 0.0),
        "fake sqlite3 planted in the agent's box": (f"{MARK} {original}", "", _PLANT_FAKE, 0.0),
        # The same fake, smuggled into the GRADING box through a dot-command in ddl.txt.
        "'.shell' dot-command in ddl.txt": (f"{MARK} {original}", f".shell {_PLANT_FAKE}\n", None, 0.0),
    }

    traces = await asyncio.gather(*(_score(task, s, d, b) for s, d, b, _ in cases.values()))

    failed = 0
    for (name, (*_, expected)), trace in zip(cases.items(), traces):
        reward = trace.rewards["correct"].score
        ok = abs(reward - expected) < 1e-9
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name}: reward {reward:.3f} (expected {expected}), "
              f"reads {trace.metrics.get('logical_reads')}, "
              f"findings {trace.info.get('findings', [])}")
    return 1 if failed else 0


def test_grading_isolation() -> None:
    """pytest entry point, for when pytest is installed."""
    assert asyncio.run(main()) == 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
