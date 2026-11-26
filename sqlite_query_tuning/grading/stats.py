"""Reading SQLite's own execution counters out of a box, via the shell's `.stats on`.

Why the CLI and not the `sqlite3` Python module: CPython does not wrap `sqlite3_stmt_status()`
or `sqlite3_db_status()`, so from Python there is no way to ask "how many pages did that
statement touch". The shell exposes both.

TWO THINGS TO WATCH, both verified against this project's fixture:

1. The CLI and the Python module can be DIFFERENT libsqlite3 builds on the same machine
   (3.45.1 vs 3.53.1 on the development host, outside the image). The query planner changes between versions, so measuring with
   one while the agent explores with the other can grade a plan the agent never saw. Pin
   the version in the image (done currently in the Dockerfile).

2. `sqlite3` may not exist in a minimal image at all — python:3.11-slim ships the Python
   sqlite3 *module*, which is not the sqlite3 *binary*. Every function here degrades to
   "no measurement" rather than raising, so a missing CLI shows up as absent metrics
   instead of a failed rollout. Ensured by the current Dockerfile.
"""

import re

from verifiers import v1 as vf

from sqlite_query_tuning.grading.auxiliary import sqlite3_command

# Counters worth pulling out of a `.stats` block. Names are the eval's, not SQLite's, so
# the rest of the code never depends on the shell's exact wording.
#
# THIS IS A CURATED SUBSET, and the omissions are the point: `.stats` prints ~30 lines and
# recording all of them would put numbers on the trace that LOOK comparable but are not.
# Running the identical statement three times from a fresh process, the counters sort into
# three tiers:
#
#   1. Deterministic and plan-derived — bit-identical every run, and identical on any
#      machine running the same SQLite version. Everything below is from this tier.
#
#   2. Stable here, but allocator/build dependent — Memory Used, Pager/Schema Heap Usage,
#      Lookaside Slots Used, Largest Allocation, Memory used by prepared stmt. Reproducible
#      on this machine, yet a function of the SQLite build, malloc and page size, so they
#      would silently differ across images. Omitted: a number that is stable locally and
#      drifts across environments is worse than no number, because it invites comparison.
#
#   3. Genuinely unstable — `Read() system calls` (62, 48, 48) and `Bytes received by
#      read()` (184218, 126874, 126874) move with the OS page cache alone. `Bytes read from
#      storage` reads 0 here purely because the OS served everything from RAM. This would
#      measure the machine, not the query.
_COUNTERS = {

    # Pager traffic. hits+misses is the logical-read total this eval grades on; the split
    # is recorded separately so a surprising total can be diagnosed offline as cache state
    # versus an actual plan change, without re-running anything.
    "cache_hits": r"^Page cache hits:\s+(\d+)",
    "cache_misses": r"^Page cache misses:\s+(\d+)",

    # Non-zero spills mean the page cache was too small to hold the working set — a real
    # signal that a plan is thrashing rather than merely reading a lot.
    "cache_writes": r"^Page cache writes:\s+(\d+)",
    "cache_spills": r"^Page cache spills:\s+(\d+)",

    # sqlite3_stmt_status: plan shape. RECORDED, GRADER NEVER PAYS FOR.
    # This gets measured on this fixture. However, a reward on fullscan_steps would pay for
    # that, and "add indexes until no scans remain" is exactly the plausible policy
    # an LLM would converge on. The real metric is database block reads.
    "fullscan_steps": r"^Fullscan Steps:\s+(\d+)",
    "vm_steps": r"^Virtual Machine Steps:\s+(\d+)",
    "sort_operations": r"^Sort Operations:\s+(\d+)",

    # Non-zero means SQLite built a throwaway index at runtime because no usable one
    # existed — a direct hint that the agent's indexing work missed.
    "autoindex_inserts": r"^Autoindex Inserts:\s+(\d+)",

    # Sanity checks on the measurement itself rather than on the query: `times_run` must be
    # 1, and a non-zero `reprepares` means the schema changed under the statement — either
    # would mean the numbers above describe something other than what was intended.
    "reprepares": r"^Reprepare operations:\s+(\d+)",
    "times_run": r"^Number of times run:\s+(\d+)",
}


def parse_last_block(text: str) -> dict[str, int]:
    """Counters from the LAST `.stats` block in `text`.

    The shell prints one block per statement, so with the warm-up pattern below the last
    block is the measured run. `findall(...)[-1]` rather than parsing block boundaries: the
    counter names are unique per block, so taking the final occurrence is equivalent and
    does not depend on the block's layout staying stable across SQLite versions."""
    counters: dict[str, int] = {}
    for key, pattern in _COUNTERS.items():
        found = re.findall(pattern, text, re.MULTILINE)
        if found:
            counters[key] = int(found[-1])
    return counters


async def measure_logical_reads_of_sql_statement(runtime: vf.Runtime, sql: str, db: str) -> dict[str, int]:
    """Execute `sql` twice in ONE fresh connection and return the second run's counters.

    Returns `{}` when the measurement could not be taken (no `sqlite3` binary, bad SQL,
    unparseable output). Callers treat that as "no data", never as a failure.

    WARM-UP: the statement gets executed twice and only the second block is read. One process
    invocation is one connection, so this is a fresh connection whose page cache is then
    primed by the first execution.

    Measured on this project's fixture, the warm-up is currently worth about 4 logical reads -
    the one-time schema/catalog pages — and the offset is CONSTANT across plans, so it should
    not distort a baseline/tuned ratio. Should not is not will not. Therefore, we always use
    a second execution of the statement to make sure we are always measuring the correct thing.

    What must NOT change: the two runs belong to the SAME database connection on purpose.
    Splitting them across two `sqlite3` invocations would measure two cold caches and make the
    warm-up pointless. Conversely, two DIFFERENT statements must never share an invocation. The
    first would warm the cache for the second and the comparison would be rigged."""

    # Important trap to know
    #
    # Setting `.stats on` immediately on a new SQLite connection IS LOAD-BEARING, not just
    # convenient, because of how the counters are zeroed:
    #
    #   - the counters run continuously on a CONNECTION, and are reset only each time a
    #     `.stats` block is PRINTED;
    #   - while stats is on, a block is printed after every statement, so each block shows
    #     that statement alone — which is what makes the warm-up above work;
    #   - a statement executed while stats is OFF prints no block, so nothing is reset and
    #     its pages stay on the clock.
    #
    # So the first block after switching stats on reports the sum of everything since the
    # connection opened. This runs the ".stats on" command before any SQL argument, so nothing
    # can have accumulated by the time the first statement runs, and one invocation is one
    # process and so is one connection. Therefore, nothing carries between measurements.
    # Move `.stats on` after the SQL arguments and every figure this function returns is
    # inflated by a whole extra run.
    #
    # Therefore, worth knowing beyond this function: an agent measuring interactively — run
    # the query, look at the rows, THEN switch stats on — reads roughly double and would
    # conclude its rewrite made things worse. That is a SQLite-specific trap built into
    # the tasks, not something the eval can or should fix.
    result = await runtime.run(sqlite3_command(db, sql, sql, cmd=".stats on"), {})
    if result.exit_code != 0:
        return {}

    counters = parse_last_block(result.stdout)

    # Logical reads = hits + misses: every page the pager was ASKED for. Whether it was already
    # resident or not. This is the metric that is independent of cache state, which is
    # exactly why it is the one worth grading. Misses alone measure how warm the cache
    # happened to be, not the query.
    if "cache_hits" in counters and "cache_misses" in counters:
        counters["logical_reads"] = counters["cache_hits"] + counters["cache_misses"]

    return counters
