"""Can the reference solution define a scale, and what is that scale?

The reward is `(log(baseline) - log(agent)) / (log(baseline) - log(golden))`. Every one of those
numbers has to be trustworthy, and the golden is the only one nobody checks by looking at a run — a broken
baseline is obvious, a broken golden silently rescales every score on the task.

So this validates before it measures, and RAISES rather than returning a low score. Four ways
a golden can fail to be one:

    its DDL will not apply
    its SQL will not run
    it returns different rows than the statement it replaces
    it is not faster than the statement it replaces

Each makes the denominator meaningless, so scoring anything at all would be a fabrication.

WHAT THIS DELIBERATELY DOES NOT CATCH: a golden that is valid but merely BEATABLE. That is a
real defect too — it makes the top of the scale fictional — but it is only detectable once a
model has submitted something better, so it cannot be checked here and it must not raise. It
is recorded as the `beat_golden` metric in `correct()` instead."""

from typing import Protocol

from verifiers import v1 as vf

from sqlite_query_tuning.grading import stats
from sqlite_query_tuning.grading.auxiliary import (
    TaskAuthoringError,
    get_rows_from_sql,
    same_rows,
    sqlite3_command,
)


class GoldenSpec(Protocol):
    """The parts of a taskset row this module needs.

    A Protocol rather than importing `SQLitePerfTuneData`: `task.py` imports this package, so
    importing back would be a cycle. It also states the contract - swap the taskset and this
    keeps working as long as the row still answers these four."""

    name: str
    golden_sql: str
    golden_ddl: str
    order_sensitive: bool


async def measure(
    runtime: vf.Runtime,
    db: str,
    spec: GoldenSpec,
    reference_rows: str | None,
    baseline_reads: int | None,
) -> int:
    """Apply the golden, verify it deserves the name, return its logical reads.

    Expects `db` to be a PRISTINE copy — it applies DDL and leaves it applied, so the caller
    resets before measuring anything else against it.

    `reference_rows` is what the ORIGINAL statement returned. None means the task's own query
    failed against its own fixture, which is reported by the caller; the row comparison is
    skipped rather than blamed on the golden.

    Raises TaskAuthoringError; never returns a sentinel. A caller that could ignore the return
    value is a caller that can score against a broken scale."""
    if spec.golden_ddl.strip():
        applied = await runtime.run(sqlite3_command(db, spec.golden_ddl), {})
        if applied.exit_code != 0:
            raise TaskAuthoringError(
                f"{spec.name}: golden DDL failed to apply: {applied.stderr.strip()[:300]}"
            )

    counters = await stats.measure_logical_reads_of_sql_statement(runtime, spec.golden_sql, db)
    rows, error = await get_rows_from_sql(runtime, spec.golden_sql, db)

    # The golden must clear the SAME correctness bar the agent is held to. A reference solution
    # that would itself be rejected as a submission cannot define what a good submission is
    # worth.
    if rows is None:
        raise TaskAuthoringError(
            f"{spec.name}: golden SQL failed to execute: {error[:300]}"
        )

    if reference_rows is not None and not same_rows(
        reference_rows, rows, spec.order_sensitive
    ):
        raise TaskAuthoringError(
            f"{spec.name}: golden SQL returns different rows than the original "
            f"({len(reference_rows.splitlines())} reference vs {len(rows.splitlines())} "
            "golden) — the reference solution does not preserve the result set"
        )

    reads = counters.get("logical_reads")

    # No measurement means no scale, and silently scoring without one is exactly the
    # plausible-looking failure this whole module exists to prevent.
    if reads is None:
        raise TaskAuthoringError(
            f"{spec.name}: golden SQL could not be measured — no logical reads returned, "
            "so there is no scale to normalise against"
        )

    # A "reference solution" no better than the statement it replaces is not a reference
    # solution. Caught here rather than guarded at the division, because a zero or negative
    # denominator is a symptom; the wrongly authored task is the disease.
    if baseline_reads is not None and reads >= baseline_reads:
        raise TaskAuthoringError(
            f"{spec.name}: golden SQL is not an improvement (golden {reads} vs baseline "
            f"{baseline_reads} logical reads) — there is no achievable improvement to "
            "normalise against"
        )

    return reads
