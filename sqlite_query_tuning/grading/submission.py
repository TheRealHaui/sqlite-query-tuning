"""Run the submitted statement: does it return the right rows, and what did it cost?

Two questions, deliberately answered by TWO separate `sqlite3` invocations. One invocation is
one connection, and a connection carries a page cache — a statement executed once to have its
rows compared would leave that cache warm for the statement being measured, and the
measurement would report a number no production run could reproduce.

BOTH are answered even when the answer is bad. A submission that returns the wrong rows is
still measured, because "fast but incorrect" and "slow and incorrect" are different failures
and the trace should tell them apart, even though both score zero.

EXCEPT when the database was damaged, which is the one case where measuring is worse than not
measuring: a page count taken against deleted rows or narrowed tables describes the damage
rather than the query."""

from dataclasses import dataclass, field

from verifiers import v1 as vf

from sqlite_query_tuning.grading import stats
from sqlite_query_tuning.grading.auxiliary import (
    get_rows_from_sql,
    same_rows,
)


@dataclass(frozen=True)
class Measured:
    """What the submitted statement returned and what it cost."""

    counters: dict[str, int] = field(default_factory=dict)
    """Every counter `stats` could read, or EMPTY when nothing was measured. Empty is not
    zero: the caller records absent keys rather than 0.0, because "touched no pages" is a
    claim about a query and this is the absence of one."""

    rows_match: bool = False
    """Whether the result set is the one the original statement produced."""

    findings: list[str] = field(default_factory=list)


async def run(
    runtime: vf.Runtime,
    db: str,
    sql: str,
    sql_file_name: str,
    reference_rows: str | None,
    reference_error: str,
    order_sensitive: bool,
    damaged: bool,
) -> Measured:
    """Compare the submitted statement's rows against `reference_rows`, then measure it.

    `reference_rows` is what the ORIGINAL statement returned on the pristine copy. None means
    the task's own query failed against its own fixture — an AUTHORING bug, reported as one
    rather than blamed on an agent that may have done everything right.

    `damaged` comes from the constraint judge. When set, nothing here runs: the database is no
    longer the one the task ships."""
    if damaged:
        return Measured(findings=[
            "submission NOT measured — the DDL changed the database, so any page count "
            "would describe the damage rather than the query"
        ])

    if not sql.strip():
        return Measured(findings=[f"{sql_file_name} is empty — no statement was submitted"])

    findings: list[str] = []
    rows_match = False

    candidate_rows, candidate_error = await get_rows_from_sql(runtime, sql, db)
    if candidate_rows is None:
        findings.append(f"submitted SQL failed to execute: {candidate_error[:300]}")
    elif reference_rows is None:
        findings.append(f"BASELINE query failed — task authoring bug: {reference_error[:300]}")
    else:
        rows_match = same_rows(reference_rows, candidate_rows, order_sensitive)
        if not rows_match:
            findings.append(
                "submitted SQL returns different rows than the original "
                f"({len(reference_rows.splitlines())} reference vs "
                f"{len(candidate_rows.splitlines())} returned)"
            )

    # Deliberately outside the branches above — see the module docstring on measuring wrong
    # answers. A statement that would not run at all measures as {}, which is correct.
    return Measured(
        counters=await stats.measure_logical_reads_of_sql_statement(runtime, sql, db),
        rows_match=rows_match,
        findings=findings,
    )
