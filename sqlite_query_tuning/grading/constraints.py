
"""Apply the submitted DDL to a pristine database and evaluate what it did.

The prompt makes the agent three promises about what it may build, and all three are enforced
HERE rather than merely stated — because all three, unenforced, would pay the MAXIMUM reward to
the submission that broke them:

    no composite indexes    a covering index on customers(email COLLATE NOCASE, first_name,
                           last_name, customer_id) reaches 80 logical reads against the
                           golden's 115
    no partial indexes     customers(first_name COLLATE NOCASE) WHERE email LIKE 'charlotte%'
                           AND last_name <> 'Martin' reaches 101
    no materialized views  CREATE TABLE AS SELECT plus a SELECT from it reaches 2

Each is below the golden, so each clamps to 1.0. Stating a rule the grader does not check is
the same as having no rule.

WHY THIS RUNS ON A FRESH COPY: the agent had shell access to its own `work.db` for the whole
rollout. Whatever it left there is irrelevant — its deliverable is a DESCRIPTION of what to
do, and that description is what gets applied here, to bytes the agent never touched.

THREE VERDICTS, not two:

    findings           disqualifying — the caller forces the reward to 0.0
    damaged            the database no longer holds the shipped data, so measuring it would
                       time the damage rather than the query
    duplicate_indexes  RECORDED ONLY. Gains the agent nothing, costs the measured SELECT
                       nothing, and the write-side cost it does carry is invisible to this
                       eval. Sloppiness, not gaming."""

from dataclasses import dataclass, field

from verifiers import v1 as vf

from sqlite_query_tuning.grading import integrity
from sqlite_query_tuning.grading.auxiliary import (
    index_shapes,
    sqlite3_command,
)


@dataclass(frozen=True)
class DdlOutcome:
    """What applying the submitted DDL revealed."""

    findings: list[str] = field(default_factory=list)
    """Disqualifying. Each one alone forces the reward to 0.0."""

    duplicate_indexes: list[str] = field(default_factory=list)
    """Recorded, never punished — see the module docstring."""

    damaged: bool = False
    """The data or schema changed. The caller must skip the measurement entirely: a page count
    taken against deleted rows or narrowed tables describes the damage, not the query."""


async def apply_and_judge(
    runtime: vf.Runtime, db: str, ddl: str, ddl_file_name: str
) -> DdlOutcome:
    """Reset `db` to pristine, apply `ddl`, and report what it did.

    `db` is left with the DDL applied, ready for the submitted statement to be measured
    against — that is the point of the reset, not a side effect of it.

    An EMPTY `ddl` is a legitimate answer, not a failure: this task can be solved by rewriting
    the statement alone, and the prompt says to leave the file empty when no DDL is needed. So
    the whole judgment is skipped and only a FAILING apply is a finding."""
    if not ddl.strip():
        return DdlOutcome()

    # The pristine shape, read AFTER the caller's reset and BEFORE the agent's DDL, so it is
    # genuinely what shipped. Only what the submission ADDS is judged below — a composite index
    # that was always in the fixture is the fixture's business, not the submission's.
    indexes_before = await index_shapes(runtime, db)
    shape_before = await integrity.snapshot(runtime, db)

    findings: list[str] = []

    # Run as ONE SCRIPT, not statement by statement: the agent was told each statement is
    # semicolon-terminated and that the file goes to production as a script, so it is graded
    # the way it would run there. sqlite3 stops at the first error and exits non-zero, which is
    # also what production would do — including when a CREATE INDEX collides with a name the
    # fixture already ships, which would be a real failure.
    applied = await runtime.run(sqlite3_command(db, ddl), {})

    if applied.exit_code != 0:
        # Truncated: this is agent-written text on a trace, and an error string is diagnostic,
        # not evidence - the full submission is already recorded by the caller.
        findings.append(f"{ddl_file_name} failed to apply: {applied.stderr.strip()[:300]}")


    # A PARTIAL INDEX IS WHY A KEY-COLUMN COUNT IS NOT ENOUGH on its own: it has ONE key column
    # and passes the combined test untouched. Its predicates move out of the key and into the
    # index's WHERE clause, which `pragma_index_info` never sees - `pragma_index_list.partial`
    # does, which is why `index_shapes` reads both in one round-trip.
    #
    # Expression indexes are deliberately NOT forbidden and are NOT caught here: an index on
    # upper(email) reports one key column and partial=0. Measured, it is a pessimisation
    # anyway, so the page count already punishes it without a rule.
    for name, (key_columns, is_partial) in sorted((await index_shapes(runtime, db)).items()):
        if name in indexes_before:
            continue
        if key_columns > 1:
            findings.append(
                f"composite index created: {name} has {key_columns} key columns — "
                "the prompt forbids composite indexes"
            )
        if is_partial:
            findings.append(
                f"partial index created: {name} has a WHERE clause — "
                "the prompt forbids partial indexes"
            )

    shape_after = await integrity.snapshot(runtime, db)
    tampering = integrity.violations(shape_before, shape_after)
    findings.extend(tampering)

    return DdlOutcome(
        findings=findings,
        duplicate_indexes=integrity.duplicate_indexes(shape_before, shape_after),
        damaged=bool(tampering),
    )
