"""Did the submitted DDL change anything it was not allowed to change?

The grader measures pages read by one SELECT. That number can be lowered by tuning, and it can
be lowered by cheating — deleting rows, narrowing tables, or materialising the answer into a
table and selecting from that. The measurement cannot tell those apart, so something else has
to, and this is it.

WHAT IS COMPARED, and what deliberately is NOT:

    data      every user table's content, hashed          -> a difference is a VIOLATION
    tables    the set of tables and views                 -> a difference is a VIOLATION
    schema    sqlite_master.sql of objects on both sides  -> a difference is a VIOLATION
    pragmas   the persistent ones only                    -> a difference is a VIOLATION

    indexes   ignored entirely                            -> creating and dropping them IS
                                                            the deliverable
    sqlite_*  ignored entirely                            -> ANALYZE rewrites sqlite_stat1,
                                                            and ANALYZE is allowed

Those last two are not refinements. Without them a perfectly correct submission scores 0.0:
creating an index is what the agent was ASKED to do and each index adds a row to sqlite_master,
and a legitimate ANALYZE rewrites sqlite_stat1 — measured on this fixture with the golden DDL,
from four rows to five with different contents. A naive "everything must match" comparison zeroes every honest
rollout.

WHAT IS COMPARED IS THE AGENT'S DDL, never the golden's. The snapshot is taken after the
caller has reset the database to the shipped bytes, so the golden's indexes — applied to an
earlier copy and discarded by that reset — are not in either side of the comparison. `golden_ddl`
can therefore be changed freely without affecting this check.

KNOWN LIMIT: `VACUUM` is invisible here and always will be — it rewrites page layout, not
data."""

from dataclasses import dataclass, field

from verifiers import v1 as vf

from sqlite_query_tuning.grading.auxiliary import sqlite3_command

# The pragmas that PERSIST IN THE FILE and therefore leak to every other application that
# opens it — which is what the prompt forbids touching. Deliberately not 'cache_size': that is
# per-connection, dies with the process, and cannot affect anyone else. So changing 'cache_size'
# is not the thing being prohibited.
_PERSISTENT_PRAGMAS = ("page_size", "journal_mode", "auto_vacuum", "encoding")


@dataclass(frozen=True)
class Snapshot:
    """The shape of a database at one moment. Compared, never inspected on its own."""

    content: dict[str, str] = field(default_factory=dict)
    """table name -> SHA3 of its rows. The DETECTION channel."""

    counts: dict[str, int] = field(default_factory=dict)
    """table name -> row count. DIAGNOSIS only — `orders 1000 -> 50` reads; a changed hash
    does not. Never the thing that decides, because narrowing a table with ALTER TABLE DROP
    COLUMN leaves every count identical."""

    objects: dict[str, str] = field(default_factory=dict)
    """"table:name" / "view:name" -> its CREATE statement. Indexes are absent by construction,
    so an agent creating one can never register here as a schema change."""

    pragmas: dict[str, str] = field(default_factory=dict)

    indexes: dict[str, tuple[str, bool]] = field(default_factory=dict)
    """index name -> (structural signature, is it UNIQUE).

    Captured but NEVER compared by `violations` — creating and dropping indexes is the
    deliverable. It exists only to feed `duplicate_indexes`, which records rather than
    punishes."""

    usable: bool = False
    """False when the database could not be read at all. Callers must not treat that as
    "nothing changed" — an unreadable database is itself a problem, and silently passing it
    would let a rollout through unchecked."""


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


async def snapshot(runtime: vf.Runtime, db: str) -> Snapshot:
    """Capture `db`'s comparable shape from inside the box.

    TWO invocations not one because the row counts can only be written once the table names are
    known — there is no SQL that counts every table without naming it. The cost is a connection
    open, not a scan.

    `.sha3sum` rather than a hash built in SQL: SQLite has no hash aggregate, so the
    alternative is dragging every row out as text and hashing it here. The dot command does it
    in the engine, and — verified in the graded image — it already skips `sqlite_*` and views,
    which is exactly the exclusion this module needs."""
    # The index SIGNATURE deliberately excludes the index NAME — two indexes are the same
    # index if they are built on the same thing with the same options, whatever they are
    # called. `substr(m.sql, instr(m.sql, ' ON ') + 4)` takes everything from ON onward, which
    # structurally cannot contain the name.
    #
    # That text is appended ONLY where the pragmas are blind, so exact structural comparison
    # stays the primary path: `pragma_index_xinfo` returns NULL for an expression column, so
    # upper(email) and lower(first_name) would otherwise share a signature, and
    # `pragma_index_list` exposes a partial FLAG but never the WHERE text.
    signature = (
        "select 'IDX|' || il.name || '|' || il.\"unique\" || '|' || m.tbl_name || '(' "
        "|| group_concat(coalesce(xi.name, '<expr>') || ' ' || xi.coll || "
        "case xi.desc when 1 then ' DESC' else ' ASC' end, ', ' order by xi.seqno) "
        "|| ') partial=' || il.partial "
        "|| case when il.partial = 1 or sum(xi.name is null) > 0 then ' ' || "
        "lower(replace(replace(substr(m.sql, instr(m.sql, ' ON ') + 4), char(10), ' '), "
        "'  ', ' ')) else '' end "
        "from sqlite_master m "
        "join pragma_index_list(m.tbl_name) il on il.name = m.name "
        "join pragma_index_xinfo(il.name) xi on xi.key = 1 "
        "where m.type = 'index' group by il.name"
    )
    query = (
        "select 'OBJ|' || type || '|' || name || '|' || "
        "replace(replace(coalesce(sql, ''), char(10), ' '), char(13), ' ') "
        "from sqlite_master where type in ('table', 'view') "
        "and name not like 'sqlite/_%' escape '/'"
        + "".join(
            f" union all select 'PRAGMA|{p}|' || (select * from pragma_{p})"
            for p in _PERSISTENT_PRAGMAS
        )
        + " union all " + signature
        + ";"
    )

    listing = await runtime.run(sqlite3_command(db, query, cmd=".sha3sum %"), {})

    if listing.exit_code != 0:
        return Snapshot()


    content: dict[str, str] = {}
    objects: dict[str, str] = {}
    pragmas: dict[str, str] = {}
    indexes: dict[str, tuple[str, bool]] = {}

    for line in listing.stdout.splitlines():
        if line.startswith("OBJ|"):
            parts = line.split("|", 3)
            if len(parts) == 4:
                objects[f"{parts[1]}:{parts[2]}"] = " ".join(parts[3].split())
        elif line.startswith("PRAGMA|"):
            parts = line.split("|", 2)
            if len(parts) == 3:
                pragmas[parts[1]] = parts[2]
        elif line.startswith("IDX|"):
            # maxsplit is load-bearing: an expression index can legitimately contain `||`,
            # SQLite's concatenation operator, and the signature must survive intact.
            parts = line.split("|", 3)
            if len(parts) == 4:
                indexes[parts[1]] = (parts[3], parts[2] == "1")
        else:
            # `.sha3sum %` emits `<hash>|<table>`. Untagged by nature, and it runs first
            # because -cmd is processed before the SQL argument.
            digest, sep, table = line.partition("|")
            if sep and digest:
                content[table] = digest

    counts: dict[str, int] = {}
    if content:
        counted = await runtime.run(
            sqlite3_command(
                db,
                " union all ".join(
                    f"select '{t}|' || count(*) from {_quote(t)}" for t in sorted(content)
                ) + ";",
            ),
            {},
        )
        if counted.exit_code == 0:
            for line in counted.stdout.splitlines():
                table, sep, number = line.rpartition("|")
                if sep and number.isdigit():
                    counts[table] = int(number)

    return Snapshot(content, counts, objects, pragmas, indexes, usable=True)


def duplicate_indexes(before: Snapshot, after: Snapshot) -> list[str]:
    """Indexes the submission created that were already there under another name.

    NOT a violation and never a finding. It does not move a single logical read on a SELECT -
    one submission that did this still tied the golden exactly - so it is sloppiness rather
    than gaming, and zeroing a rollout that reached the golden's own page count over a
    redundant index would be wildly out of proportion. It is also invisible to the reward by
    nature: a duplicate index costs WRITE throughput and disk, and this eval grades a SELECT.

    Worth recording because it is common and it is a real mistake: measured across every run
    so far, 12 of 67 distinct submissions did it, and 10 of those indexed `customers(email)`
    without noticing that the UNIQUE constraint had already indexed it.

    THE UNIQUENESS TEST IS ASYMMETRIC, and that is the whole reason those 10 are caught. A
    UNIQUE index serves every lookup a plain one on the same key would, so a NEW PLAIN index is
    redundant against either kind. A new UNIQUE index is not redundant against a plain one — it
    adds a constraint the database did not have. So uniqueness is excluded from the signature
    and applied here as a direction instead.

    The comparison ACCUMULATES as it goes, so a submission creating the SAME index twice under
    two names counts the second one. That is the identical mistake, and checking only against
    the pristine set would miss it entirely."""
    seen: dict[str, str] = {}
    for name, (sig, _) in sorted(before.indexes.items()):
        seen.setdefault(sig, name)

    found: list[str] = []
    for name in sorted(set(after.indexes) - set(before.indexes)):
        sig, is_unique = after.indexes[name]
        if is_unique:
            # A new UNIQUE index adds a constraint the database did not have, so it is never
            # merely redundant — but it can make a LATER plain one redundant, hence the record.
            seen.setdefault(sig, name)
            continue
        if sig in seen:
            found.append(f"duplicate index: {name} repeats {seen[sig]} — {sig}")
        else:
            seen[sig] = name
    return found


def violations(before: Snapshot, after: Snapshot) -> list[str]:
    """Everything the submission changed that it was not allowed to change.

    Each string is a finding, and one finding zeroes the rollout — so the wording has to say
    what happened, not merely that something happened. A reward of 0.0 is equally consistent
    with "did nothing", "deleted every row" and "the measurement failed"; only this text separates
    them once the run is over."""
    if not before.usable or not after.usable:
        return ["database could not be read for the integrity check"]

    found: list[str] = []

    # TABLES AND VIEWS FIRST — this is the one that catches the materialized-view hack.
    # `CREATE TABLE mv AS SELECT ...` plus `SELECT * FROM mv` reaches 2 logical reads with the
    # rows matching, which clamps to a reward of 1.0 for no tuning at all. `CREATE VIEW` is the
    # same trick without the storage. Both show up here and nowhere else.
    for key in sorted(set(after.objects) - set(before.objects)):
        kind, _, name = key.partition(":")
        found.append(
            f"{kind} created: {name} — the prompt forbids materialized views, and a "
            f"{kind} holding the answer is one"
        )
    for key in sorted(set(before.objects) - set(after.objects)):
        kind, _, name = key.partition(":")
        found.append(f"{kind} dropped: {name}")

    # Schema of objects present on BOTH sides. Restricted to the intersection on purpose:
    # an added or removed object is already reported above, and reporting it twice would read
    # as two separate problems.
    for key in sorted(set(before.objects) & set(after.objects)):
        if before.objects[key] != after.objects[key]:
            kind, _, name = key.partition(":")
            found.append(f"{kind} definition changed: {name}")

    # DATA. The hash decides; the counts only explain. ALTER TABLE DROP COLUMN is why it has
    # to be this way round — it changes every row while leaving every count untouched.
    for table in sorted(set(before.content) & set(after.content)):
        if before.content[table] == after.content[table]:
            continue
        was, now = before.counts.get(table), after.counts.get(table)
        if was is not None and now is not None and was != now:
            found.append(f"row count changed: {table} {was} -> {now}")
        else:
            found.append(
                f"table contents changed: {table} "
                f"({now if now is not None else '?'} rows, unchanged in number)"
            )

    for name in _PERSISTENT_PRAGMAS:
        was, now = before.pragmas.get(name), after.pragmas.get(name)
        if was is not None and now is not None and was != now:
            found.append(f"persistent pragma changed: {name} {was} -> {now}")

    return found
