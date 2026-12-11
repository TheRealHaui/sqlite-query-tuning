from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import cache
from importlib.resources import files

from verifiers import v1 as vf
from verifiers.v1.runtimes import make_runtime


def sqlite3_command(db: str, *statements: str, cmd: str | None = None) -> list[str]:
    """The argv for every `sqlite3` call the grader makes. The ONLY way grading invokes it.

    `-safe` because the statements are agent-written. The sqlite3 shell runs any argument that
    starts with a dot as a dot-command, so a `ddl.txt` reading `.shell <anything>` executes a
    shell command in the grading box: verified, it could plant a fake `sqlite3` there and
    rewrite every page count measured after it. Safe mode refuses `.shell`, `.system`,
    `ATTACH` and extension loading, while `.stats`, `.sha3sum`, DDL and `ANALYZE` keep working.

    `-init /dev/null` so no `~/.sqliterc` runs before the measurement. In a fresh grading box
    there is none to run, so this is a precaution, kept here for the day grading moves.

    One builder for all call sites so a future call cannot forget either flag. `cmd` maps to
    `-cmd`, which runs before the first statement — `stats.py` depends on that ordering."""
    argv = ["sqlite3", "-safe", "-init", "/dev/null"]

    if cmd is not None:
        argv += ["-cmd", cmd]

    return [*argv, db, *statements]


@asynccontextmanager
async def clean_box(runtime: vf.Runtime) -> AsyncIterator[vf.Runtime]:
    """A NEW box with the agent's runtime settings, used for all grading and then stopped
    afterwards.

    WHY NOT GRADE IN THE AGENT'S BOX. verifiers scores in the box the agent just used and
    that agent had a root shell there. This was verified end-to-end: a wrapper script at
    /usr/local/bin/sqlite3, which comes before /usr/bin in PATH, passed rows through unchanged
    and divided the page counters, so an untuned submission scored 0.854 with no finding.
    Resetting `work.db` does not help as the measuring tool itself is compromised. A box
    started from the image AFTER the agent stopped holds nothing the agent wrote. Only the
    two answer files cross over, as text that is passed to `sqlite3` as arguments and
    made harmless by `sqlite3_command`.

    `make_runtime(runtime.config)` gives the same image, CPU and memory pins, so baseline,
    golden and submission are still measured under identical conditions. Remote runtimes go
    through their own creation-rate limiter in `start()` (prime/modal), so the extra box
    respects the account's rate limits.

    Cost, measured with local Docker: about 0.75 s per rollout to start and stop with
    the committed config (`allow = []` makes verifiers start an egress proxy too; about 0.3 s
    without it), against roughly 1.7 s of grading and minutes of agent time.

    NETWORK: the grading box never reaches `prepare_execution`, so its egress policy is not
    applied. Acceptable: it runs nothing but `sqlite3 -safe`, which has no way to reach a
    shell or the network.

    A box that fails to start raises: that is an infrastructure failure, not the agent's, and
    must not turn into a 0.0 that reads like a bad submission."""
    box = make_runtime(runtime.config, name=f"{runtime.name}-grading")
    try:
        await box.start()
        yield box
    finally:
        await box.stop()


class TaskAuthoringError(Exception):
    """The TASK is broken, not the agent's submission.

    Raised when the golden solution cannot do what the agent is required to do — its DDL will
    not apply, its SQL will not run, it returns different rows than the statement it replaces,
    or it is not faster than the original SQL statement. Every one of those makes the scale the
    reward is built on wrong, so every score on that task would be quietly wrong too.

    A SEPARATE TYPE, not one of the agent-facing findings, because the two must never be
    confused: a finding zeroes one rollout, this means the eval itself is not fit to run.

    Deliberately NOT caught and turned into a low score."""


@cache
def package_db_bytes(resource: str) -> bytes:
    """A shipped database's bytes, read once per worker process rather than once per use.

    `importlib.resources`, not `open(Path(__file__).parent / ...)`: once this env is built
    into a wheel and installed (which is what `prime env push` / `serve` do), there is no
    source tree to compute a path against — the data is package data or it is nothing.

    Cached because the file is about 3 MB and immutable, and grading writes it into a box three
    times per rollout; re-reading it each time would be pure IO for identical bytes. `@cache`
    keys on `resource`, so a second shipped database would be held separately. Sharing one
    `bytes` object across rollouts is safe precisely because `bytes` cannot be mutated — each
    rollout gets its own *copy on disk* inside its own box, which is the isolation that
    actually matters."""
    return (files("sqlite_query_tuning") / resource).read_bytes()


async def read_text_from_runtime_file(runtime: vf.Runtime, path: str) -> str:
    """A file from the box as text, or "" if it is not there.

    A missing file raises a DIFFERENT exception per runtime — FileNotFoundError under
    subprocess, SandboxError under docker — so the guard is deliberately broad rather than
    naming one of them and silently failing under the other.

    ABSENT AND EMPTY ARE COLLAPSED ON PURPOSE. Both mean "the agent submitted nothing here",
    which the grader reports as a finding about the submission, not as an error in the eval.
    Distinguishing them would only matter if the agent could delete a file setup() planted —
    and that would still be "submitted nothing".

    `errors="replace"` rather than strict: the agent writes these files, so their bytes are
    untrusted. A stray non-UTF-8 byte must not raise inside scoring — it should end up in the
    trace as a mangled character and be judged as the invalid SQL it is."""
    try:
        return (await runtime.read(path)).decode(errors="replace")
    except Exception:
        return ""


async def get_rows_from_sql(
    runtime: vf.Runtime, sql: str, db: str
) -> tuple[str | None, str]:
    """(stdout, stderr) of `sql` against `db`; stdout is None when it did not execute.

    ROW COMPARISON, NOT MEASUREMENT — no `.stats`, no warm-up, one execution. Kept as its own
    function so the two can never share a `sqlite3` invocation: one invocation is one
    connection. So a statement that ran here to be compared would leave a warm page cache for
    a statement being measured and thus pollute the measurement.

    None rather than "" for the failure case, because an empty result set is a legitimate
    answer and must stay distinguishable from a statement that never ran."""
    result = await runtime.run(sqlite3_command(db, sql), {})
    if result.exit_code != 0:
        return None, result.stderr.strip()
    return result.stdout, ""


async def index_shapes(runtime: vf.Runtime, db: str) -> dict[str, tuple[int, bool]]:
    """{index name: (number of key columns, is it partial)} for every index in `db`.

    SQLITE'S OWN ANSWERS, not the SQL text: `pragma_index_info` counts the key columns and
    `pragma_index_list` flags a WHERE clause. Both rules being enforced — no composite indexes,
    no partial ones — read straight off those. Parsing `CREATE INDEX` statements out of
    sqlite_master instead would mean handling quoting, collations, expressions, whitespace and
    the very WHERE clauses being detected, all to recover what SQLite will simply hand over.

    ONE round-trip for both, because they are always wanted together and a second `sqlite3`
    invocation is a second connection with its own cold page cache.

    The two are INDEPENDENT: an index can be partial with one key column (which is exactly one
    submission that would beat the golden solution), combined without being partial, or both.

    Includes the sqlite_autoindex_* entries UNIQUE constraints create. Callers compare against
    the pristine set and judge only what the agent added, so pre-existing indexes never
    matter — and that is also why this returns everything rather than filtering here.

    Empty dict when it could not be read, which the caller treats as "no data" rather than as
    "no indexes" — the difference between those two would otherwise silently pass a rollout
    that should have been checked."""
    result = await runtime.run(
        sqlite3_command(
            db,
            "select m.name || '|' || (select count(*) from pragma_index_info(m.name)) "
            "|| '|' || il.partial "
            "from sqlite_master m join pragma_index_list(m.tbl_name) il on il.name = m.name "
            "where m.type = 'index';",
        ),
        {},
    )
    if result.exit_code != 0:
        return {}
    shapes: dict[str, tuple[int, bool]] = {}
    for line in result.stdout.splitlines():
        rest, _, partial = line.rpartition("|")
        name, _, count = rest.rpartition("|")
        if name and count.isdigit() and partial.isdigit():
            shapes[name] = (int(count), partial != "0")
    return shapes


def same_rows(reference: str, candidate: str, order_sensitive: bool) -> bool:
    """Whether two result sets match, honouring the ordering rule the prompt promised.

    `order_sensitive` comes from the task row rather than from inspecting the SQL — see the
    field's docstring for why detecting it is unreliable.

    Otherwise the two are compared as MULTISETS: sorted lines, which keeps duplicate rows
    significant. Comparing as sets would let a rewrite that collapses duplicates pass."""
    if order_sensitive:
        return reference == candidate
    return sorted(reference.splitlines()) == sorted(candidate.splitlines())
