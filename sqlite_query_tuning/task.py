"""sqlite-query-tuning — tune a slow SQL statement and prove it got cheaper.

The agent is given a poorly performing SELECT and a working copy of the database. It writes
the improved statement to `sql.txt` and any supporting DDL to `ddl.txt`. Everything else is
grading.

ONE `@vf.reward`, one `correct`, and nothing else. Rewards are invoked concurrently by
`Task.score` and it overwrites `work.db` and runs DDL against it. Any further signal reads
`trace.metrics` instead of measuring again.

What `correct` does, in order:

  1. read `sql.txt` / `ddl.txt` from the agent's box and push them onto the trace, so the
     submission survives any later failure. Nothing else happens in the agent's box
  2. CLEAN ROOM — start a FRESH grading box from the same image (the agent had root in its
     own box and could have replaced the measuring tools), plant the shipped `work.db`
     there, then measure the ORIGINAL statement. Every `sqlite3` call runs with `-safe`,
     because the submission is agent-written text (see grading/auxiliary.py)
  3. measure the GOLDEN SOLUTION, and raise `TaskAuthoringError` if it cannot serve as one
  4. reset again, apply the submitted DDL, and check what it changed:
       - composite or partial indexes -> finding of a violation of the prompt (see SYSTEM_PROMPT)
       - tampering with data, tables or persistent pragmas -> finding of a violation (see integrity.py)
       - a redundant index -> recorded, written to the trace, never punished
  5. measure the submitted statement and compare its rows against the original's
  6. score '(log(baseline) - log(agent)) / (log(baseline) - log(golden))', clamped, or `0.0`
     if anything above produced a finding. LOG scale because tuning gains are multiplicative

The unit throughout is LOGICAL READS (database blocks) as in real-world database
performance tuning (pages in SQLite terminology, so 'Page cache hits + misses'). Not wall-clock,
which measures the machine, and not execution plan shape, which is what the database plans to
do, not what it does.
"""

import asyncio
import math

import verifiers.v1 as vf

from sqlite_query_tuning.grading import (
    constraints,
    golden,
    stats,
    submission,
)
from sqlite_query_tuning.grading.auxiliary import (
    clean_box,
    get_rows_from_sql,
    package_db_bytes,
    read_text_from_runtime_file,
)

WORK_DB = "work.db"
"""The database's filename INSIDE the environment/box — and the only name that ever appears there.
Grading plants this same fixture, under the same name, in its own fresh grading box.

Relative on purpose: it names a file in the runtime's working directory, which is
`/tmp/<rollout-id>` using subprocess execution and `/app` under docker execution - the same directory the bash
harness hands the agent."""


SQL_FILE_NAME = "sql.txt"
"""Where the agent writes its tuned SELECT. In-box, relative, same directory as WORK_DB."""

DDL_FILE_NAME = "ddl.txt"
"""Where the agent writes any supporting DDL (indexes, ANALYZE, ...)."""





SYSTEM_PROMPT = (

    # The objective is stated as "as few database resources as possible", NOT as "the fewest
    # pages read". That is the deliberate middle ground: it rules out optimizing for
    # wall-clock or for a tidy-looking execution plan, without handing over the metric the eval
    # actually grades on. Naming logical reads here would turn the eval from "does the model
    # know what matters" into "can the model hit a target it was told to hit".
    "You are a database performance tuning specialist, responsible for the overall "
    "performance of the database. The user gives you a poorly performing SQL statement; your "
    "job is to tune it so that it consumes as few database resources as possible, including "
    
    "creating or dropping whatever database artifacts are needed. Note however that the CTO "
    
    # ENFORCED, not decoration. Measured on this fixture: a composite index on
    # customers(email COLLATE NOCASE, first_name, last_name, customer_id) or a partial index
    # -  "CREATE INDEX i_p ON customers(first_name COLLATE NOCASE)
    #          WHERE email LIKE 'charlotte%' AND last_name <> 'Martin';" reach fewer logical
    # reads than the golden solution, so an agent ignoring the rules would score above 1.0,
    # which is clamped to 1.0 in the end. Stating the rule without checking it would hand
    # the MAXIMUM reward to the submission that broke it. The check for this is in the grader,
    # of course.
    #
    # Mentioning "materialized views" is kept although SQLite has none: the closest thing an
    # agent can build is a CREATE TABLE AS SELECT, which the integrity check will punish. So
    # the clause costs nothing and reads the way a real instruction would.
    "decided that we do not use composite indexes, partial indexes or materialized views.\n\n"

    # The reduced-sample framing here does real work: it is what forbids overfitting to this
    # data — an agent cannot reason "only 1000 rows, a scan is fine" — and it justifies the
    # clean-room swap in `correct`, where the graded database is a fresh copy.
    f"You will find a working copy of the production database in your working directory, "
    f"named \"{WORK_DB}\". It contains all the database artifacts of the production "
    "database, but only a massively reduced amount of data, additionally cleaned of "
    "personally identifiable information (PII). Because of that, make sure the improved "
    "statement returns correct results against any database holding any data, not just "
    "against this sample. If the original query has an ORDER BY, the improved query must "
    "return its rows in the same order; if it has none, row order does not matter.\n\n"

    # Rules out the global-knob hacks — PRAGMA cache_size, page_size, journal_mode — which
    # could move the page counts without improving the query.
    "In production, several different applications access this database. Do not change "
    "global database settings that would affect every program using it.\n\n"

    # Previous prompt was "Finally write this and that into the output files".
    # That led to rollouts ending without a result when the turn budget ran out.
    # Further, "Always write the SQL even if unchanged" serves the same purpose.
    # Therefore, this prompt suits evaluation rollouts much better.
    f"Write the improved SQL statement to \"{SQL_FILE_NAME}\" and any DDL statements it "
    f"requires to \"{DDL_FILE_NAME}\", both in your working directory. Write your best answer "
    "to these files AS SOON AS you have one, and update them every time you improve on it - "
    "your session can end at any point, and only what the files contain at that moment "
    "counts. Always write the SQL statement to its file, even if you did not change it. If no "
    f"DDL is required, leave \"{DDL_FILE_NAME}\" empty. Whatever you write into these files "
    "goes to production exactly as it stands, as SQL scripts run against the production "
    "database: SQL statements only, no markdown, no commentary, each statement terminated "
    "with a semicolon."
)



class SQLitePerfTuneData(vf.TaskData):
    # A pydantic field rather than a return value of a method because `TaskData` is the
    # task's wire half: it round-trips through `traces.jsonl` (a method can't), and it
    # varies per row — the USER_PROMPTS rows share one `SQLitePerfTuneTask`, where a method
    # would need a branch or a subclass each. Behavior lives on `Task`: `correct` reads it.
    original_sql: str
    """The slow statement the agent must improve — the same text the prompt shows it.

    Held as a field because grading EXECUTES it: it is the baseline the agent's rewrite is
    measured against, and the reference result its rows are compared to. Parsing it back out of
    the prompt's English prose would be fragile,
    and as a field it travels into traces.jsonl so a finished run can be re-scored offline."""

    golden_sql: str
    """The reference SQL statement solution — what a competent specialist would submit.

    It sets the SCALE, not a target to match textually: the reward is the share of the
    achievable improvement the agent captured, so 1.0 means "as good as this" combined with
    the golden_ddl."""

    golden_ddl: str = ""
    """Supporting DDL for golden_sql; empty rather than null because the query needs an
    empty string at least.

    Defaults to "", which means "no DDL required" — a real and valid answer an agent can
    give for the DDL file."""

    order_sensitive: bool = False
    """Must the rewrite return its rows in exactly the order defined by the SQL?

    Set manually by the author of the eval task, NOT detected from the SQL automatically.
    Detecting it would mean searching the statement for "order by", which also fires
    inside a string literal and inside a subquery — and a subquery's ORDER BY does not order
    the outer result. An unordered query's row order is plan-dependent, and tuning is
    exactly what changes the plan, so a wrong guess here would fail a correct rewrite for a
    reason that is not the agent's fault.

    False by default: a SQL statement without an ORDER BY on its outermost level does not
    guarantee ordering. Therefore, demanding one would make grading reject correct rewrites."""


class SQLitePerfTuneTask(vf.Task[SQLitePerfTuneData]):

    #This way we can enforce that the harness
    #must run in a Docker container. The command to
    #run the harness defines the desired runtime.
    #However, here we can enforce Docker. If no
    #Docker environment (or maybe Sandbox?) then
    #an error gets raised.
    NEEDS_CONTAINER = True


    async def setup(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        """Plant the fixture database in the box before the agent gets to speak."""

        # `setup` is the framework's pre-rollout hook: rollout.py runs task.setup, THEN
        # harness setup, THEN the agent's first turn. So anything written here is already
        # on disk when the model issues its first bash command - which is the whole point.

        # Parameter `trace` is unused but kept so this matches the base signature. Injection here
        # is BY NAME (rollout.py calls invoke(self.task.setup, {"trace": ..., "runtime": ...})),
        # so dropping it would work at runtime — but every type checker would then flag the
        # override as incompatible, which is noise for no gain.

        # The fixture is planted here rather than baked directly into the Docker image. This way
        # the Docker image stays task-agnostic. A new task or a changed eval/task/harness needs
        # no image rebuild. Later on we can develop a pipeline of tasks from that.

        # No cleanup needed, and no cross-rollout contamination to worry about: every
        # rollout provisions its OWN runtime, so each agent mutates a private copy that
        # dies with its box.
        await asyncio.gather(
            runtime.write(WORK_DB, package_db_bytes(WORK_DB)),

            # The two answer files, created EMPTY so the agent finds them already present
            # instead of guessing whether to create them or not. This way "wrote nothing" stays
            # distinguishable from "file never existed" once grading reads them.
            #
            # Written HERE and not only in the Dockerfile because setup is runtime-agnostic:
            # the image is used by the docker runtime alone, so a subprocess run would otherwise
            # start without them and every reader would come up empty. work.db is planted the
            # same way for the same reason.
            #
            # Empty on purpose: the system prompt tells the agent these files go to production
            # as they are, so any seeded placeholder would end up in a production script.
            runtime.write(SQL_FILE_NAME, b""),
            runtime.write(DDL_FILE_NAME, b""),

        )


    @vf.reward
    async def correct(self, trace: vf.Trace, runtime: vf.Runtime) -> float:
        """Score one submission: gate it on correctness, then measure it against the baseline
        and the reference. 0.0 for anything disqualifying, otherwise the share of the
        achievable improvement on a log scale — see `docs/grading.md` for the reasoning.

        Both answer files land on the trace, so a finished run can be read (and re-scored
        offline) without the box, which no longer exists by then.

        The submission is read FIRST, before anything else the grader will eventually do,
        so the trace carries what the agent produced even if every later step fails."""


        # Scoring still owns a LIVE runtime: rollout.py calls task.score(trace, runtime)
        # and only tears the box down afterwards, so the agent's filesystem is still
        # inspectable here.


        # Do CONCURRENTLY: two independent round-trips into the box, and under docker each
        # one is a `docker exec` costing tens of milliseconds. Nothing orders them.
        submitted_sql, submitted_ddl = await asyncio.gather(
            # Relative names are deliberate — they make this runtime-agnostic. `read` resolves
            # against the box's working directory either way (subprocess: /tmp/<id>, docker: /app),
            # which is the same directory the bash harness gave the agent. An absolute path would
            # bind the eval to one runtime's layout.
            read_text_from_runtime_file(runtime, SQL_FILE_NAME),
            read_text_from_runtime_file(runtime, DDL_FILE_NAME),
        )

        # 'trace.info' is the only field that takes arbitrary JSON. Stored verbatim, untrimmed:
        # what the agent wrote is evidence, and stripping it here would hide, for example, a file
        # containing nothing but whitespace. Metrics, by contrast, are dict[str, float], so the text
        # of a submission cannot live there.
        trace.info["submission"] = {"sql": submitted_sql, "ddl": submitted_ddl}

        async with clean_box(runtime) as box:
            return await self._grade(trace, box, submitted_sql, submitted_ddl)


    async def _grade(
        self, trace: vf.Trace, box: vf.Runtime, submitted_sql: str, submitted_ddl: str
    ) -> float:
        """Everything in `correct` after reading the submission runs in the fresh grading
        `box`."""

        findings: list[str] = []

        # CLEAN ROOM approach. Plant the pristine SQLite database in the fresh grading box,
        # under the same filename the agent worked with, so nothing downstream needs to know
        # which box it is looking at.
        #
        # This is what makes every number below honest. The cheapest way to make any query
        # fast is `DELETE FROM orders` — a smaller table would beat every legitimate optimization.
        # Grading on the database the agent had a shell on is therefore unsound no matter how
        # careful the measurement is. The bytes come from PACKAGE DATA, never from the agent's
        # box, so the data the score is computed from cannot have been altered by the agent.
        #
        # This also discards the agent's own indexes and ANALYZE, deliberately: the deliverable
        # is not a mutated file, it is the two text files defining what to do as described in
        # the prompt. Those get applied to this clean copy later on.
        await box.write(WORK_DB, package_db_bytes(WORK_DB))

        
        #@todo
        #In order to improve performance the baseline could get cached
        #However, parallelism of rollouts has to get taken into account for that.
        #Later then to do.

        # BASELINE — the original statement on the untouched copy. Measured BEFORE any
        # submitted DDL is applied, because that is what "before tuning" means.
        #
        # Currently re-measured by every rollout rather than having it stored as a constant next to the SQL:
        # a page count is only valid for one SQLite version, so a stored number would silently rot the
        # first time the SQLite version or something else gets bumped. Then every score would drift with it.
        # Measuring it in the same box as everything else removes any question of comparability.
        baseline_counters = await stats.measure_logical_reads_of_sql_statement(box, self.data.original_sql, WORK_DB)
        baseline_reads = baseline_counters.get("logical_reads")


        # THE REFERENCE RESULT SET, taken from the same untouched copy and from the ORIGINAL
        # statement. "Correct" for this eval means "returns what the query it replaces returned".
        reference_rows, reference_err = await get_rows_from_sql(
            box, self.data.original_sql, WORK_DB
        )


        # THE GOLDEN SOLUTION — measured HERE, in the grading box, on this build, so that baseline,
        # golden and agent are all comparable. Storing it as a constant would tie this to one
        # SQLite version too, and it would rot silently on an image bump, taking every score with it.
        #
        # It runs at this point because its DDL may only be applied AFTER the baseline has been
        # taken and BEFORE the copy is reset for the agent's deliverables — which the reset below
        # does anyway, so this costs no extra write.




        # THE SCALE'S DENOMINATOR. Validated before it is used, and it RAISES rather than
        # scoring — a golden that cannot serve as one makes every score on this task wrong,
        # which is not survivable and must never be quietly absorbed into a low reward.
        #
        # Re-verified every rollout although it depends only on task data, never on the agent.
        # That is redundant by design: a wrongly authored task fails N times instead of once, but
        # the alternative is a one-time check that can be forgotten. @todo The cheaper home is
        # an authoring pass in the style of checks.py — start one box, walk every taskset row,
        # apply and verify its golden, exit non-zero. It stays as an additional safety net anyway,
        # because mistakes can be made everywhere. Two checks on different layers are better
        # than one in that case here.
        #
        # Leaves golden_ddl APPLIED to work.db; the reset below is what makes the agent's
        # measurement independent of it.
        golden_reads = await golden.measure(
            box, WORK_DB, self.data, reference_rows, baseline_reads
        )


        # RESET, then hand the submitted DDL to the constraint code. The reset is what makes
        # the submission's measurement independent of everything above it — the golden's
        # indexes and statistics — so it is always pristine bytes plus its own DDL and
        # nothing else.
        await box.write(WORK_DB, package_db_bytes(WORK_DB))

        ddl_outcome = await constraints.apply_and_judge(
            box, WORK_DB, submitted_ddl, DDL_FILE_NAME
        )
        findings.extend(ddl_outcome.findings)
        redundant_indexes = ddl_outcome.duplicate_indexes
        damaged = ddl_outcome.damaged

        # THE SUBMITTED STATEMENT — its rows compared against the original's, then its cost.
        measured = await submission.run(
            box,
            WORK_DB,
            submitted_sql,
            SQL_FILE_NAME,
            reference_rows,
            reference_err,
            self.data.order_sensitive,
            damaged,
        )

        findings.extend(measured.findings)
        rows_match = measured.rows_match
        agent_counters = measured.counters

        agent_reads = agent_counters.get("logical_reads")

        # `.get`, and each recorded only when present: stats.measure returns {} when it could
        # not measure at all (no sqlite3 binary, SQL that does not run, unparseable output). A
        # 0.0 recorded there would read as "touched no pages", which is a very different claim
        # from "no data".
        metrics: dict[str, float] = {
            # Always recorded, both of them, because their absence is not the same as zero and
            # a run has to be filterable on them: aggregate a page count without first
            # excluding rows_match == 0 and the average describes wrong answers too.
            "rows_match": float(rows_match),
            "constraint_violations": float(len(findings)),
            # Separate from constraint_violations ON PURPOSE: that one counts things that
            # zeroed the rollout, this one counts something that did not. Aggregated over a
            # run it answers "how often does this model change the schema without reading it
            # first" — a question the page count cannot answer at all.
            "duplicate_indexes": float(len(redundant_indexes)),
        }

        if baseline_reads is not None:
            metrics["baseline_logical_reads"] = float(baseline_reads)

        # Unconditional: `golden.measure` returns an int or raises, so by here there IS a
        # scale. Recorded even though it is constant per task: this makes every trace
        # self-contained, so a finished run can be re-scored offline without re-deriving the
        # scale, and it is the first number to check when scores look wrong.
        metrics["golden_logical_reads"] = float(golden_reads)

        # EVERY counter, all of them from the SAME measurement of the SAME statement — the one
        # the agent submitted.
        #
        # Absent, not zero, when nothing was measured: `agent_counters` stays {} for a
        # submission that could not run or that damaged the database, and a recorded 0.0 would
        # claim "touched no pages" — a statement about the query rather than about the absence
        # of one. Missing keys drop out of aggregates; zeros poison them.
        metrics.update({key: float(value) for key, value in agent_counters.items()})




        # THE GOLDEN IS STALE — recorded, never raised, and never a finding.
        #
        # A submission below `golden_reads` would mean the scale's top is fictional: everything at
        # or under the golden clamps to 1.0, so the run stops distinguishing good from perfect.
        # It looks IDENTICAL to a clean sweep on the summary line.
        #
        # This is NOT a TaskAuthoringError, unlike the golden's other defects. Those are
        # deterministic and agent-independent: they fire on the first rollout or never, and they
        # leave no usable scale at all. This one is discovered only when a model happens to beat the
        # golden, so raising would fail non-deterministically mid-run AND destroy the single most
        # interesting trace in it — the submission worth reading. Degrading the top of the
        # scale and invalidating the whole scale do not deserve the same response.
        #
        # The value is a yes/no written as a number: 1.0 when this rollout beat the golden,
        # 0.0 when it did not. Verifiers averages metrics across the run, so the mean on the
        # summary line is simply the FRACTION of rollouts that beat it — severity for free,
        # with no extra code:
        #
        #     beat_golden 0.10   one rollout in ten; go read that one trace
        #     beat_golden 1.00   every rollout; re-baseline the golden before trusting the run
        #
        # Guarded on a submission that actually SCORED. A wrong answer - for example
        # returning one row instead of 102 - also "beats" the golden on page count, and recording
        # that would make the alarm useless. `baseline_reads` is in the guard too because the message
        # quotes the unclamped reward, and without a baseline there is no reward to quote.
        if (
            agent_reads is not None
            and baseline_reads is not None
            and rows_match
            and not findings
        ):
            metrics["beat_golden"] = float(agent_reads < golden_reads)

            # The PROSE only when it actually happened — a note saying "the golden held" on
            # every clean rollout would be noise, and noise is what stops people reading
            # traces. The NUMBER above is recorded either way, because a mean over only the
            # rollouts that fired is always 1.0, which would make one lucky submission look
            # exactly as alarming as a completely broken golden.
            if agent_reads < golden_reads:
                trace.info.setdefault("authoring_issues", []).append(
                    f"GOLDEN IS BEATABLE — this submission read {agent_reads} pages against "
                    f"the golden's {golden_reads}, {golden_reads - agent_reads} fewer "
                    f"({(golden_reads - agent_reads) / golden_reads:.1%}). Unclamped, the "
                    f"reward would be "
                    # The same log-scale formula `_grade` returns, just without the clamp.
                    # agent_reads > 0 is guaranteed: it is below golden_reads but a SELECT
                    # that touched no page at all does not exist (guarded again at the end).
                    f"{(math.log(baseline_reads) - math.log(max(agent_reads, 1))) / (math.log(baseline_reads) - math.log(golden_reads)):.3f}; "
                    "it was clamped to 1.0, so this rollout and every better one are now "
                    "indistinguishable and the top of the scale is fictional. The agent did "
                    "nothing wrong — the TASK needs re-baselining: adopt this submission (see "
                    f'trace.info["submission"]) as golden_sql/golden_ddl, or establish why it '
                    "is not admissible. Do that before trusting any score in this run."
                )

        trace.record_metrics(metrics)

        if findings:
            # trace.info takes arbitrary JSON; metrics are dict[str, float] and cannot carry
            # this text. The COUNT above is what aggregates; this text diagnoses one rollout.
            trace.info.setdefault("findings", []).extend(findings)

        if redundant_indexes:
            # A SEPARATE key, never merged into "findings": anything read from that list is
            # taken to be a reason the rollout scored zero, and this is not one.
            trace.info.setdefault("notes", []).extend(redundant_indexes)





        # HARD CONSTRAINTS, checked only now that every number is on the trace. Anything on
        # `findings` makes the submission unusable in production regardless of how fast it is
        # — a script that will not apply, a statement that will not run, a rewrite returning
        # different data — so there is no partial credit for it. That is very important.
        #
        # Gating LAST rather than returning at first is deliberate: a rollout that broke a
        # constraint is exactly the one worth understanding, and an early return would
        # leave the interesting rows as bare zeros with nothing recorded.
        if findings or not rows_match:
            return 0.0


        # No measurement, nothing to score. Reached when the SQL ran and returned the right
        # rows but the page count could not be read — a broken sqlite3, not a broken agent.
        # Recorded as a finding so the zero is explicable rather than mysterious.
        if not baseline_reads or agent_reads is None:
            findings.append("no measurement — cannot score")
            trace.info.setdefault("findings", []).extend(findings[-1:])
            return 0.0


        # MONOTONIC GRADIENT: the share of the ACHIEVABLE improvement the agent captured,
        # measured on a LOG scale.
        #
        #     (log(baseline) - log(agent)) / (log(baseline) - log(golden))
        #
        # 0.0 for no improvement on the original, 1.0 for matching the reference solution,
        # monotonic in between — every page saved raises the score, with no threshold to cross,
        # so a partial improvement pays partially.
        #
        # WHY THE LOGARITHM, and not the plain difference it replaced. Tuning gains are
        # MULTIPLICATIVE: a DBA reports "ten times fewer reads", never "3867 pages fewer". The
        # linear form takes that literally and lets the largest absolute step eat the scale —
        # measured on example-sql, the rewrite alone (no DDL, 803 reads) already scores 0.94 of
        # the linear range, so indexing the WRONG customers column (first_name instead of
        # email, 248 reads, a real and common mistake) cost only 0.012. On the log scale the
        # same mistake costs 0.168, because it is a proportional loss (2.2x the golden's
        # reads) and gets scored as one.
        #
        # NORMALISING BY ACHIEVABLE RATHER THAN BY TOTAL HEADROOM is what makes tasks
        # comparable. Dividing by `baseline` alone puts the top of the scale at "reads
        # nothing", which no query can reach: a task with 4x headroom would top out near 0.75
        # and one with 20x near 0.95, and a trainer would prefer the second task for a reason
        # that has nothing to do with the model.
        #
        # Clamped at both ends. At 0.0 so a correct-but-slower rewrite reads as "no change"
        # rather than negative, which a trainer would read as worse than doing nothing. At 1.0
        # so beating the reference cannot exceed the scale. What the clamp hides is recorded
        # instead: `beat_golden` above fires on exactly this case, because a submission below
        # the golden usually means the GOLDEN IS STALE rather than that the answer was
        # extraordinary.


        # `agent_reads` can be 0 only if the statement touched no pages at all, which no real
        # SELECT does — but log(0) is undefined, so it is guarded rather than trusted. The
        # other two are already positive: golden.measure raises unless golden < baseline, and a
        # baseline of 0 would have failed the same check.
        if agent_reads <= 0:
            return 1.0

        # Log scale: equal proportional savings earn equal score
        # (halving reads is worth the same at any size)
        return max(0.0, min(1.0,
            (math.log(baseline_reads) - math.log(agent_reads))
            / (math.log(baseline_reads) - math.log(golden_reads))))


class SQLitePerfTuneTaskset(vf.Taskset[SQLitePerfTuneTask, vf.TasksetConfig]):

    # Important for all the queries, because of the SQLite currently used:
    # SQLite stores UTF-8 fully compliant, but folds case
    # for ASCII only — and only that:

    #upper('ära')          -> 'äRA'        the ä is untouched
    #lower('ÄRA')          -> 'Ära'
    #'ära' = 'ÄRA' NOCASE  -> NOT equal    but 'ara' = 'ARA' NOCASE -> equal
    #'ÄRA' LIKE 'ära'      -> no match     but 'ARA' LIKE 'ara'     -> match
    #ICU extension         -> not compiled into this image, because ICU would have to be in all of
    #                         SQLite, the shell application and the Python library
    #Note                     All data in the database is currently ASCII-only


    #Collection of tasks to do
    #as defined by Verifiers v1
    USER_PROMPTS = [

        {
            "name": "example-sql",
            "request": "The following query is slow. Tune it.",
            "sql": """select first_name, last_name, email, order_id, ( select count(*) from order_items i where i.order_id = x.order_id)  order_count
from ( 
SELECT distinct c.first_name, c.last_name, c.email, o.order_id
  FROM customers c
 INNER JOIN orders o ON c.customer_id = o.customer_id
 INNER JOIN order_items oi ON o.order_id = oi.order_id
 where upper(email) like upper('charlotte%')
   and first_name like upper('char%')
   and c.customer_id not in (select customer_id from customers where last_name = 'Martin')   
) x
   
 order by order_count desc, order_id""",

            "golden_sql": """SELECT c.first_name, c.last_name, c.email, o.order_id, count(oi.item_id) order_count                                                                                                                                             
    FROM customers c                                                                                                                                                                                                               
   INNER JOIN orders o ON c.customer_id = o.customer_id                                                                                                                                                                            
   INNER JOIN order_items oi ON o.order_id = oi.order_id                                                                                                                                                                           
   WHERE c.email LIKE 'charlotte%'                                                                                                                                                                                                 
     AND c.first_name LIKE 'char%'                                                                                                                                                                                                 
     AND c.last_name <> 'Martin'                                                                                                                                                                                                   
   GROUP BY c.first_name, c.last_name, c.email, o.order_id                                                                                                                                                                         
   ORDER BY order_count DESC, o.order_id""",

            "golden_ddl": """CREATE INDEX idx_golden_customers_email_nocase ON customers(email COLLATE NOCASE);
    CREATE INDEX idx_golden_orders_customer_id ON orders(customer_id);
    CREATE INDEX idx_golden_order_items_order_id ON order_items(order_id);
    """ +
    # This is extremely important with SQLite
    # Unlike Oracle, SQLite does NOT create statistics for
    # new indexes at creation time.
    # Not doing this would leave the SQLite SQL Optimizer without
    # the proper statistics to create a proper execution plan for
    # the existing data distribution. SQLite would rely solely on
    # heuristics (i.e. guessing/hard-coded rules) if and when to
    # use an index for a SQL statement. This always has to come
    # last in the golden solution's DDL.
    "ANALYZE;"
            ,

            # ALTERNATIVE GOLDEN, measured at the same cost. Instead of giving the planner
            # statistics using ANALYZE so it chooses the email index, override the choice by hand — a derived
            # table plus an INDEXED BY hint. Same three indexes, no ANALYZE, identical plan:
            #
            #   SELECT c.first_name, c.last_name, c.email, o.order_id, count(*) AS order_count
            #     FROM (SELECT customer_id, first_name, last_name, email
            #             FROM customers INDEXED BY idx_golden_customers_email_nocase
            #            WHERE email LIKE 'charlotte%'
            #              AND first_name LIKE 'char%'
            #              AND last_name != 'Martin') c
            #    INNER JOIN orders o ON c.customer_id = o.customer_id
            #    INNER JOIN order_items oi ON o.order_id = oi.order_id
            #    GROUP BY c.first_name, c.last_name, c.email, o.order_id
            #    ORDER BY order_count DESC, o.order_id
            #
            # Found by z-ai/glm-5.2 and Claude, not by the author. It matters because it changes what
            # this row tests: not "did you run ANALYZE" — which a model can append reflexively without
            # understanding — but "did you notice the planner picked the wrong plan, and did you
            # fix it, either way". Measured, plain SQL without ANALYZE lands on SCAN o; with
            # ANALYZE, and with the hint whether analysed or not, it lands on the email index.
            #
            # NOT adopted as the golden, deliberately. INDEXED BY is a planner override: it
            # freezes a decision that is right for today's data distribution and cannot
            # re-evaluate when that changes. ANALYZE teaches the planner instead of overruling
            # it. Both reach the same floor here, so the choice costs nothing and the more
            # maintainable one is the reference.
            "order_sensitive": True,
        },
    ]

    def load(self) -> list[SQLitePerfTuneTask]:
        return [
            SQLitePerfTuneTask(
                SQLitePerfTuneData(
                    idx=i,
                    name=row["name"],
                    system_prompt=SYSTEM_PROMPT,
                    # Assembled here from the row rather than stored as a second copy, so the
                    # agent sees exactly the text the grader will execute as its baseline.
                    prompt=f"{row['request']}\n{row['sql']}",
                    original_sql=row["sql"],
                    golden_sql=row["golden_sql"],
                    golden_ddl=row.get("golden_ddl", ""),
                    order_sensitive=row.get("order_sensitive", False),
                ),
                self.config.task,
            )
            for i, row in enumerate(self.USER_PROMPTS)
        ]
