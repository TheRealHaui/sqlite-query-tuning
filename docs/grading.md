# How grading works

What the grader checks, and what the numbers are. The [README](../README.md) has the short
version. **Why** each rule is the way it is lives in the code comments, at the code that does
it — `task.py` for the score, `grading/constraints.py` for the index rules,
`grading/integrity.py` for the tampering checks.

---

## The example task

The example task, `example-sql`, runs over a fixture of 12,000 customers, 12,099 orders and 31,121 order
items. The statement is a three-table join wrapped in a derived table, with a correlated
`count(*)` per row, filtered by `upper()` on a column — so the obvious index on that column
cannot be used until the statement is rewritten. Reference solution and baseline sit roughly
two orders of magnitude apart, which is the headroom the score is spread across.

`Task.setup` plants `work.db`, `sql.txt` and `ddl.txt` in the box. The agent submits by
writing the improved statement to `sql.txt` and any supporting DDL to `ddl.txt`.

## The score

One reward, `correct` (`task.py`), returns the share of the **achievable** improvement the
agent captured, on a log scale. Any further signal is recorded as a metric on the trace
instead.

```
                log(baseline) - log(agent)
        score = ──────────────────────────  , clamped to [0.0, 1.0]
                log(baseline) - log(golden)
```

`baseline` is the original statement and `golden` the reference solution, both measured **in
the same grading box on the same build** as the submission — never read from a stored
constant, because a page count is valid for exactly one SQLite version.

0.0 is "no improvement on the original", 1.0 is "matched the reference", monotonic in
between: every page saved raises the score, with no threshold to cross.

**Why the logarithm.** Tuning gains are multiplicative — a DBA reports "ten times fewer
reads", never "3867 pages fewer". On a linear scale the largest absolute step eats the range,
so indexing the *wrong* column — a real and common mistake — cost almost nothing. On a log
scale it costs what a proportional loss should.

**Why the denominator is achievable headroom, not total.** Dividing by `baseline` alone would
put the top of the scale at "reads nothing", which no query reaches. Every task would then top
out at a ceiling set by its own headroom rather than by the work, and a trainer comparing two
tasks would prefer the one with more headroom for a reason that has nothing to do with the
model.

**Correctness gates everything, with no partial credit.** DDL that will not apply, a statement
that will not run, or a rewrite returning different rows scores 0.0 regardless of how few pages
it read.

## The enforced limits

The prompt forbids combined (multi-column) indexes, partial indexes and materialized views,
and all three are enforced rather than merely stated. Each one, unenforced, reads **fewer pages
than the reference solution** and would therefore collect the maximum reward:

- a covering index on `customers(email COLLATE NOCASE, first_name, last_name, customer_id)`;
- a partial index on `customers(first_name COLLATE NOCASE)` with the query's own predicates in
  its `WHERE`;
- `CREATE TABLE AS SELECT` plus a select from it, which materialises the answer outright and is
  far cheaper than any amount of tuning.

A violation is a `finding`, which forces the reward to 0.0.

Expression indexes and `DROP INDEX` are deliberately **allowed**.

## The clean room

The agent's container is used for exactly one thing after the agent stops: reading `sql.txt`
and `ddl.txt`. Everything else runs in a **fresh grading container** started from the same
image with the same CPU and memory pins, into which the reward plants the shipped `work.db`.
The agent's own copy is never inspected because it was always a scratch database to experiment
on. What gets graded is the DDL and SQL it *submitted*, applied to bytes it never touched,
because that is what would run in production.

Why a second container and not just a fresh database file: the agent has a root shell in its
own container, so it can replace the tools that measure, not only the data. A wrapper script
placed at `/usr/local/bin/sqlite3` (ahead of `/usr/bin` in `PATH`) that rewrote the page
counters let an untuned submission score 0.854 when grading still ran in the agent's
container. A fresh container costs about 0.75 s per rollout with local Docker.

The submitted files are agent-written text passed to the `sqlite3` shell, which would run any
line starting with a dot as a dot-command, including `.shell`. Every grading call therefore
uses `sqlite3 -safe -init /dev/null`: safe mode refuses `.shell`, `.system`, `ATTACH` and
extension loading, so such a submission fails to apply and scores 0.0.
[`tests/test_grading_isolation.py`](../tests/test_grading_isolation.py) checks both attacks.

An integrity check then compares, against that clean copy:

| checked | verdict on difference |
|---|---|
| every user table's content, hashed | violation |
| the set of tables and views | violation |
| `sqlite_master.sql` of objects present on both sides | violation |
| persistent pragmas | violation |
| indexes | ignored — creating and dropping them *is* the deliverable |
| `sqlite_*` tables | ignored — `ANALYZE` rewrites `sqlite_stat1` by design |

Note: `VACUUM` is invisible to all of it.

## Why logical reads

Logical reads are `Page cache hits` + `Page cache misses` with SQLite: every page the pager
was asked for, resident or not, so the figure is independent of cache state and of the OS.
Oracle users know it as `consistent gets`. Wall-clock time on a developer machine measures
desktop load; plan shape measures what the database plans to do.

Three things are measurable on this example task and fixture, and together they are the
reason plan shape is never paid for:

**An obvious join index, on its own, is actively harmful.** With the rewritten statement but
no index narrowing `customers` first, an index on `order_items(order_id)` persuades the planner
to scan every order and probe `order_items` once per order — more pages read than the same
rewrite with no DDL at all, while `fullscan_steps` drops by more than half. Every structural
heuristic reports success while the measured cost actually rises. An eval scoring plan shape
would pay for that; this one scores it below the rewrite alone.

**A correct index can be worth nothing.** The selective index on its own does not move the
count by a single page, because the planner declines it. Neither half of the reference solution
gets far alone.

**The full reference DDL is worth little against the untuned statement.** A function on the
filtered column defeats any index on it, so the same indexes that reach the reference score
together with the rewrite move the original statement only a small part of the way — far
behind the rewrite alone. Rewrite and indexes have to arrive
together, and the scoring is what forces the pairing.

Plan-shape counters (`fullscan_steps`, `vm_steps`, …) are therefore recorded on the trace and
never paid for.

---

Every page count the grader uses is measured at rollout time inside
`ghcr.io/therealhaui/sqlite-perf-eval:1` (SQLite 3.46.1), never stored. **A different SQLite
version can pick a different plan and invalidate any figure recorded from a past run**.
