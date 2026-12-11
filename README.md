# SQLite query tuning

A [verifiers](https://github.com/PrimeIntellect-ai/verifiers) v1 environment that hands an
agent a slow SQLite query and asks it to tune it. Scored on **logical reads** — how many
database pages the query has to touch — not on wall-clock time, and not on how tidy the
execution plan looks.

## Why that metric

On a personal computer, tuning means "finish as fast as possible". On a server serving many
clients at once it means something else: use as few resources as possible, so that as many
clients as possible can be served. Real-time systems aside, that is the general rule.

For a database query, the resource that counts is database/operating system blocks read. Not
rows, not table accesses, not a clean-looking execution plan - a plan is what the engine
*intends* to do, which is not necessarily what it actually does. So this eval measures blocks
read (pages in SQLite terminology), and pays for nothing else.

## Quick start

```bash
uv run eval @ configs/sqlite-query-tuning.toml
```

Requires Docker running, and `PRIME_API_KEY` in the environment or a valid `prime login`.
The container image is pulled on first use — **you do not need to build anything.**

## The task

The agent gets a slow query, its own copy of the database, and a shell. It submits by writing
the improved query to `sql.txt` and any supporting DDL - indexes, `ANALYZE`, whatever — to
`ddl.txt`. The statements are real-world SELECTs that join tables, aggregate, and so on.
Solving them takes both a rewrite and the right indexes. Neither half gets far on its own.

Grading applies the submissions to a **fresh copy** of the database. Whatever the agent did to
its own copy is ignored — it was a scratch database to experiment on, and experimenting on
it is the job. It also closes the cheapest trick available: `DELETE FROM my_table` makes any
query fast.

The prompt rules out composite indexes, partial indexes or materialized views, and the grader
enforces those rules. Each rule left unchecked beats the reference solution outright.
Therefore, stating a rule without checking it would be the same as having no rule.

## Why not execution-plan shape

*"Add indexes until no full scans remain"* is what the internet is full of, and a model
trained on it converges there. It is wrong, and the rollouts show it.

Models converge on join indexes like these, which any reviewer would approve:

```sql
CREATE INDEX idx_orders_customer_id     ON orders(customer_id);
CREATE INDEX idx_order_items_order_id   ON order_items(order_id);
CREATE INDEX idx_customers_last_name    ON customers(last_name);
```

That submission drives full scans **down** - every structural heuristic reports success - while
the measured cost stays more than an order of magnitude above the reference solution. It scores
accordingly low. With no index narrowing `customers` first, the index on `order_items` talks
the planner into scanning every order and probing `order_items` once per order.

The same trap has a sharper form: an index that cannot be used at all. Leave a function on a
filtered column — `upper(email) LIKE …` — and the textbook index on that column is dead weight,
so a submission can add every correct index to the untuned statement and still end up far
behind a plain rewrite with no index at all.
Rewrite and indexes have to arrive together.

That is why plan counters are recorded on the trace for diagnosis, and why pages read is the
only thing carrying a weight.

## Scoring

Score is the share of the *achievable* improvement the agent captured, on a log scale: **0.0**
for no improvement on the original query, **1.0** for matching the reference solution, and
monotonic in between, so every page saved counts for something.

Both ends of that scale are measured in the same fresh grading container as the submission,
each on a freshly planted copy of the database, never read from a stored number - a page count
is only valid for one SQLite version. And correctness gates everything: DDL that will not
apply, a query that will not run, or one returning different rows scores 0.0 no matter how few
pages it read.

The scale is logarithmic because tuning gains are multiplicative — a DBA reports "ten times
fewer reads", never "3867 pages fewer". The formula, and the rest of the grader's design, is
in [`docs/grading.md`](docs/grading.md).

## Known limitations

- **Logical reads count database pages only.** SQLite's temporary B-trees — for sorting,
  `GROUP BY`, `DISTINCT` and materialized CTEs — have their own page cache and are not
  counted. On the example tasks this cannot beat the reference solution, but every new task
  should be checked for whether materializing a repeated subexpression could.
- **The image is reproducible by its tag, not by a rebuild.** The harness packages inside it
  are pinned, their own dependencies are resolved at build time.
- **Grading starts a second container per rollout.** Its cost is measured with local Docker
  only, not yet on Prime sandboxes.

## Where things are

| | |
|---|---|
| [`docs/grading.md`](docs/grading.md) | the scoring formula, the enforced limits, and the clean room |
| [`sqlite_query_tuning/task.py`](sqlite_query_tuning/task.py) | the prompt, the task row, and `correct()`, the reward |
| [`sqlite_query_tuning/grading/`](sqlite_query_tuning/grading/) | measurement, constraint and integrity checks, the fresh grading box |
| [`tests/test_grading_isolation.py`](tests/test_grading_isolation.py) | regression test against reward hacking via the grading tools (needs Docker) |
| [`Dockerfile`](Dockerfile) | the sandbox image, `ghcr.io/therealhaui/sqlite-perf-eval:1` |
| [`configs/`](configs/) | the eval config: model, Docker runtime, network lock-down |

## Contact

Custom database performance tasks (SQLite, PostgreSQL, Oracle) and RL environments:
[michael.hausegger@hausegger.tech](mailto:michael.hausegger@hausegger.tech) ·
[hausegger.tech](https://hausegger.tech)

## License

[Apache-2.0](LICENSE) — Copyright 2026 Michael Hausegger, [hausegger.tech](https://hausegger.tech). See [NOTICE](NOTICE).
