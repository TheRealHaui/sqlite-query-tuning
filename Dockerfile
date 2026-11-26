# Sandbox image for the agent's box. Published publicly at
#
#   ghcr.io/therealhaui/sqlite-perf-eval:1
#
# and referenced by that exact tag in configs/*.toml files.
#
# Verifiers never builds an image. DockerRuntime only ever issues `docker run`
# (v1/runtimes/docker/__init__.py). Because the config names a PULLABLE ref rather than a
# bare local tag, `docker run` fetches it on first use and caches it, so a fresh clone needs
# no build step. Only whoever changes this file rebuilds and pushes.
#
# The same ref works for the remote runtimes: PrimeConfig.image is documented as "any
# pullable ref", and the platform pulls it outside the sandbox — image distribution is NOT
# affected by the box's own egress policy, so a locked-down `allow = []` run still works.
#
# This does NOT apply to the environment-server image. `verifiers/scripts/build.py`
# builds a separate image for `serve` / Hub publishing whose start command runs uvicorn.
# Two different things.
#
# THE AGENT IS ROOT IN THIS IMAGE (no USER is set), so it can replace any file in the box,
# including the sqlite3 binary. Grading therefore never trusts the agent's box: it reads the
# two answer files out of it and does everything else in a FRESH box started from this
# image (grading/auxiliary.py: clean_box). A non-root agent user is therefore not needed:
# it would only narrow what the agent can replace, where the fresh box removes the problem.


# Digest-pinned, NOT `python:3.11-slim`. That tag floats: Docker Hub rebuilds it on every
# Python patch release and Debian security update, and libsqlite3 moves with it. It has
# already drifted from Debian 12 bookworm to Debian 13 trixie. Since this eval grades on
# SQLite page counts, a base that silently changes the query planner could silently change
# every score with no code change and no signal. This digest resolves to Python 3.11.15 /
# Debian 13 trixie / SQLite 3.46.1.
#
# To bump: pull the new tag, read its digest, paste it here, and RE-BASELINE — any stored
# baseline or golden page count is only valid for one SQLite version.
FROM python@sha256:db3ff2e1800a8581e2c48a27c3995339d47bdf046da21c7627accd3d51053a93

# `python:*-slim` ships the Python sqlite3 MODULE but not the sqlite3 BINARY, and this eval
# needs the binary: CPython exposes neither sqlite3_stmt_status() nor sqlite3_db_status(),
# so `.stats on` in the shell is the only way to read page counts. Without this the metric
# degrades to {} on every rollout — silently, since stats.measure treats a failed exec as
# "no data" rather than an error.
#
# Installed at BUILD time, never at rollout time: installing in the box would require
# network egress during the run, which is exactly what `allow = []` is meant to switch off.
# Note: `apt-get update` does not upgrade any installed software; it only refreshes the
# list of available packages.
RUN apt-get update \
 && apt-get install -y --no-install-recommends sqlite3 \
 && rm -rf /var/lib/apt/lists/*



# KNOWN GAP in the pinning of this image — nothing below is broken, these are the parts
# not locked down yet:
#   - Only the four harness packages are pinned. Their own dependencies are resolved fresh
#     at every image build, so two builds of this file can differ. A lock file for the
#     transitive dependencies would close that. A published image is fixed by its tag.
#   - The apt sqlite3 package revision above is not pinned; the base-image digest does not
#     fix it. The version check at the end of this file fails the build if SQLite changes.
#   - checks.py compares the dependency list only — see its docstring.
#
# BEGIN HERMETIC Docker start operation - Docker dependencies for Verifiers installed and cached
#
# The harness program's dependencies inside Docker, pre-staged so no rollout Docker container has
# to fetch them at Docker startup.
#
# SOURCE OF TRUTH is the PEP 723 header of verifiers/v1/harnesses/bash/program.py, for the
# verifiers build pinned in pyproject.toml (0.2.2.dev41). That program is a standalone
# 406-line agent loop — verifiers itself never enters the box, and neither does this eval's
# own code, so this list is the Docker box's ENTIRE Python surface.
#
# Verifiers pins only `mcp`. openai, httpx and tenacity are unbounded there. The exact
# versions below are therefore THIS eval's decision, not conformance to a spec: the openai
# client mediates every agent turn, including how tool calls are formed and retried, so a
# major bump could change agent behaviour and move scores with no code change.
#
# WHEN BUMPING VERIFIERS: re-read that header. If its constraints move past the versions
# pinned here, the staged wheels no longer satisfy the resolve, and the offline check below
# fails the build. Which is the desired behavior.
#
# The uv wheel is DOWNLOADED ONCE and then installed from that local copy, rather than
# fetched separately for the install and for the offline stash. Same artifact, one round
# trip, and the staged copy is provably the one that is running.
#
# /opt/wheels is not a build convenience: PIP_FIND_LINKS below points at it for the lifetime
# of the image. Verifiers re-runs `pip install -U --user uv` on every rollout. Without
# the stash that does not fail — it stalls ~30s on DNS retries, then falls back to the system
# uv — and it only truly fails if a verifiers bump wants a newer uv than that one.
#
# WHAT THIS LEAVES BEHIND, and what must survive any future attempt to slim the image:
#
#   - ~/.cache/uv (~105 MB) is THE PAYLOAD. `uv pip install` fills it as a side effect, and
#     it is what `uv sync --script` resolves openai/mcp/httpx/tenacity from at rollout time.
#     Deleting it to shrink the image breaks every offline rollout.
#   - /usr/local/bin/uv IS LOAD-BEARING. It is what makes verifiers' per-rollout
#     `pip install -U --user uv` report "already satisfied" and exit 0, writing nothing
#     itself — verified, /root/.local/bin/uv does not exist. Remove the system uv and every
#     rollout reinstalls uv from /opt/wheels instead: it still works, but costs time and disk
#     on every rollout.
#   - openai/mcp/httpx/tenacity in system site-packages (~35 MB) are the only dead weight:
#     the harness runs under `uv run --script`, which builds its own venv from the cache and
#     never reads system site-packages. They are kept because installing them is what fills
#     that cache, and --system is the least surprising target for `uv pip install`.
RUN mkdir -p /opt/wheels \
 && pip download uv==0.12.1 -d /opt/wheels --no-deps -q \
 && pip install --no-cache-dir --no-index --find-links /opt/wheels uv==0.12.1 \
 && uv pip install --system \
      openai==2.52.0 \
      mcp==1.29.0 \
      httpx==0.28.1 \
      tenacity==9.1.4

# HERMETIC OPERATION. Staging the packages above is not enough on its own: pip and uv still
# consult the network unless told otherwise, even when everything they need is already on
# disk. These three point them at the local stashes instead.
#
#   PIP_NO_INDEX + PIP_FIND_LINKS  for verifiers' per-rollout `pip install -U --user uv`
#                                  (runtimes/base.py:_ENSURE_UV) -> /opt/wheels
#   UV_OFFLINE                     for `uv sync --script`         -> ~/.cache/uv
#
# UV_OFFLINE has to be an ENV VAR specifically because verifiers passes `--no-config` to uv,
# which suppresses a uv.toml but not the environment.
#
# Without them the two steps fail differently, which is worth knowing when debugging: pip
# stalls ~30s retrying DNS and then succeeds anyway off the system uv, while `uv sync` simply
# fails — and with it the whole rollout.
#
# Must be ENV, not ARG or `RUN export` (both exist only at build time and are gone at runtime).
# Only ENV writes into the image's Config.Env, which is what the processes and shells inside
# the container inherit when they start. Note that this also means an agent that wants to
# install something has to unset these in its own shell. Agents can do that, and that is
# accepted here.
ENV PIP_NO_INDEX=1 \
    PIP_FIND_LINKS=/opt/wheels \
    UV_OFFLINE=1




# This only tests at Docker build time if the above worked.
#
# `--network=none` runs the subsequent commands with no networking at all, replaying Verifiers'
# actual rollout bootstrap. If ANY of it reaches for the network, the Docker BUILD is supposed
# to fail here — at development time, on the machine of whoever changed something — instead of
# at rollout time in a lab's offline cluster where the failure is someone else's problem and
# looks like a broken eval.
#
# That is the reason the version pins above are version pins: this gate turns "we probably
# staged enough" into a fact that is re-verified on every build.
#
# Command details:
# WHY THE FIRST STEP INSPECTS OUTPUT INSTEAD OF THE EXIT CODE. `pip install -U` does NOT
# fail when it cannot reach an index and the package is already installed — it prints
# `Requirement already satisfied`, retries DNS five times, and exits 0. Since uv is
# installed system-wide above, an exit-code check here can never fire: strip PIP_NO_INDEX
# and PIP_FIND_LINKS from the image and the build would still pass, while every rollout
# silently spent ~30s in those retries. Not fatal, but exactly the kind of quiet regression
# the test here exists to catch, so the retry warnings themselves are the assertion. The exit-code
# check is KEPT as the outer `||` because it still catches the fatal case: a verifiers bump
# that needs a NEWER uv than the staged wheel, which pip cannot satisfy offline at all.
#
# Consequence for anyone editing this: do not add `2>/dev/null` back to that line. pip
# prints the retry warnings to stderr, so it suppresses the very output being asserted on,
# which is how the check gets weak.
#
# The header MUST mirror verifiers/v1/harnesses/bash/program.py. It is duplicated here
# because the box has no copy of verifiers to read it from — that duplication is the one
# piece of drift this gate cannot detect on its own, so it is checked host-side by
# `uv run python -m sqlite_query_tuning.checks`.
#
# Requires BuildKit, which is the default in modern Docker. If a build ever errors on the
# `--network=none` flag, the daemon is running the legacy builder.
RUN --network=none set -eu; \
    printf '%s\n' \
      '# /// script' \
      '# requires-python = ">=3.10"' \
      '# dependencies = ["openai", "mcp>=1.24.0,<2", "httpx", "tenacity"]' \
      '# ///' \
      'import openai, mcp, httpx, tenacity' \
      'print("offline bootstrap OK")' > /tmp/offline-gate.py; \
    export PATH="$HOME/.local/bin:$PATH" UV_INSTALL_DIR="$HOME/.local/bin"; \
    out="$(pip install -U --user uv 2>&1)" \
      || { echo "OFFLINE GATE: pip could not resolve uv without a network." >&2; \
           echo "  Stage the wheel in /opt/wheels and check PIP_NO_INDEX/PIP_FIND_LINKS." >&2; exit 1; }; \
    case "$out" in *Retrying*|*"name resolution"*) \
      echo "OFFLINE GATE: _ENSURE_UV reached for the network." >&2; \
      echo "  pip still exited 0 by falling back to the pre-installed uv, so this is not" >&2; \
      echo "  fatal at runtime — but every rollout burns ~30s retrying DNS first." >&2; \
      echo "  Check PIP_NO_INDEX and PIP_FIND_LINKS are still set." >&2; exit 1;; \
    esac; \
    uv sync --script /tmp/offline-gate.py -q --no-config \
      || { echo "OFFLINE GATE: uv could not resolve the harness dependencies offline." >&2; \
           echo "  Either a pin above drifted from program.py's PEP 723 header, or UV_OFFLINE is unset." >&2; \
           echo "  Re-read verifiers/v1/harnesses/bash/program.py and re-pin." >&2; exit 1; }; \
    uv run --script /tmp/offline-gate.py --no-config; \
    rm -f /tmp/offline-gate.py

# END HERMETIC Docker start operation - Docker dependencies for Verifiers installed and cached



# Very strict Docker build checks at development time, to avoid
# problems with the RL environment/eval later in production use.
# Every failure has to be investigated by the developer, and the
# upgrade verified completely.


# Fail the Docker build if these exact dependency versions
# are not installed. We want to avoid any kind of behavior
# change and drift between versions of the software we produce.
RUN EXPECTED=3.46.1 \
 && CLI="$(sqlite3 --version | cut -d' ' -f1)" \
 && MOD="$(python3 -c 'import sqlite3; print(sqlite3.sqlite_version)')" \
 && [ "$CLI" = "$MOD" ] || { echo "SKEW: $CLI != $MOD" >&2; exit 1; } \
 && [ "$CLI" = "$EXPECTED" ] || { echo "SQLITE DRIFT: got $CLI, expected $EXPECTED — re-baseline before changing this" >&2; exit 1; }


# Fail the BUILD if the CLI and the Python module ever disagree. Inside Debian both link
# the same libsqlite3, so they agree by construction — but that is an assumption worth
# enforcing rather than documenting. Measuring with one (the Python library) while
# the agent explores with the other (sqlite3 on the shell) could grade a plan the agent never saw.
RUN CLI="$(sqlite3 --version | cut -d' ' -f1)" \
 && MOD="$(python3 -c 'import sqlite3; print(sqlite3.sqlite_version)')" \
 && echo "sqlite3 CLI=$CLI  python module=$MOD" \
 && [ "$CLI" = "$MOD" ] || { echo "SQLITE VERSION SKEW: $CLI != $MOD" >&2; exit 1; }




# Matches DockerConfig.workdir, which is where runtime.write() places relative paths and
# where the bash harness starts the agent.
WORKDIR /app
