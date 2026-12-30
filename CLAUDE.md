# CLAUDE.md

Project-wide instructions for Claude Code (claude.ai/code) when working with the Kasal codebase.

## Context Layering

Claude reads context from multiple CLAUDE.md files. The closest one to the file
you are editing wins on specifics:
- **This file**: Project-wide patterns and rules
- **src/backend/CLAUDE.md**: Backend-specific instructions
- **src/frontend/CLAUDE.md**: Frontend-specific instructions
- **Per-layer files** (added for precision). This list is exhaustive — if a layer
  is not named here it has no CLAUDE.md, so do not go looking for one:
  - `src/backend/src/api/CLAUDE.md` — FastAPI routers
  - `src/backend/src/services/CLAUDE.md` — business logic
  - `src/backend/src/repositories/CLAUDE.md` — data access
  - `src/backend/src/services/execution/CLAUDE.md` — the three execution paths
    (Chat / Agent Builder / Flow Builder) and the machinery they share
  - `src/frontend/src/shared/a2ui/CLAUDE.md` — the A2UI generative-UI system
    (renderer + composer + catalog + UIConfigurator + exported-app vendoring).
    **Read before adding/editing an A2UI component** — the touchpoints span
    frontend, backend and the export template.

  The capability packages under `src/backend/src/services/` (`tools/`, `memory/`,
  `guardrails/`, `security/`, `knowledge/`, `export/`, `trace/`) have NO CLAUDE.md
  of their own; `services/CLAUDE.md` ("Two shapes live here") covers them, and
  `src/backend/CLAUDE.md` has the memory package map. To check this list:
  `git ls-files | grep 'CLAUDE.md$'`.

## How we build: contract, test, code

**Every change in behaviour goes in this order: agree the contract, write tests
from it that fail, then write the code that makes them pass.** It applies to
features and to bug fixes, in the backend, the frontend and `packaging/`.

### 1. Contract

Write down what the caller sees before anything that implements it:

| You change | The contract is | It lives in |
|---|---|---|
| An API endpoint | Request and response schemas, `response_model`, status codes, who may call it | `src/backend/src/schemas/`, the route in `src/backend/src/api/` |
| What the UI reads from it | The TypeScript type, field for field the same as the schema | `src/frontend/src/types/`, `src/frontend/src/api/` |
| A service or repository | Typed public methods and the exceptions they raise; a `Protocol` when there is more than one implementation | The service's package |
| An agent tool | Its arguments schema and what it returns, errors included | `src/backend/src/services/tools/` |
| Stored data | The model, its migration and its self-heal step | `models/`, `migrations/`, `db/self_heal/` |
| A component or store | Its props or its state interface | Next to it |
| The pip package | The names in `__all__`, the commands and options, the settings file | `packaging/kasal/` |

- **For a new feature, or a change that breaks an existing contract, show the user
  the contract and the list of test cases in plain words, and wait for their OK.**
  For a bug fix the contract usually exists already: go to step 2.
- **Name every shape.** A new endpoint returns a schema, not `Dict[str, Any]`.
- **A contract tells the truth.** What cannot be done is an error, never
  `success: true`. A setting or field that is accepted has an effect; if nothing
  reads it yet, leave it out.
- **Say what happens at the edges**: who is refused, what another teamspace sees
  (nothing), and what happens to input that is too long (never cut it silently).
- **Adding an optional field is safe. Removing, renaming or retyping one breaks
  callers**: change the schema, the TypeScript type, the pip package and
  `src/docs/` together. Nothing compares the TypeScript types with the schemas
  automatically, so check them against each other by hand.

### 2. Test

- Write the tests from the contract, in the repository (see "Where tests go"): what
  works, each error, each role that is refused, another teamspace, the limits. For
  a bug, the first test reproduces it.
- **Run them and watch them fail for the right reason**: the behaviour is missing.
  A typo or a broken fixture is not a red test. A test that passes straight away
  shows nothing; find out why before going on.
- Test through the contract, not the internals. Replace only what is outside
  Kasal or slow (model calls, HTTP, the clock), never the code under test.

### 3. Code

- Write the least code that makes the tests pass. Then clean up with the tests green.
- **Never weaken, skip or delete a test to get to green.** If the test or the
  contract turns out to be wrong, say so, and correct the contract first.
- Work in small rounds, one behaviour at a time, rather than all tests and then all code.
- Contract, tests and code go in the same pull request, and every commit passes
  the tests: commit a failing test together with the code that fixes it.

### Before you say it is done

From `src/backend`, for a change on either side:

```bash
uv run python check_tests_first.py --base <branch the change goes into>
```

It runs your changed tests against the old code and fails when none of them fails
there; CI runs it on every pull request. Then run the full checks of the side you
changed. Tell the user what the failing run said, not only that the tests pass now.

**What needs no new test:** documents, formatting, and code that only moves. The
existing tests must pass before and after, unedited apart from import paths. Say it
in the commit message, which excuses the files of that commit only:

```
Tests-First: not needed - <reason>
```

To try something out first, do it in a temporary folder, throw it away, and start
again from the contract.

## Important Project Rules

### Dependencies
- **Python dependencies are managed with `uv`** — declared in `src/backend/pyproject.toml` and pinned in `src/backend/uv.lock` (both committed). There is no `requirements.txt`.
- Install dependencies: `cd src/backend && uv sync`
- To change a dependency: edit `pyproject.toml`, run `uv lock` (regenerates `uv.lock`), then `uv sync`. Never hand-edit `uv.lock`.
- The Databricks App deploy (`src/deploy.py`) deploys `src/` from Git: `src/package.json` builds the frontend on Databricks and `src/entrypoint.py` runs `uv run --locked --project backend` against `backend/pyproject.toml` + `backend/uv.lock` at startup. Never add a `requirements.txt` under `src/` — the Apps builder would pip-install from it and bypass uv.
- Key dependencies include: psutil (for process management), litellm, databricks-sdk. The agent engine is first-party code under `src/backend/src/` — it is no longer a separate `kasal_engine` package.

### Documentation Location
- **ALWAYS create documentation in `src/docs/` directory**
- Do not create docs in the root `docs/` folder
- The frontend build copies `src/docs/` to `src/frontend/.generated/public/docs/` for display, leaving out internal pages (`archive/`, `reviews/`, the files listed in `src/scripts/build-tasks.cjs`, and any page whose opening carries a `**Status: internal` banner)
- Follow existing documentation patterns and naming conventions

### Where tests go
- **Tests are part of the project.** Backend and pip package:
  `src/backend/tests/unit/` (mirror the source path; `packaging/` for the pip
  package) or `src/backend/tests/integration/`. Frontend: `*.test.ts(x)` next to the
  file it covers
- Only throwaway scripts and temporary files go in `/tmp`, never in the project

### Service Management
- **DO NOT restart backend or frontend services** - They are managed externally
- Backend uses `--reload` flag and auto-detects code changes
- Frontend uses hot module replacement (HMR) and auto-updates in browser
- Check service status: `ps aux | grep uvicorn` (backend) or `ps aux | grep "npm start"` (frontend)

### Code Quality Standards
- **CRITICAL: All operations must be async and non-blocking**
- **CRITICAL: Never include real URLs, endpoints, or addresses in code**
- Always use placeholder values like "https://example.com" or environment variables
- Follow clean architecture principles
- **Keep files small** — see File Size Limits below (≤800 lines target, 1500 hard ceiling)
- Never commit without running linting tools

### File Size Limits (keep files small)

**Target ≤ 800 lines per file. 1500 is the hard ceiling.** Same pair for source
and tests.

Set from the tree as it is: about 94% of files are under 800, and under 2% are
over 1500 — exceptional, which is what a ceiling should mean. The previous pair
(400 / 800) put the target at the 75th percentile and left 131 files above the
"hard" ceiling, so it taught people to skip the rule rather than split the file.

The point is reviewability, not tidiness: a 2,000-line module cannot be read in
one sitting, cannot be reviewed properly, and blows out the context of every
future change to it. Applies to `.py`, `.ts`, and `.tsx` under `src/backend/` and
`src/frontend/src/`.

**The ratchet — this is the operative rule:**
- **Never create a new file over the target.** If what you are writing will land
  above 800 lines, it is at least two modules; design it that way from the start.
- **A file already over the ceiling must not grow.** When adding to one, extract
  the new code (and the cohesive block it belongs to) into a sibling module
  instead of appending. "It was already 2,000 lines" is not a licence to make it
  2,100.
- **Touch it, shrink it.** Any non-trivial edit to a file over the ceiling should
  leave it smaller than you found it — pull out one coherent seam, not a token
  gesture.
- **Functions: 200 lines at most.** A Python function or method in
  `src/backend/src` may not pass 200 lines; one already over may only shrink.
  Split it into named steps.
- **CI enforces this** for `src/backend/src` and `src/frontend/src` (not yet for
  `src/backend/tests`) with `src/backend/tests/unit/architecture/test_size_ratchet.py`
  (see "Enforcement ratchets" below). When you shrink a baselined file or
  function, that test fails until you lower the baseline with its `--update`.
- **Do not mass-refactor files you were not asked to touch.** Splitting modules
  the crew/flow **subprocess** imports is high-risk (see
  `src/backend/src/services/execution/CLAUDE.md`); a drive-by split that passes
  in-process tests can still break the spawned interpreter. Shrink what the task
  puts you in, and flag the rest.

**Split along real seams, never at an arbitrary line number.** A good split is
one another engineer can name:
- **Services** — split by strategy/concern into a package
  (`foo_service/` with one module per strategy), not `foo_service_part2.py`.
- **Custom tools** — the heavy PowerBI/metric-view tools already show the
  pattern: a thin tool class plus a `*_utils/` package of pure helpers
  (parsing, emitting, validating). Follow it.
- **React components** — extract sub-components, `hooks/`, and pure helpers;
  a component file should be JSX plus wiring, not business logic.
- **Keep the public import path stable.** Re-export from the package
  `__init__.py` / `index.ts` so call sites do not churn.

**Known offenders.** None: no source or test file is over the 800 target
(2026-12-29), and the size ratchet's file baseline is empty, so the first file to
cross it fails that test. There is no hand-maintained table here: a list goes
stale the week it is written (an earlier one named 8 files, three of them under
paths that no longer existed). Ask the tree instead:

```bash
# worst offenders, source only
find src/backend/src src/frontend/src \( -name '*.py' -o -name '*.ts' -o -name '*.tsx' \) \
  ! -path '*/node_modules/*' ! -name '*.test.*' -exec wc -l {} + \
  | sort -rn | awk '$1 > 800 && $2 != "total"' | head -40
```

The `$2 != "total"` matters: `wc -l` emits a `total` row per batch, and without
it the count reads one too high — which is exactly how the number above was
previously wrong.

Keep it at none: when a change would take a file over the target, split it
along a seam as part of that change.

Counts drift with every commit: treat the files above as "which files", not as
current sizes, and run the command when the number matters.

Check before you commit: `wc -l <files you touched>`.

### Enforcement ratchets

Several checks freeze existing debt so it can only shrink. They fail when a count
grows, and most also fail when a count drops until you record the gain. Lower a
baseline from `src/backend` with the owning test's `--update`, and commit the JSON
with the change that earned it:

```bash
uv run python tests/unit/architecture/test_size_ratchet.py --update                 # file + function size
uv run python tests/unit/architecture/test_ruff_ratchet.py --update                 # BLE001/S110/TRY400/G004/B904
uv run python tests/unit/architecture/test_env_reads_stay_in_config.py --update     # env reads
uv run python tests/unit/architecture/test_no_exception_text_in_http_errors.py --update
```

`--update` only ever lowers a baseline; it cannot absorb a regression, so when a
count grows, fix the code. Never hand-edit a baseline upwards. The same rule
applies to the import-linter `ignore_imports` lists in `src/backend/pyproject.toml`
(delete a line when you fix the import; never add one), the mypy baseline
(`check_types.py`) and the ESLint `--max-warnings` cap in
`.github/workflows/quality.yml`. Details: `src/docs/continuous-integration.md`
("Ratchets"). Run them all with `uv run pytest -q tests/unit/architecture`.

### Build and Deploy
- **Build frontend static assets**: `python src/build.py`
- **Deploy application**: `python src/deploy.py --profile <profile>` (deploys the pushed branch from Git; app config in `src/deploy.config.yaml`, template `src/deploy.config.example.yaml`)

## Architecture Overview

Kasal is an AI agent workflow orchestration platform with a **clean architecture pattern**:

**Frontend (React + TypeScript)** → **API (FastAPI)** → **Services** → **Repositories** → **Database**

### Technology Stack
- **Backend**: FastAPI + SQLAlchemy 2.0 (async) + Alembic (Python 3.11, pinned `>=3.11,<3.12`)
- **Frontend**: React 18 + TypeScript + Material-UI + ReactFlow, built with **Vite**
- **AI Engine**: Kasal's own agent runtime, in `services/execution/runtime/` (agents, tasks, crews, the tool-call loop) over `services/execution/events/`
- **Database**: SQLite (dev) / PostgreSQL / Databricks Lakebase (prod)
- **Authentication**: Databricks OAuth (OBO / SPN); JWT for app sessions

### Project Structure
```
src/
├── backend/                  # FastAPI backend (see backend/CLAUDE.md)
│   ├── src/                 # Core application code
│   ├── tests/               # Unit and integration tests
│   └── migrations/          # Database migrations
├── frontend/                # React frontend (see frontend/CLAUDE.md)
│   └── src/                 # React application
└── frontend_static/         # Built frontend assets
```

## Development Workflow

### Quick Start
1. **Backend**: `cd src/backend && ./run.sh` (auto-reloads on changes)
2. **Frontend**: `cd src/frontend && npm start` (hot module replacement)
3. **Tests**: See respective CLAUDE.md files for testing commands

### Key Principles
- **Contract, test, code**: In that order, every time (see "How we build")
- **Clean Architecture**: Separation of concerns across layers
- **Async-First**: All I/O operations must be async
- **Type Safety**: Strong typing in both backend (mypy) and frontend (TypeScript)
- **Test Coverage**: Minimum 80% for backend, comprehensive frontend testing

## Special Considerations

### Memory and Persistence
- Crews generate deterministic IDs for memory persistence
- Group isolation ensures tenant data separation
- Databricks Vector Search integration for advanced memory backends

### Model Integration
- Support for multiple LLM providers (Databricks, OpenAI, Anthropic, etc.)
- Model configurations in `src/backend/src/seeds/model_configs.py`
- Automatic handling of provider-specific requirements

### Databricks Apps Integration
- **When searching for Databricks Apps information, always check first**: https://apps-cookbook.dev/docs/streamlit/authentication/users_obo
- This reference covers authentication patterns and user on-behalf-of (OBO) flows

For detailed backend instructions, see: **src/backend/CLAUDE.md**
For detailed frontend instructions, see: **src/frontend/CLAUDE.md**
- always make sure whenever you develop anything you stick to the service and
  repository architecture patterns. **Not** the unit-of-work pattern —
  `src.core.unit_of_work` has been deleted, and a second way to acquire a session
  is the bug class the architecture tests exist to prevent. The three rules CI
  enforces are in `src/backend/src/services/CLAUDE.md`: a service never builds
  queries or persists rows, never opens a session, and reaches another domain's
  data through that domain's *service* rather than its repository.

## graphify

This project has a graphify knowledge graph at graphify-out/.

Rules:
- Before answering architecture or codebase questions, read graphify-out/GRAPH_REPORT.md for god nodes and community structure
- If graphify-out/wiki/index.md exists, navigate it instead of reading raw files
- For cross-module "how does X relate to Y" questions, prefer `graphify query "<question>"`, `graphify path "<A>" "<B>"`, or `graphify explain "<concept>"` over grep — these traverse the graph's EXTRACTED + INFERRED edges instead of scanning files
- After modifying code files in this session, run `graphify update .` to keep the graph current (AST-only, no API cost; it reuses cached extractions for unchanged files). `graphify-out/` is gitignored and local to each checkout, so a fresh worktree has no graph until you build one with `graphify .`
