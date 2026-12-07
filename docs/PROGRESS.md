# GRAFT — Research Progress Log

**GRAFT**: Graph-verified Reinforcement learning for Agentic reFacToring
**Research area:** Multi-Agent Reinforcement Learning & Verifiable Code Synthesis
**Branch:** `research-v2` · **Last updated:** 2026-12-07

This log records what was built, what was found, and every decision that affects the
experiments, so results can be reproduced and defended in the paper. The research plan
(research questions, method M1–M6, baselines, timeline) lives in the plan document
"GRAFT — Research Plan v2".

---

## Status at a glance

| Item | Status |
|---|---|
| Week 1 — benchmark + build harness | ✅ Done (about one week ahead of plan) |
| Week 2 — Java Code-KG, impact sets, targeted tests | ⏳ Next |
| Projects building at `before` and `after` | **17 / 17** |
| Tests run per state | ~63,000 |
| Known failing tests at the reference | 3 (junit5), identical at both states |
| Unit tests in this repo | 66 passed, 1 skipped (legacy graph tests) |

---

## 1. Research direction (summary)

| Topic | Decision |
|---|---|
| Problem | Multi-agent refactoring systems (RefAgent, MANTRA, REFINE) are prompt-only; multi-agent RL for code (CURE, AT-GRPO) is function-level with no repository graph |
| Approach | Three role-specialised agents (Planner, Editor, Verifier) trained jointly with multi-agent RL, using rewards verified by a code knowledge graph and AST checks |
| Core novelty | **GCCA** — Graph-Counterfactual Credit Assignment: the KG supplies the *exact* correct action for a failed step, so credit is assigned without the extra rollouts that CCPO and C3 (2026) need |
| Main baselines | Prompt-only MAS, single-agent GRPO, AT-GRPO (shared reward), CURE-style co-evolution, **CCPO**, **C3** |
| Benchmarks | SWE-Refactor (main, Java), CodeTaste (transfer) |

---

## 2. Repository cleanup (2026-12-01)

| Action | Detail |
|---|---|
| Backup | Full v1 kept on branch `legacy-v1` |
| Removed | `src/agents`, `src/llm`, `src/memory`, `src/rewards`, `src/training`, `visualiser/`, `notebooks/`, old docs/screenshots, 12 test files |
| Kept | `src/graphs/` (to be migrated in week 2), `src/sandbox/` |
| Result | 83 → 19 files; 21 → 6 core dependencies |
| Project config | Renamed to `graft`, Python 3.12 via `uv`, `train` extra for GPU machines (verl, peft, trl, vllm, wandb) |

---

## 3. Benchmark: SWE-Refactor

### 3.1 Download — `scripts/download_swe_refactor.py`
- Fetches the **latest** Zenodo version of the SWE-Refactor record (resolved: record 23194601, published 2026-10-06).
- Verifies MD5 checksums, unpacks, and writes `data/swe_refactor/manifest.json` (record id, version, DOI) for exact reporting.

### 3.2 What the data contains

| Property | Value |
|---|---|
| Instances | 1,099 pure refactorings |
| Projects | 18 Java projects (17 used, see §5.4) |
| Refactoring types | Extract Method 441 · Move Method 410 · Extract And Move 142 · Inline 71 · Move And Rename 21 · Move And Inline 14 |
| Per instance | commit id, before/after code (method and whole file), file paths, compile command, JDK, test result |
| JDKs needed | 8, 11, 17, 21 |

### 3.3 Data quirks found and handled — `src/data/swe_refactor.py`

| Quirk | Handling |
|---|---|
| `repos.txt` lists only 10 of 18 projects | Own URL map for all 18 |
| `hasTestC` missing in 1,098 / 1,099 | Not used; `testResult` (bool) used instead |
| `callGraph` missing in 837 | Ignored; we build our own graph |
| `compileJDK` given as `1.8` for Java 8 | Normalised `1.x` → `x` |
| Optional fields missing in some rows | Optional in the schema; essential fields stay required and fail loudly |
| Duplicate ids | Checked on load (none found) |

**Consequence for the method:** all six refactoring types are method-level, so the
refactoring operators (M2) are reduced to Extract / Move / Inline and their combinations;
rename-field and change-signature are dropped.

---

## 4. Train / test split (frozen 2026-12-06)

### 4.1 Procedure — `src/data/split_search.py`
A hand-picked split had a strongly different type mix (test 64% Extract Method vs. train 28%).
All 8,008 combinations of 6 test projects were searched under rules fixed **before** any model was run:

| Rule | Value |
|---|---|
| Test projects | 6, project-disjoint from train |
| Always in train | guava (27% of all data) |
| Test share | 28–40% of instances |
| Minimum per refactoring type in test | 3 |
| Objective | Lowest Jensen–Shannon divergence between train and test type mix; ties → test share closest to 33% |

### 4.2 Result

| | Hand-picked | **Frozen (rank 1)** |
|---|---|---|
| JS divergence | 0.1315 | **0.0082** (16× lower) |
| Test projects | pmd, commons-io, hibernate-orm, javaparser, gson, jadx | **commons-io, gson, hibernate-search, junit4, junit5, shenyu** |
| Test instances | 376 | **348 (32%)** |
| Train instances | 723 | **751** (748 after excluding elasticjob) |

Test type mix: Extract Method 151 · Move Method 112 · Extract And Move 46 · Inline 21 · Move And Rename 11 · Move And Inline 7.
Both JUnit projects sit in test, so related codebases cannot leak across the split.
The split file is `data/splits/swe_refactor_split.json`; `TEST_PROJECTS` in the loader is never changed.

---

## 5. Build harness — `src/harness/`

### 5.1 Design

| Piece | Behaviour |
|---|---|
| Repositories | One partial clone per project (`git clone --filter=blob:none`) in `data/repos/` |
| States | `after` = the developer's refactoring commit; `before` = its parent (the agents' starting point) |
| Worktrees | Disposable checkout per build in `data/work/`, removed after the build (`--keep` to inspect) |
| Containers | `maven:3.9-eclipse-temurin-{8,11,17,21}` chosen by the instance's JDK; Gradle projects use their own wrapper |
| Caches | `data/cache/m2` and `data/cache/gradle` shared by all builds |
| Outputs | Log per build in `data/logs/`; one JSON line per build in `data/harness_results.jsonl` |
| Commands | `python -m src.harness.build --id <id> --state before|after`, `--smoke` (one instance per project), `--project`, `--failed`; `python -m src.harness.report --errors` |

### 5.2 Verification model (SWE-bench style)
Builds no longer stop at the first failing test:
- Maven: `-Dmaven.test.failure.ignore=true`
- Gradle: a mounted init script sets `ignoreFailures = true`, plus `--continue`

JUnit XML reports (`src/harness/junit_xml.py`) are parsed into total, skipped and failing
test ids. A build is **OK** when it compiles and the test phase completes. A patch will be
judged by **new** failing tests relative to the reference, not by an all-green suite.

### 5.3 Changes to dataset commands (applied automatically, logged per build)

| Fix | Where | Reason |
|---|---|---|
| Close unbalanced quote | commons-io | Dataset command is truncated mid-quote |
| `-Dsurefire.failIfNoSpecifiedTests=false` | Any `-Dtest=` command | Excluded tests that do not exist made Maven fail (pmd's command lists commons-io test names) |
| `-B` | All Maven | Non-interactive output |
| `--no-build-cache` | All Gradle | Projects' remote build caches fail or reject access |
| Record test failures instead of stopping | All | See §5.2 |
| `-Djava.awt.headless=true` | checkstyle | GUI tests without a display |
| `-x spotlessCheck` | junit5 | Formatter plugin crashes while fingerprinting its config; formatting is not behaviour |

Each log starts with the executed command, the original dataset command and the list of fixes.

### 5.4 Test exclusions and project exclusion
Applied identically to every system evaluated.

| Project | Excluded | Reason |
|---|---|---|
| checkstyle | `CommitValidationTest`, `TreeTableTest`, `MainFrameTest`, `MainTest#testExistingTargetFileButWithoutReadAccess` | Needs git history / a display; root ignores read permissions |
| commons-io | 6 permission tests in `FileUtilsTest`, `FileUtilsDeleteDirectoryLinuxTest`, `FileUtilsCleanDirectoryTest`, `FileFilterTest` | Containers run as root, which ignores read-only flags |
| pmd | `*IT` | Integration tests need a packaged PMD distribution |
| **shardingsphere-elasticjob** | **Whole project** | Needs unpublished sibling SNAPSHOT modules; 3 train instances, 0 test (`EXCLUDED_PROJECTS`) |

### 5.5 Environment issues solved

| Symptom | Root cause | Fix |
|---|---|---|
| `docker: command not found` | Dangling link left by an uninstalled Docker Desktop | Switched to Colima (4 CPU, 8 GB, 100 GB) |
| `docker-credential-desktop` not found | Stale `credsStore` in `~/.docker/config.json` | Removed the entry |
| Empty `/work`, Maven `MissingProjectException` | Path spelled `/Users/Shubham`, real home `/Users/shubham`; the Linux VM is case-sensitive | Mount paths use the true home-path case |
| git exit 128 inside builds (junit5) | Worktree `.git` pointers hold host paths that do not exist in the container | Repos mounted at `/repos`; pointers rewritten to that path |
| hibernate-orm reported 0 tests | Results written to `target/test-results`, not `build/test-results` | Result search covers any build folder |
| `src/data` missing from a patch | `.gitignore` rule `data/` also matched `src/data/` | Rule changed to `/data/` |
| New package not importable | Editable install recorded packages before `src/data` existed | `packages.find include=["src*"]`, pytest `pythonpath=["."]` |

### 5.6 Smoke results (one instance per project)

| Project | Split | JDK | Build time | Tests `after` | Tests `before` | Failing (both) |
|---|---|---|---|---|---|---|
| checkstyle | train | 11 | 2.6–3.1 min | 5,377 | 5,377 | 0 |
| commons-io | test | 17 | 2.7–2.9 min | 2,026 | 2,025 | 0 |
| commons-lang | train | 11 | 1.6 min | 8,381 | 8,380 | 0 |
| gson | test | 17 | 0.5 min | 1,427 | 1,426 | 0 |
| guava | train | 8 | 0.8 min | 0 * | 0 * | 0 |
| hertzbeat | train | 17 | 1.5 min | 565 | 565 | 0 |
| hibernate-orm | train | 21 | 14.8–15.8 min | 18,957 | 18,957 | 0 |
| hibernate-search | test | 11 | 0.8 min | 555 | 555 | 0 |
| jadx | train | 17 | 4.0 min | 837 | 835 | 0 |
| javaparser | train | 17 | 1.6–1.7 min | 3,784 | 3,784 | 0 |
| junit4 | test | 8 | 0.2–0.3 min | 1,010 | 1,004 | 0 |
| junit5 | test | 21 | 5.2–5.4 min | 5,732 | 5,732 | 3 |
| mockito | train | 17 | 2.0–2.2 min | 2,407 | 2,396 | 0 |
| pmd | train | 11 | 2.9–3.5 min | 8,174 | 8,170 | 0 |
| shenyu | test | 17 | 10.1–11.0 min | 2,376 | 2,376 | 0 |
| shiro | train | 17 | 2.5–2.6 min | 855 | 851 | 0 |
| zxing | train | 17 | 0.7 min | 476 | 474 | 0 |

\* guava's dataset command uses `-DskipTests` (the benchmark's own protocol); it will get targeted tests in week 2.

**Known failing tests at the reference (junit5, both states):**
`com.example.vintage.VintageTest#failure` (intentional failure in a documentation example),
`Gradle Test Executor 1#failed to execute tests` (that example's test run),
`ExtensionComposabilityTests#overrides mayReturnZeroTestTemplateInvocationContexts`.

**`before` has slightly fewer tests** in 7 projects because developers added tests together
with some refactorings. Agents' patches are evaluated with the tests that exist at `before`,
as in SWE-Refactor.

---

## 6. Decisions that affect the experiments

| # | Decision | Reason |
|---|---|---|
| D1 | Only published benchmarks with a released, project-disjoint split | Standard and reproducible evaluation |
| D2 | Split chosen by exhaustive search with rules fixed in advance | Removes train/test task-mix shift; defensible in review |
| D3 | Method-level refactoring operators only | Matches the six types in SWE-Refactor |
| D4 | Pass = compiles + no new failing tests vs. the reference | Large suites contain unrelated known failures |
| D5 | Every command change and test exclusion is logged and applied to all systems | No method gains from harness differences |
| D6 | Exclude shardingsphere-elasticjob | Unbuildable dependencies; 3 train instances |
| D7 | **Two-tier verification**: fast targeted checks for training rewards, full build for final evaluation | Full builds take 0.2–16 min, too slow for RL rollouts |

---

## 7. Code added

| Path | Purpose | Tests |
|---|---|---|
| `scripts/download_swe_refactor.py` | Zenodo download + checksums + manifest | — |
| `src/data/swe_refactor.py` | Loader, repo URLs, frozen split, exclusions, stats | `tests/test_swe_refactor.py` |
| `src/data/split_search.py` | Exhaustive balanced split search | `tests/test_split_search.py` |
| `src/harness/build.py` | Docker build harness, command fixes, exclusions | `tests/test_harness.py` |
| `src/harness/junit_xml.py` | JUnit XML → per-test outcomes | `tests/test_junit_xml.py` |
| `src/harness/report.py` | Status table and error excerpts | `tests/test_harness.py` |
| `src/harness/resources/ignore-test-failures.gradle` | Gradle init script (keep going on test failures) | — |

---

## 8. Next — Week 2

| Step | Deliverable | Exit check |
|---|---|---|
| 2.1 | Move `src/graphs/` to `tree-sitter-language-pack`; parse Java | Legacy graph tests run again |
| 2.2 | Java Code-KG: classes, methods, calls, overrides, test → method links | Graph built for every train project at `before` |
| 2.3 | Impact sets for Extract / Move / Inline | Match the developers' real patches on train projects |
| 2.4 | Targeted-test selector (fast training reward; covers guava) | Selected tests catch broken patches within seconds to a minute |

---

## 9. Reproduce

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[dev]"
python scripts/download_swe_refactor.py
python -m src.data.swe_refactor                  # stats + split file
colima start --cpu 4 --memory 8 --disk 100
python -m src.harness.build --smoke --state after
python -m src.harness.build --smoke --state before
python -m src.harness.report --errors
```
