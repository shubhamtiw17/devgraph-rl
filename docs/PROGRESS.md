# GRAFT — Research Progress Log

**GRAFT**: Graph-verified Reinforcement learning for Agentic reFacToring
**Research area:** Multi-Agent Reinforcement Learning & Verifiable Code Synthesis
**Branch:** `research-v2` · **Last updated:** 2026-12-21

This log records what was built, what was found, and every decision that affects the
experiments, so results can be reproduced and defended in the paper. The research plan
(research questions, method M1–M6, baselines, timeline) lives in the plan document
"GRAFT — Research Plan v2".

---

## Status at a glance

| Item | Status |
|---|---|
| Week 1 — benchmark + build harness | ✅ Done |
| Week 2 — Java parser, Code-KG, impact sets, targeted test rewards | ✅ Done |
| Week 3a — verification stack + free public demo | ✅ Done |
| Week 3b — warm sandboxes, prompted agents, baselines B1 / B2 / B2-gated, deps/import checks | ✅ Done |
| Week 4 — sub-goal reward, RFT warm start, GRPO rounds 3–5, GCCA implemented | ✅ Done (GCCA training: week 5) |
| Projects building at `before` and `after` | **17 / 17** |
| Tests run per state | ~63,000 |
| Known failing tests at the reference | 3 (junit5), identical at both states |
| Refactored method found in the Code-KG | 100% |
| Test recall on JaCoCo-covered methods | 93.0% |
| Impact sets: core recall / unambiguous call-site recall | 100% / 100% |
| Targeted reward: mutant kill rate / speed-up / coverage | 82% / 5.8× median / 22 of 22 tasks |
| Verification stack: developer patches pass / incomplete patches caught | 100% / 93.8% (32 train tasks) |
| Commits with files outside the impact set (tangled) | 28 / 32 (88%) |
| Test pass rate on 50 train tasks: B1 / B2 / B2-gated | 22% / 26% / 28% (non-pmd: 28% / 31% / 33%) |
| Verifier on the held-out test split: developer patches pass / incomplete caught | 100% / 98.9% (89 tasks) |
| Held-out pass@1 (50 eval tasks, G = 8): base / RFT / GRPO r5 | 26.5% / 30.8% / **33.2%** |
| Learning signal, round 3: GRPO groups / + GCCA-only groups | 19 / +12 of 64 |
| Public demo | Hugging Face Space `graft-demo` (static, 30 tasks) |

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

## 6. Week 2 — Code knowledge graph and fast rewards (2026-12-09 → 12-21)

### 6.1 Java parser — `src/kg/java_parser.py` (step 2.1)
tree-sitter (`tree-sitter-language-pack`) parses each `.java` file into package, imports,
types (incl. nested, enums, records), methods with parameter types/names, return type,
annotations, line spans, local-variable types and every call (with chained receivers and
method references). Method ids use SWE-Refactor's format `pkg.Class#method`.

| Exit check (`python -m src.kg.check_parser`) | Result |
|---|---|
| Files parsed | 1,099 in 2.5 s (2.2 ms/file), 48,242 methods, 0 syntax errors |
| Refactored method / class found in its file | **100% / 100%** of 1,085 scored instances |
| Not scored | 14 Move And Inline: the instance holds the *caller's* file; the method lives elsewhere (found via the KG) |

The legacy `src/graphs/` (abandoned `tree-sitter-languages`) was removed.

### 6.2 Code-KG — `src/kg/graph.py` (step 2.2)
One `networkx` graph per repository snapshot, cached in `data/kg/<project>/<commit>.pkl.gz`.

| Nodes | Edges |
|---|---|
| `type:<fqn>`, `method:<signature>` (file, lines, is_test) | contains, nests, extends, implements, overrides, calls (`exact` / `name`), tests |

Call resolution: this/super/outer classes, parameters, locals, fields, `var` (from the
initialiser), chained calls (return types), static imports, method references, implicit
constructors. Receivers typed **outside the repo** (`Date d; d.getTime()`) are marked
external and never name-matched (this fixed false test links found in step 2.4).
Test links follow `overrides` (dynamic dispatch), up to 6 hops, nearest first, with a
naming-convention fallback (`Foo`→`FooTest`/`FooTests`/`FooIT`/`FooTestCase`, or a name stem
in the same package).

| Exit check (`python -m src.kg.check_kg --per-project 5`) | Result |
|---|---|
| Refactored method is a node (incl. Move And Inline) | **100%** |
| Mean call resolution (in-repo calls) | 70.0% (measured before the external-receiver fix; to re-measure) |
| **Test recall on JaCoCo-covered methods** | **93.0%** (40/43) |

Improvement history: resolution 62.6% → 70.0%; test recall 29.4% (any) → 93.0% (covered).

### 6.3 Impact sets — `src/kg/impact.py` (step 2.3)
From the task description (source/target class, inline target, new name) and the KG, each
location that must change is predicted with a role: `source`, `caller`, `override`,
`target-caller`, plus the target file.

| Type | Predicted impact |
|---|---|
| Extract Method | source method |
| Inline / Move And Inline | source + all callers (+ inline target) |
| Move / Move And Rename | source + callers + overriding methods + target class file |
| Extract And Move | source + target class file |

Ground truth (`src/kg/check_impact.py`, train split only): `diffLocations` files (core) and
`git diff before..after` lines that call the method (text match, independent of the KG),
excluding declarations and comments.

| Exit check | Result |
|---|---|
| Core recall | **100%** (51/51) |
| Call-site recall, unambiguous names (gate) | **100%** (12/12) — small n |
| Call-site recall, all text matches (lower bound) | 60.5% (26/43); all misses are same-name methods in other classes |
| Caller precision | 60.4% (29/48) — developers often leave some callers unchanged |

### 6.4 Targeted test rewards — `src/kg/test_select.py`, `src/harness/targeted.py` (step 2.4)
For a change to method *m*: select the nearest *k*=20 tests (exact links → naming
convention → name-only links), find each test's module, run only those tests:
Maven `mvn [-f <reactor>/pom.xml] -pl <modules> -am test -Dtest=A#m1+m2` (style/doc plugins
skipped), Gradle `./gradlew -p <module> test --tests A.m1` (style tasks disabled by
`targeted-skips.gradle`). If no test reaches *m*, or the selected tests do not run:
**compile-only** fallback (`test-compile` / `testClasses`).

Exit check (`python -m src.harness.check_targeted`): break the method (body → `throw`,
all overloads), run the selected tests on baseline and mutant; killed = a test passes on the
baseline and fails on the mutant.

| Metric | Result |
|---|---|
| Kill rate on covered methods | **82%** (14/17): 12/15 in the full run + 2/2 in the hibernate-orm rerun |
| Targeted run time | median 16 s, max 52 s (hibernate-orm ~5.5 min) |
| Speed-up vs. full build | **5.8×** median (hibernate-orm 2.9×) |
| Reward available | **22/22** tasks: tests 17, compile-only 5 |

### 6.5 Issues found and fixed in week 2

| Symptom | Root cause | Fix |
|---|---|---|
| `public` not in modifiers | Grammar exposes keyword tokens differently | Read modifiers from node text |
| 29% of methods had linked tests | Interface dispatch, deep call chains, naming variants | Follow overrides, 6 hops, convention fallback |
| Call-site recall looked like 50% | Text match counted declarations and same-name methods | Exclude declarations/comments; gate on unambiguous names |
| Mutant survived 20 "direct" tests | `date.getTime()` (JDK) name-matched to `StopWatch#getTime` | External receivers never name-matched; exact links first |
| Mutant survived (overloads) | Only one overload was broken | Break every overload |
| hibernate-orm targeted run failed | Gradle project names ≠ folder names; `-x` on missing tasks | `./gradlew -p <folder>`; init script disables tasks only if present |
| guava targeted run failed | Tests in a separate Maven build (`android/pom.xml`) | Detect the reactor that lists the module (`-f`) |

### 6.6 Known limitations (for the paper)
- Visitor/double dispatch (pmd `accept`/`visit`) is not traced statically.
- Same-name methods across a hierarchy make text-based impact ground truth ambiguous.
- 3/17 mutants survive: selected tests reach the method's class but not the changed path.
- Sample sizes are small (n = 15–85 per check); larger runs are planned before the paper.
- hibernate-orm targeted runs (~5.5 min) are too slow for RL rollouts → warm worktrees.

---

## 7. Week 3a — Verification stack and public demo (2026-12-21 → 12-22)

### 7.1 Verification stack (M4) — `src/verify/` (step 3.1)
One call, `verify(inst, kg, worktree, patch)`, runs the checks in order and stops at the first failure:

| Check | What it tests |
|---|---|
| apply | Patch applies inside the repo (no paths outside it) |
| parse | Every changed Java file parses |
| ast | Per-type rules: Extract (new method exists and is called), Move (gone from source, present in target), Inline (removed overload gone, target no longer calls it) |
| kg | No dangling calls: callers with an exact edge to the old method still call it the old way |
| tests | Targeted tests against a cached baseline (full build kept for final evaluation) |

Exit check `python -m src.verify.check_stack` (static checks, 32 train tasks):

| Metric | Result | Target |
|---|---|---|
| Developer patches pass | 100% (32/32) | ≥ 90% |
| Incomplete patches caught (one required file dropped) | 93.8% (30/32) | ≥ 90% |
| Commits with files outside the impact set | 28/32, median 3 extra files | (finding) |

**Finding for the paper:** 88% of developer commits are tangled, so exact-diff matching would punish correct refactorings. This supports verifying behaviour (AST + graph + tests) instead of matching the reference diff.

### 7.2 Issues found and fixed in week 3

| Issue | Fix |
|---|---|
| False kg failures when a method moves into the receiver's own type (guava) | Accept unchanged calls whose receiver type is the target class |
| Same-name methods linked by name only (javaparser) | kg check counts exact call edges only |
| Negative test dropped files unrelated to the refactoring | Drop a predicted caller file the developer changed, else the source file |
| guava keeps duplicate source trees (`android/`, `guava/`) with identical classes | Check the copy nearest the task's source file, chosen by top-level class |
| Inline into a same-name overload flagged as leftover call (pmd) | Only calls matching the removed overload's argument count count |
| Impact set took every overload as the source | Narrow overloads by the description's parameter types |
| Callers in other packages listed for a package-private method | Respect Java visibility (package-private: same package; private: same file) |

### 7.3 Known limitations (week 3)
- Callers reached only through override dispatch are skipped by the static kg check (hibernate `EntityInitializer`); the test tier is responsible for these.
- A tangled commit can change a same-name call in a predicted caller file (javaparser `MethodCallExprContext`); dropping it is then harmless and counts as a miss.

### 7.4 Public demo (steps 3.2–3.4)
- `scripts/export_demo.py` exports 30 train tasks (5 per type, 11 projects, 255 KB) as one JSON per task: graph excerpt, impact set, selected tests, both verification reports, source diff.
- `demo/index.html`: a single static page, no build step; `demo/README.md` configures the Hugging Face Space (`sdk: static`).
- Deployed for free on Hugging Face Spaces (`graft-demo`). Only train tasks are shown; the test split stays unseen.

---

## 8. Week 3b — Warm sandboxes, prompted agents, first baselines (2026-12-22 → 12-26)

### 8.1 Warm sandboxes (step 3.5) — `src/harness/warm.py`
One worktree + long-lived container per (project, commit); reset with `git checkout -- . &&
git clean -fd` inside the container; Gradle `--daemon`, Maven `-o` after the first run.

| Check (`check_warm`, one train task per project) | Result |
|---|---|
| Results identical to the cold path | 10 / 10 |
| Clean tree after reset | 10 / 10 |
| Median warm reward (10 projects) | 24 s (cold ≈ 31 s) |
| hibernate-orm | warm daemon recompiled hibernate-core in 20+ min after a one-line change; stays on the cold path (~5 min) |

### 8.2 Prompted agents (step 3.6) — `src/agents/`
* `prompts.py`: Code-KG context (source method, callers with call sites, target-class members
  and its last 12 lines verbatim); Planner (JSON plan), Editor and Verifier (SEARCH/REPLACE
  blocks), Single (B1). Blocks instead of whole files: target classes run to thousands of lines.
* `pipeline.py`: resumable `TaskState` (JSON); static checks after every edit; modes
  `single` (B1), `multi` (B2), `gated` (B2-gated: a Verifier ACCEPT is overridden while the
  checks fail); at most 2 Verifier rounds.
* `batch.py`: round-based export / import between the Mac and Kaggle (D13); `rescore`
  re-applies stored answers after a parser fix without new model calls.
* `scripts/generate_vllm.py`: vLLM on Kaggle 2×T4 (float16, tensor parallel 2), several
  batches per model load (`--many`).
* Model: Qwen/Qwen3-4B-Instruct-2507, temperature 0.2, max 4096 new tokens.

Pilot findings that changed the prompts or parser (all on train tasks):

| Pilot finding | Fix |
|---|---|
| 4 / 10 edits failed with SEARCH text not found in the target file: the model never saw its code | show the last 12 lines of the target class verbatim; SEARCH only from shown code |
| 7 / 12 answers parsed as "no edit blocks": the model omits the path after SEARCH | path optional; resolve by content among the shown files; package-style paths mapped to files |
| code written on the SEARCH line was read as a path | a SEARCH line that is not a path is search text |

### 8.3 Baselines on 50 train tasks (step 3.7) — static checks
Same 50 tasks for every system (round-robin over types and projects).

| Refactoring type | n | B1 single | B2 multi | B2-gated |
|---|---|---|---|---|
| Extract Method | 9 | 7 | 9 | 9 |
| Extract And Move Method | 9 | 2 | 3 | 4 |
| Inline Method | 9 | 2 | 0 | 1 |
| Move And Inline Method | 7 | 1 | 4 | 4 |
| Move And Rename Method | 8 | 1 | 1 | 1 |
| Move Method | 8 | 1 | 6 | 6 |
| **All** | **50** | **14 (28%)** | **23 (46%)** | **25 (50%)** |

Findings:
1. Graph-informed multi-agent prompting gains +18 points over a single agent, mostly on Move
   (1 → 6) and Move And Inline (1 → 4).
2. The prompted Verifier rubber-stamps: in B2, 25 of 27 patches failing the static checks were
   answered with ACCEPT.
3. Forcing the Verifier (B2-gated) rescues only 2 of 27: the graph feedback is right, but the
   untrained 4B model rarely turns it into a working fix — the motivation for RL training.
4. Inline Method and Move And Rename Method stay at ≤ 1 / 9 in every system.
5. Caveat: n = 50 gives a ±13-point 95% interval; B1 vs B2 is a large gap, B2 vs B2-gated is not
   significant at this size. Final numbers come from the 348 test tasks.

### 8.4 Test tier on statically passing patches (step 3.7b)
`python -m src.agents.test_tier` runs the targeted tests (or a compile, when no test reaches the
method) on every statically passing patch. A control (`--control`) runs the unpatched `before`
state and the full developer patch on the same tasks.

| Control result | Tasks | Meaning |
|---|---|---|
| checkstyle, javaparser | 4 | `before` and developer patch pass: the agent failures are real |
| pmd | 5 of 6 | even `before` fails the targeted build (pmd-test misses jaxen in partial builds; pmd-apex needs a snapshot dependency no longer served) |

Results on the 36 non-pmd tasks (D20):

| | B1 single | B2 multi | B2-gated |
|---|---|---|---|
| Static pass | 12 (33%) | 15 (42%) | 17 (47%) |
| Tests / compile pass | 10 (28%) | 11 (31%) | 12 (33%) |

Finding: static checks overstate success for moves. Every non-pmd Move Method that passed the
static checks failed to compile: the moved body still used helpers or fields of the old class.
The graph check only looked at calls TO the moved method. Fix: `check_deps` and
`check_imports` (8.5).

### 8.5 Dependency and import checks — `src/verify/stack.py`
Driven by the compiler errors of the failing moves (an old-class helper still called; a caller
writing `CheckUtil.x()` without `import ...CheckUtil`; a moved body using `FullIdent` unimported):

| Check | Rule | Leniency (each added after a false alarm on a developer patch) |
|---|---|---|
| `deps` | For methods that arrive in the target (Move, Move And Rename, Extract And Move): unqualified calls must reach a method of the target, an enclosing class, an in-repo supertype or `Object`; bare names of source-class fields must be target fields, parameters or locals | skipped when the target or an enclosing class extends a class outside the repository (guava: JUnit `TestCase`); enum built-ins (`name()`); static imports |
| `imports` | In every patched file, repository class names that are new in the file must be declared, in the same package, or imported | ignores import lines, `java.lang` names, qualified names (`Map.Entry`), all-caps names (type parameters), names also used by a nested type, names a foreign wildcard or a same-name import could supply |

Exit check after both: developer patches 100% (32/32), incomplete patches caught 93.8%.

### 8.6 Final baseline table (50 train tasks, Qwen3-4B, temperature 0.2)
Static = parse + AST + graph + deps + imports. Tests = targeted tests, or a compile when no test
reaches the method, on the statically passing patches.

All 50 tasks:

| | B1 single | B2 multi | B2-gated |
|---|---|---|---|
| Static pass | 13 (26%) | 19 (38%) | 21 (42%) |
| Tests / compile pass | 11 (22%) | 13 (26%) | 14 (28%) |

36 non-pmd tasks (D20; pmd targeted builds fail even unpatched):

| | B1 single | B2 multi | B2-gated |
|---|---|---|---|
| Static pass | 11 (31%) | 12 (33%) | 14 (39%) |
| Tests / compile pass | 10 (28%) | 11 (31%) | 12 (33%) |
| Static pass but tests fail | 1 | 1 | 2 |

Per type (B2, all tasks): Extract Method 8/9, Extract And Move 3/9, Move And Inline 2/7,
Inline 0/9, Move And Rename 0/8, Move Method 0/8 pass the tests.

Conclusions:
1. With the stricter checks the static score is a reliable proxy for the test tier outside pmd
   (1–2 disagreements per run, all compile errors in javaparser moves: an `@Override` that no
   longer overrides, an undefined variable). It is a usable compile-free RL reward.
2. Graph-informed multi-agent prompting gives a small gain over a single agent (+1 to +2 tasks
   on tests, not significant at n = 36); its large static gain came mostly from moves that did
   not compile.
3. Prompted 4B agents solve within-file refactorings (Extract) and fail cross-class ones
   (Move, Inline, Move And Rename: 0 test passes). The Verifier rubber-stamps (25 of 27 failing
   B2 patches ACCEPTed) and, when forced, rarely repairs (2 of 27). Training is needed: week 4.

---

## 8a. Week 4 — Held-out check, warm starts, GRPO and GCCA (2026-12-27 → 12-30)

### 8a.1 Verifier on the held-out test split (step 4.0)
89 test instances (1 git error). Developer patches pass 100% (89/89); incomplete patches are
caught 98.9%. Measured once, no rule changed afterwards (D21).

### 8a.2 Single-agent GRPO, binary reward (steps 4.1–4.2)
`src/rl/rollouts.py` exports a round (64 train tasks, 75% cross-class, ≤25% per project; the 50
baseline tasks are excluded as the evaluation set); Kaggle samples G = 8 at temperature 0.8;
`src/rl/score.py` scores on the Mac. Round 1 (Qwen3-4B base): pass@1 15.2%, but only **4/64
groups with reward spread**. Diagnosis: (a) a context bug, the code graph merges duplicate trees
(guava `android/` vs main), so agents were shown the wrong copy, fixed in `build_context`
(anchor remap); (b) a genuine failure, the untrained model treats **Move as Copy** (adds the method
to the target, never removes it from the source).

### 8a.3 Graph sub-goal reward (D22, part C)
Reward = 1.0 for a full pass, else 0.2 × (sub-goals met / sub-goals), sub-goals from the graph:
removed from source, present in target, callers updated, dependencies, imports (move types);
new method exists, source calls it (extract types); no call left in target (inline types).
Same round 1 samples: groups with spread **4 → 18 / 64**. Guava moves score 0.16 = 4/5 sub-goals:
everything except "removed from source", confirming Move-as-Copy at scale.

### 8a.4 Warm start: developer-patch SFT collapses, RFT works (D23)
| Warm start | Data | pass@1 on round-1 tasks | Note |
|---|---|---|---|
| none (base) | – | 15.2% | |
| SFT run 1 | 269 developer / minimal patches | 1.0% | val loss 0.72 → 0.30; 414/512 answers had SEARCH text found nowhere |
| SFT run 2 | 134, all SEARCH lines visible in the prompt | 2.3% | answers collapsed into empty blocks with repeated markers |
| **RFT** | 95 of the base model's own answers that pass every check | see 8a.5 | val loss 0.030 → 0.008 |

Teacher-forced validation loss did not detect the collapse; only scored generation did. Targets
written in a foreign style (developer diffs; minimal patches built by `src/rl/minimal.py`) broke
the base model's edit format; the model's own verified answers did not.

### 8a.5 Held-out evaluation: 50 baseline tasks, G = 8, temperature 0.8, sub-goal scorer
| Type | Tasks | Base (r900) | RFT (r901) | **GRPO r5 (r902)** |
|---|---|---|---|---|
| Extract Method | 9 | 84.7% | 94.4% | **98.6%** |
| Extract And Move Method | 9 | 18.1% | 22.2% | **31.9%** |
| Inline Method | 9 | 22.2% | 31.9% | 31.9% |
| Move And Inline Method | 7 | 14.3% | 14.3% | 14.3% |
| Move And Rename Method | 8 | 12.5% | 12.5% | 12.5% |
| Move Method | 8 | 0% | 0% | 0% |
| **All, pass@1** | 50 | **26.5%** | **30.8%** | **33.2%** |
| pass@8 | | 14/50 | 17/50 | 17/50 |

Base → GRPO r5 per task: 5 better, 0 worse (two-sided sign test p ≈ 0.06; not yet significant at
n = 50). Move and Move And Rename do not improve: Move sub-goals "imports" 37%, "callers updated"
61%; Move And Rename "present in target" 20%.

GRPO rounds 3–5 (`scripts/grpo_step.py`, from the RFT adapter, sub-goal reward): samples used
140 / 161 / 192, clip fraction ≤ 0.4%, KL per token 0.11 / 0.015 / 0.10 (round 3's value is one
outlier batch), `apply` + `blocks` failures stable at ~20% of samples (no format drift).

### 8a.6 GCCA: graph-counterfactual credit, first measurement (no training yet)
`src/rl/gcca.py`: credit for edit block i = R(answer) − R(answer without block i), with the same
graph-verified reward; the counterfactual is one static check on the Mac, no extra rollouts.
Rescoring round 3 (RFT samples):

| Learning signal | Groups of 64 |
|---|---|
| GRPO: groups with reward spread | 19 |
| additional groups only GCCA can learn from (uniform reward, blocks differ) | **+12** |
| total with GCCA | **31 (+63%)** |

140/512 samples carry block-level credit.

### 8a.7 Issues found and fixed in week 4
- Duplicate source trees in the graph (guava `android/`): agent context showed the wrong copy.
- Developer patches of multi-refactoring commits (one guava commit moved 7 methods): the same
  answer for several tasks; skipped as "same answer as another task".
- Kaggle library drift: `warmup_ratio` removed (transformers 5), DataParallel refused by
  SFTTrainer (one GPU pinned), fp32 logits OOM at 4,096 tokens (max length 3,072), old torchao
  breaks peft (uninstalled), `apply_chat_template(tokenize=True)` returns a BatchEncoding
  (the "dropped as too long" count was wrong in the SFT runs; the training itself was correct).
- Operational: a re-used rewards file updated the same data twice (KL 0.11 → 0.98; discarded and
  redone); a terminated session lost an adapter (recreated from the same inputs, same loss).
  Long Kaggle updates now run with Save & Run All; notebook cells assert the right files first.

---

## 9. Decisions that affect the experiments

| # | Decision | Reason |
|---|---|---|
| D1 | Only published benchmarks with a released, project-disjoint split | Standard and reproducible evaluation |
| D2 | Split chosen by exhaustive search with rules fixed in advance | Removes train/test task-mix shift; defensible in review |
| D3 | Method-level refactoring operators only | Matches the six types in SWE-Refactor |
| D4 | Pass = compiles + no new failing tests vs. the reference | Large suites contain unrelated known failures |
| D5 | Every command change and test exclusion is logged and applied to all systems | No method gains from harness differences |
| D6 | Exclude shardingsphere-elasticjob | Unbuildable dependencies; 3 train instances |
| D7 | **Two-tier verification**: fast targeted checks for training rewards, full build for final evaluation | Full builds take 0.2–16 min, too slow for RL rollouts |
| D8 | Test selection uses exact call links first; name-only links only as a last resort | Name-only links can point at the wrong method (JDK collisions) |
| D9 | Training reward tiers: targeted tests where available, otherwise compile-only; tier reported per task | 22/22 tasks get a reward; weaker tier is explicit |
| D10 | Planner reward weights recall over precision (F2) | A missed location breaks the build; an extra one only costs a look |
| D11 | Impact call-site recall is gated on unambiguous names; the all-match number is reported as a lower bound | Text ground truth cannot tell same-name methods apart |
| D12 | All tuning of KG/impact/test selection uses the train split only | Keeps the test split untouched for evaluation |
| D13 | Round-based RL: the Mac is the environment and reward server; Kaggle/Colab notebooks run generation and training in batches | Free GPUs have no Docker, so rewards cannot run there |
| D14 | Verification judges behaviour (AST + graph + tests), never similarity to the developer diff | 88% of developer commits are tangled |
| D15 | The public demo shows train tasks only, with precomputed results | Keeps the test split unseen; free static hosting |
| D16 | hibernate-orm rewards use the cold path; fewer RL rollouts there | Warm daemon recompile took 20+ min |
| D17 | Warm sandboxes for the other train projects; tests run only after the static checks pass; up to 3 sandboxes in parallel | Same results as cold, median 24 s; keeps the reward budget workable |
| D18 | Agents edit with SEARCH/REPLACE blocks, applied by us into whole-file patches | Fits 4–8B context limits; verification stack unchanged |
| D20 | pmd tasks are scored on static checks only; test-tier numbers exclude pmd | Targeted builds of pmd fail even unpatched at these commits (partial-build dependency gap, dead snapshot repository); pmd is a train project, the test split is unaffected |
| D19 | Baselines: B1 single agent, B2 multi-agent, B2-gated (checks override a false ACCEPT); same tasks, model, temperature | Separates the value of agent roles, graph gating, and later RL |
| D21 | Held-out verifier precision measured once on the test split (100% developer patches, 98.9% incomplete caught); no rule changes afterwards | Keeps the test split honest |
| D22 | RL reward = 1.0 for a full static pass, else 0.2 × graph sub-goals met; a full pass always dominates | Binary reward left 4/64 groups with signal; partial credit is bounded so it cannot be gamed into a win |
| D23 | Warm start by RFT (the model's own verified answers), not by developer-patch SFT; developer-patch SFT reported as baseline B4 (negative) | SFT collapsed the edit format twice; RFT generalised (+4.3 points held-out) |
| D24 | Evaluation = the 50 baseline tasks (never trained on), G = 8, temperature 0.8, sub-goal scorer; pass@1 and pass@8 | Same tasks and scorer for every model; generalisation, not memory |
| D25 | GRPO and GCCA runs are matched: same RFT start, same round prompts, same number of rounds, same hyper-parameters | The only difference is credit assignment |
| D26 | GCCA counterfactual = leave-one-block-out under the same verifier reward; λ = 0.5, scale floor 0.05; single-block answers get no block credit | No extra rollouts; bounded advantages in groups without spread |

---

## 10. Code added

| Path | Purpose | Tests |
|---|---|---|
| `scripts/download_swe_refactor.py` | Zenodo download + checksums + manifest | — |
| `src/data/swe_refactor.py` | Loader, repo URLs, frozen split, exclusions, stats | `tests/test_swe_refactor.py` |
| `src/data/split_search.py` | Exhaustive balanced split search | `tests/test_split_search.py` |
| `src/harness/build.py` | Docker build harness, command fixes, exclusions | `tests/test_harness.py` |
| `src/harness/junit_xml.py` | JUnit XML → per-test outcomes | `tests/test_junit_xml.py` |
| `src/harness/report.py` | Status table and error excerpts | `tests/test_harness.py` |
| `src/harness/resources/ignore-test-failures.gradle` | Gradle init script (keep going on test failures; filters may match nothing) | — |
| `src/kg/java_parser.py`, `src/kg/check_parser.py` | Java parsing, exit check 2.1 | `tests/test_java_parser.py` |
| `src/kg/graph.py`, `src/kg/check_kg.py` | Code-KG, exit check 2.2 | `tests/test_kg_graph.py` |
| `src/kg/impact.py`, `src/kg/git_diff.py`, `src/kg/check_impact.py` | Impact sets, diff ground truth, exit check 2.3 | `tests/test_impact.py`, `tests/test_impact_kg.py` |
| `src/kg/test_select.py`, `src/harness/targeted.py`, `src/harness/mutate.py`, `src/harness/check_targeted.py` | Test selection, targeted runs, mutation, exit check 2.4 | `tests/test_targeted.py`, `tests/test_targeted_kg.py` |
| `src/harness/resources/targeted-skips.gradle` | Disables style/doc tasks in targeted Gradle runs | — |
| `src/verify/patch.py` | Patch model, safe apply, developer patch from git | `tests/test_verify_patch.py` |
| `src/verify/stack.py`, `src/verify/check_stack.py` | Verification stack, exit check 3.1 | `tests/test_verify_stack.py` |
| `scripts/export_demo.py` | Precomputed demo data | — |
| `demo/index.html`, `demo/README.md` | Static demo page and Space config | — |
| `src/harness/warm.py`, `src/harness/check_warm.py` | Warm sandboxes and their exit check | `tests/test_warm.py` |
| `src/agents/prompts.py`, `pipeline.py`, `batch.py`, `test_tier.py` | Prompted agents, batch rounds, test tier | `tests/test_agents_*.py` |
| `scripts/generate_vllm.py` | Generation on Kaggle/Colab (`--n`, `--lora`) | — |
| `src/rl/rollouts.py`, `src/rl/eval_prompts.py` | Round and evaluation prompt export | — |
| `src/rl/score.py` | Mac scorer: binary / sub-goal reward, group advantages, `--gcca` | `tests/test_rl_score.py` |
| `src/rl/gcca.py` | Graph-counterfactual block credit | `tests/test_rl_gcca.py` |
| `src/rl/sft_data.py`, `src/rl/minimal.py`, `src/rl/sft_pack.py` | Developer / minimal-patch SFT data (baseline B4) | `tests/test_rl_sft_data.py`, `tests/test_rl_minimal.py` |
| `src/rl/rft_pack.py` | RFT data from verified own answers | `tests/test_rl_rft_pack.py` |
| `scripts/sft_lora.py`, `scripts/grpo_step.py` | Kaggle LoRA SFT/RFT; offline GRPO / GCCA update | `tests/test_rl_gcca.py` (token advantages) |
| `kaggle/graft_eval_base_vs_rft.ipynb` | Kaggle evaluation notebook with file checks | — |

---

## 11. Next — Week 5 (after the Kaggle GPU quota resets)

| Step | Deliverable | Exit check |
|---|---|---|
| 5.1 | GCCA round 3: update from the RFT adapter with `data/rl/round_003/rewards_gcca.jsonl` (same samples as GRPO r3) | `step_stats.json` shows `"mode": "gcca"` |
| 5.2 | GCCA rounds 4–5 on the same prompts as GRPO r4–r5 (folders `round_014`, `round_015`) | Format stable (`apply` + `blocks` ≤ 25%) |
| 5.3 | Held-out eval of GCCA r5 (round 903) | Compare with GRPO r5 = 33.2% (per-task sign test) |
| 5.4 | If useful: rounds 6–8 for both runs; Move-specific analysis (imports, callers) | Eval after round 8 |
| 5.5 | Re-measure Code-KG resolution (old step 3.8) | Updated number in §6.2 |

Weekly GPU budget: ~1.5 h per round (generation + update), ~15 min per evaluation; Kaggle gives 30 h.

---

## 12. Reproduce

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[dev]"
python scripts/download_swe_refactor.py
python -m src.data.swe_refactor                  # stats + split file
colima start --cpu 4 --memory 8 --disk 100
python -m src.harness.build --smoke --state after
python -m src.harness.build --smoke --state before
python -m src.harness.report --errors
python -m src.kg.check_parser
python -m src.kg.check_kg --per-project 5
python -m src.kg.check_impact
python -m src.harness.check_targeted
# week 4 (one RL round; GPU steps on Kaggle, see §8a)
python -m src.rl.rollouts --round R --tasks 64
python -m src.rl.score --round R --rollouts rollouts_R.jsonl --reward subgoal [--gcca]
python -m src.rl.rft_pack --rounds 1 2
python -m src.rl.eval_prompts --round 900
```
