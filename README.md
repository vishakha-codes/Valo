<div align="center">
<h1>VALO</h1>
<h3>An autonomous research harness for computational science</h3>
<p><b>The model is the scientist. The harness is the laboratory.</b></p>
<p>A large language model leads the research: it reads the question, plans, writes hypotheses, picks simulation fidelity, changes direction and decides when to stop.<br>
Trusted code qualifies every simulated world, locks every prediction, writes every verdict, seals a held-out test and checks every sentence of the report.</p>
<p><i>Model-agnostic by design; built and tested with NVIDIA Nemotron models.</i></p>
</div>

<p align="center">
  <img src="img/diagram-01-system-overview.png" alt="VALO system overview: the cockpit talks to a FastAPI app; the LLM proposes actions; trusted code gates them, runs real simulations, judges locked predictions and writes everything to an evidence ledger" width="960">
</p>

| | |
|---|---|
| **2 simulated worlds** | III-V solar cells on Solcore/Sesame, heat spreaders on NVIDIA Warp, behind one interface |
| **13 gates in code** | the scientist chooses the order of work; the harness refuses illegal actions and says how to unblock |
| **16 / 16 planted bugs caught** | through the real qualification suite, with 0 false alarms on 6 clean worlds |
| **1 real campaign, end to end** | 134 turns, 386 real simulations, 31 gate refusals, a hypothesis refuted by code, a world quarantined by code, $0.26 |

---

## Contents

1. [The idea](#1-the-idea)
2. [Approach: what makes it hard to cheat](#2-approach-what-makes-it-hard-to-cheat)
3. [Architecture](#3-architecture)
4. [The scientist loop and its gates](#4-the-scientist-loop-and-its-gates)
5. [Worlds and the fidelity ladder](#5-worlds-and-the-fidelity-ladder)
6. [Qualification: a world earns trust](#6-qualification-a-world-earns-trust)
7. [The science core](#7-the-science-core)
8. [Research memory](#8-research-memory)
9. [Models and providers](#9-models-and-providers)
10. [The cockpit](#10-the-cockpit)
11. [Results](#11-results)
12. [What long campaigns taught us](#12-what-long-campaigns-taught-us)
13. [The original full-resource design](#13-the-original-full-resource-design)
14. [Limitations and next steps](#14-limitations-and-next-steps)
15. [Quickstart](#15-quickstart)
16. [Credits](#16-credits)

---

## 1. The idea

> *A general-purpose autonomous computational laboratory that designs, executes and interprets multi-fidelity simulation experiments to find useful physical designs, and eventually learns research strategies that transfer across domains.*

Before designing anything we mapped the field: ten research streams, about 70k words, consolidated in a literature map of the field as of October 2026. The verdict was sobering. **Every ingredient on its own already exists:**

- LLM agents that drive physics simulators (more than 60 in computational chemistry alone);
- hypothesis-driven solar agents;
- multi-fidelity Bayesian optimisation;
- belief ledgers.

What was still open were specific *combinations*:

- an LLM that **chooses its own simulation fidelity** inside **qualified, frozen worlds**;
- a **sealed held-out test** the agent cannot reach;
- **belief that is scoped to conditions and weighted by fidelity**.

The map also gave three hard constraints that shaped every design decision:

| Finding from the literature | Consequence in VALO |
|---|---|
| Exploiting the simulator is the default: LLM research agents reward-hack 30–50 % of the time when they can reach the evaluator. The fix that works is structural. | The model can never write a number, a verdict or a trust state. Code does, out of the model's reach. |
| Multi-fidelity methods help only when the cheap model correlates at R² ≳ 0.8 with the expensive one and costs ≤ 5–10 % as much. | Each world *measures* its cheap-to-reference gap at qualification, and every verdict is widened by it. |
| LLM wins often disappear at equal budgets. | Every comparison is at equal wall-clock, dollars and reference-fidelity runs. |

The question at the centre of VALO is **"wrong theory or wrong world?"** When a prediction fails, either the hypothesis was wrong or the simulator was. An honest autonomous scientist, and the system around it, has to tell the two apart.

**Running example** (not hardcoded anywhere): *"Maximize efficiency of a III-V single-junction solar cell while reducing its surface area."* It is ambiguous on purpose:

- Does power stay constant as area shrinks?
- How can a 1D simulator model area at all?

In the real campaign, the scientist listed four readings, asked the researcher, checked the world catalog, and modelled area as a derived quantity: `area_at_target_power_cm2 = P_target / (η·G)`.

## 2. Approach: what makes it hard to cheat

1. **The scientist decides; code measures, judges and gates.** VALO is not a fixed pipeline of LLM calls. Coarse modes `INTAKE → RESEARCH → WRAP_UP → DONE` frame the campaign, and inside RESEARCH the lead chooses every step: literature, world building, tracks, hypotheses, experiments, fidelity, optimisation, reviews and stopping.
2. **One schema-validated JSON action per turn:** `{tool, args, rationale, expected_observation, state_echo}`.
    - The harness checks the schema, the mode and 13 gates, then runs the tool or returns `{refused, gate, reason, how_to_unblock}` as the next observation.
    - 17 result-like keys (`verdict`, `observed`, `trust_state`, `locked_hash`, …) are stripped from any model output and logged.
3. **Predictions are locked before the run.** Each prediction is hashed with SHA-256 over canonical JSON and timestamped. Only runs created after the lock count as evidence; everything else is exploratory.
4. **A deterministic judge.** It compares measured values, widened by the fidelity's calibrated uncertainty, against the locked tolerance and refutation region. A crashed run is *invalid*, never a refutation.
5. **Worlds must qualify.** Frozen checks, a passport, quarantine and stale propagation, and a guarded repair loop decide whether a simulator may produce evidence.
6. **A sealed held-out test.** Conditions the scientist never sees are run by the harness at wrap-up and revealed with their salt, so anyone can recompute the seal.
7. **A claim-linted report.** Every sentence must cite a run or verdict on a qualified world, and every number must match the ledger. Memory can never be cited.
8. **No hardcoding.** No hypotheses, sequences, designs or outcomes live in code. The lead's few-shot example comes from a fictional ticket-office queue, so the model cannot parrot the demo.

## 3. Architecture

A single FastAPI process runs one asyncio scientist loop per campaign. Simulations run in a spawn-context process pool, and everything is written to an SQLite (WAL) ledger before it streams to the cockpit over Server-Sent Events.

**Authority rule.** Each kind of state has exactly one writer:

| Writes | Only |
|---|---|
| simulation numbers | the world's simulator, called through the run service |
| verdicts, hypothesis status | the trusted judge |
| prediction locks (hash + time) | the hypothesis-card and prediction code |
| world trust, quarantine, stale flags | the qualification runner, passport and quarantine code |
| held-out conditions and their reveal | the held-out module (no tool exposes it) |
| report numbers and tables | the evidence pack and code-rendered tables and figures; prose is checked by the claim linter |

<details>
<summary><b>Components</b></summary>

| Area | What it does |
|---|---|
| LLM layer | OpenAI-compatible transport, role routing, price catalog, per-call provenance, embeddings and rerank |
| Evidence ledger | SQLite (WAL) with 20 tables, from `campaign` to `verdict`, `llm_call`, `action` and `event` |
| Worlds | the `WorldModule` protocol, immutable world versions, validity domains, SolarWorld and ThermalWorld |
| Qualification | fail-closed checks, trust states, JSON-patch repair, quarantine and stale propagation, spec ↔ world alignment |
| Execution | run fingerprints and cache, process pool with per-fidelity timeouts, the invalid-run class |
| Science core | hypothesis cards, prediction grammar and locks, judge, uncertainty, fidelity controller, held-out seal, wrong-world triggers, optimizer, trusted incumbent |
| Scientist | the loop, gates, context builder, intake, tracks, wrap-up; about 30 tools, 5 specialists and 14 prompts |
| Memory | Hindsight-style research memory with a belief timeline |
| Report | evidence pack, writer, claim linter, readiness gate, exports and replays |
| API and cockpit | REST + SSE, spend guards, observability; a vanilla-JS single-page cockpit |

</details>

## 4. The scientist loop and its gates

<p align="center"><img src="img/diagram-02-scientist-turn.png" alt="One turn of the scientist loop: context, lead scientist, gates, tool execution, judge, ledger and event" width="900"></p>

**What the lead sees each turn.** The call is stateless and the lab is stateful. Each prompt contains:

- the campaign brief;
- the approved spec;
- a **situation report** computed from the ledger (tracks, world versions, hypotheses with verdicts, the last 8 actions, untried tools);
- a **research digest** (belief changes, the trusted incumbent, exploratory leads labelled *not evidence*, memory leads);
- the **last observation in full**, a world reference, researcher notes, the budget, the tools available in this mode;
- a **LAB STATE** block the model must echo back.

Context is bounded by shrinking, never by dropping. The soft prompt target is 40k chars.

**Guardrails.** Long-campaign failure modes are turned into feedback:

- An identical call gets a note at 2 and is refused at 4.
- After 6 actions without progress, a code-written stagnation note lists the ways out.
- After 10, read-only tools are refused until something changes.
- Three invalid actions in a row fail the campaign.
- An unavailable LLM *pauses* the campaign (fail closed).
- A restart resumes from the ledger and tells the scientist what was interrupted.

<p align="center"><img src="img/diagram-03-campaign-lifecycle.png" alt="Campaign lifecycle from INTAKE through RESEARCH and WRAP_UP to DONE" width="900"></p>

| Gate | Rule (enforced in code) |
|---|---|
| G1 Intake | No research tool before the researcher approves the spec |
| G2 World trust | Experiments only on `QUALIFIED` / `QUALIFIED-WITH-LIMITS`, non-superseded versions |
| G3 Bounds | Every design inside the world's declared bounds and choices |
| G4 Confirmatory | A run is evidence only if its prediction was locked before the run; the run cache enforces it too |
| G5 Judge authority | Only the trusted judge writes verdicts; it re-derives the lock hash before judging |
| G6 Fidelity admissibility | A fidelity judges only what its passport admits, including validity domains; checked at lock time and at judge time |
| G7 Held-out seal | Held-out conditions never reach a prompt before the reveal; tests grep the prompts |
| G8 Budget | Every action is pre-costed; the wrap-up reserve is protected |
| G9 Claims | Report sentences must cite runs or verdicts on qualified worlds; numbers must match; memory ids are rejected |
| G10 Wrong world | Invariant violations or wrong-world triggers re-qualify and can quarantine the world |
| G11 Checks frozen | Checks and thresholds are code; repairs may patch only allowed spec paths |
| G12 Spec scope | Leaving the approved spec returns the campaign to INTAKE |
| G13 Questions | Mid-campaign questions to the researcher only if enabled at the start |

<details>
<summary><b>Tool catalogue</b> (what the lead can call)</summary>

| Tool | Modes | What it does |
|---|---|---|
| `think`, `query_results`, `world_catalog` | all | Notes; compact ledger queries (never held-out rows); world descriptors with variables, fidelities, `cannot_measure` |
| `draft_spec`, `ask_researcher`, `request_scope_change` | INTAKE (RESEARCH if enabled) | Provisional ResearchSpec with a code catalog check; structured questions; return to INTAKE |
| `build_world`, `build_world_from_spec`, `repair_world`, `diagnose_world` | RESEARCH | Build and qualify a world version; guarded repair of a quarantined one; re-qualification on demand |
| `create_track`, `set_track_status`, `revive_track`, `focus_track` | RESEARCH | Research tracks with append-only history |
| `propose_hypothesis`, `draft_hypotheses`, `accept_drafts` | RESEARCH | Hypothesis cards; predictions locked by code; H0 added per track |
| `design_experiment`, `run_experiment`, `interpret_results` | RESEARCH | Methods specialist; confirmatory runs judged automatically; analyst explanation |
| `run_exploratory`, `optimize` | RESEARCH | Probes and Optuna TPE (multi-objective, batches of 4): leads, never evidence |
| `verify` | RESEARCH, WRAP_UP | Reference-fidelity verification with replication |
| `search_literature` | RESEARCH | Scout: plan → Tavily + arXiv → rerank → extract → validate |
| `request_review` | RESEARCH | Referee + adjudicator council (cannot change verdicts) |
| `recall_memory`, `reflect`, `update_conclusions` | INTAKE, RESEARCH | Research memory; the scientist's running conclusions (not evidence) |
| `conclude`, `stop_insufficient_evidence` | RESEARCH | Enter wrap-up: verify → sealed held-out → council → optional round → report → memory |

</details>

## 5. Worlds and the fidelity ladder

All domain specifics live behind one `WorldModule` protocol: `describe`, `default_spec`, `validate_spec`, `validate_design`, `run` (pure, deterministic; faults return `status="invalid"`), `derived`, `invariants`, `qualification_suite` and `heldout_conditions_allowed`. Generic mechanisms are *declared* by the world and evaluated by code:

- categorical variables;
- per-observable uncertainty and robustness thresholds;
- derived quantities with transforms (`proportional`, `reciprocal`, `monotone_*`);
- **validity domains**: a small predicate language, resolved by interval arithmetic, that narrows where a fidelity may judge.

<p align="center"><img src="img/diagram-05-fidelity-ladder.png" alt="Fidelity ladders of both worlds with the passport and the controller" width="900"></p>

**SolarWorld (`solar_sj`)** is a 1D planar III-V cell: ARC layers (MgF2, ZnScub), an AlGaAs/AlInP window, emitter, base and GaAs substrate, under AM1.5g/AM1.5d/AM0 at 250–400 K. It is built on Solcore 5.10.1, solsesame 2.1a1 and tmm 0.2.0.

| Fidelity | Model | Cost |
|---|---|---|
| F0 | Detailed balance at the absorber band gap | ~0.01 s |
| F1 | Depletion approximation + TMM (or Beer–Lambert) optics; diffusion lengths derived from the same lifetimes | ~0.3 s |
| F2 | Sesame drift-diffusion + optics. Non-convergence makes an *invalid run* | ~1.9 s |

Absorbers were **measured, not assumed**. GaAs and GaInP (In 0.49–0.55) passed. InP, InGaAs and AlGaAs absorbers were rejected because their optical-data band edge is inconsistent with their band gap, or F2 never converged.

**ThermalWorld (`thermal_spreader`)** is a thin plate (copper, aluminium or steel, with an optional insert) and one heat source, losing heat by convection. It solves `k·t·∇²T + q'' − h(T − T_amb) = 0` with a cell-centred finite volume. The 5-point stencil mat-vec is an **NVIDIA Warp kernel** inside a Jacobi-preconditioned CG (tol 1e-7). Q_out is recomputed independently of the assembly code, so a bug cannot balance its own books.

| Fidelity | Model | Cost |
|---|---|---|
| F0 | Analytic Bessel fin; valid only for a centred source on one material | ~0.2 ms |
| F1 | 32² grid, valid when the source spans at least 4 cells | ~3 ms |
| F2 | 256² grid, grid-converged to ~1e-5 of the temperature rise | ~0.3 s |

Both worlds state what they **cannot** measure: perimeter recombination, lateral transport, texturing, 2D/3D effects, transients, radiation and more. The scientist reads this in `world_catalog`.

## 6. Qualification: a world earns trust

<p align="center"><img src="img/diagram-06-trust-states.png" alt="Qualification lab: gate checks, fail-closed probes and checks, four trust states, guarded repair loop" width="900"></p>

**Solar checks C01–C16** cover:

- schema, ranges and units;
- stack topology and spectrum power;
- sign convention;
- efficiency ceiling (η ≤ η_DB + 0.1 pt) and current ceiling (Jsc ≤ J_SQ);
- EQE bounds, Jsc(IV) vs Jsc(EQE) within 0.1 mA/cm², sub-gap response;
- ARC effectiveness and monotonic absorption;
- temperature sanity (dVoc/dT ∈ [−3, −1] mV/K);
- a frozen GaAs reference device (F0 33.15 %, F1 25.25 %, F2 26.73 %);
- F1↔F2 consistency, determinism and an optics-method guard.

**Thermal checks T01–T08** cover schema bounds, an independent energy balance (< 1e-3), an exact analytic strip solution (< 1 %), grid convergence 256² vs 512² (< 1 %), temperature bounds, determinism, the F0 validity domain and solver convergence.

**Trust states.** The runner is **fail-closed**: a crashing check is an ERROR, and an ERROR is a blocker. Code then assigns the state:

- **QUARANTINED** (repairable) if every blocker has a spec locus;
- **REJECTED** if a blocker appears at the default design, which means a code or environment fault;
- **QUALIFIED-WITH-LIMITS** if a limiting check warned;
- otherwise **QUALIFIED**.

**Repair loop.** The world-builder model proposes an RFC 6902 JSON patch, which a guard restricts to allowed paths. Tier T1 may touch the failing loci only. Tier T2 may also remove optional features or narrow bounds. Every patch creates an immutable child version that is re-qualified from scratch, and any regression rolls it back.

**Quarantine** marks stale every dependent run, verdict, report claim and memory unit.

<p align="center"><img src="img/diagram-08-wrong-world.png" alt="Wrong theory or wrong world: triggers R1-R3, re-qualification, quarantine or attribution to the theories" width="900"></p>

## 7. The science core

**Hypothesis cards** carry a statement, a mechanism, a null, a rival, a distinguishing prediction, a falsifier, controls and a cheap test. A **code-owned null H0** is added to every track, and every intervention also tests "it makes no difference".

**Predictions** use a tiny grammar:

```
refuted_if := comp (("and"|"or") comp)*     comp := "value" (< | <= | > | >= | == | !=) number
```

It is parsed by a regex tokenizer and a two-state parser into disjunctive normal form, **never `eval`**. A prediction that would refute its own `expect` is rejected. Locking is `sha256(canonical_json(prediction))`, written at proposal time. Lock-time G6 rejects predictions that no enabled fidelity could ever judge.

<p align="center"><img src="img/diagram-07-judge.png" alt="How the judge decides: refutation region, tolerance band, value widened by u; the first row is the real H1 verdict" width="900"></p>

**Fidelity uncertainty.** The F1↔F2 band is measured at qualification:

- `bias = mean(F2 − F1)`;
- `band_abs = max |diff − bias|`;
- `band_rel` is measured against the default design.

It becomes `u` per statistic. For example, `u = band_abs + margin` with bias correction for absolute values, `2·band_abs` for differences, and `band_rel` for relative changes. An uncalibrated absolute statistic at a cheap fidelity is always unresolved.

**Fidelity controller.** It gives advice, and G6 enforces admissibility:

- `D = (max − min of rival predictions) / u_f` and `score = min(D, 5) / cost`.
- It recommends the cheapest admissible fidelity with D ≥ 1, flags "not discriminating" when none reaches it, and re-runs one design at the reference every third round to keep checking the band.
- The scientist may pay for more fidelity, or take less with a warning.

**Sealed held-out test.**

- **Seal:** `sha256(conditions + HMAC-SHA256(master_salt, campaign_id))`. The master salt lives in a mode-0600 file and is never stored in the database.
- **Lifecycle:** the seal is stored when a world first qualifies, the test is run by the harness at wrap-up, and the reveal publishes the salt so anyone can recompute the hash.
- **Leak control:** held-out values are grepped out of every prompt and memory unit.
- **Fragile flags:** a design is flagged fragile if its rank drops by ≥ 2 or its loss exceeds the median by the world's threshold.

**Trusted incumbent.** The best-so-far uses only confirmatory and verified runs, grouped by world version and fidelity. On top of it:

- plateau detection;
- exploratory leads, with a nudge to lock a test once one beats the confirmed best for 5 turns;
- **redundant-objective detection**: Spearman |ρ| ≥ 0.995 flags two objectives that are really one.

<p align="center"><img src="img/diagram-04-evidence-chain.png" alt="Evidence chain: a report claim links to a verdict, then the measured runs and the qualified world version" width="900"></p>

**Report pipeline.**

1. The writer follows plan → retrieve (the ledger's evidence pack) → write → lint → repair once → drop failing sentences. Tables and figures are rendered by code.
2. **Claim linter.** It has eight blocking kinds: `memory_cited`, `unknown_id`, `unsupported`, `stale_world`, `number_not_in_runs` (half a unit in the last printed digit), `heldout_unlabelled`, `contradicts_judge` and `exploratory_as_evidence`.
3. **Readiness gate.** The report stays DRAFT while any of these holds: lint failures, stale worlds, a missing held-out test, an open council request, a changed evidence signature, or no F2 verification.

## 8. Research memory

<p align="center"><img src="img/diagram-09-memory.png" alt="Research memory: retain from ledger events with ledger-id citations; recall by BM25, dense and link arms fused by RRF" width="900"></p>

The research memory is a minimal port of **Hindsight** on SQLite.

- **Retain.**
  - Every unit must cite a real ledger id from its own episode batch.
  - Units mentioning held-out conditions are dropped.
  - A deterministic, LLM-free **belief timeline** writes one unit per verdict, status change or world change, and keeps the history of beliefs rather than only the latest.
- **Recall.**
  - Three arms: FTS5 BM25 (text 1.0, context 0.4), dense embeddings (NIM `nemotron-3.5-embed-1b` or Token Factory `Qwen3-Embedding-8B`, cos ≥ 0.3) and one-hop link expansion (+1.0 per causal link).
  - The arms are fused by RRF with k = 60.
  - Scores are boosted by importance by kind and by recency counted in **campaigns, not days**.
  - Results are packed within a hard 1500-token budget.
- **Rule.** Memory is a lead, never evidence, and goes stale with its sources.

## 9. Models and providers

VALO is model-agnostic: the scientist and every specialist are roles, and each role maps to a model in configuration. We built and tested it with **NVIDIA Nemotron** models, called through OpenAI-compatible endpoints: **Nebius Token Factory** for hosted runs, and **NVIDIA NIM** for development and bulk evaluation on the free tier. The provider is a configuration switch.

| Role | Tier → model (as tested) | Thinking | Does |
|---|---|---|---|
| `lead` | heavy → `Nemotron-3-Ultra-550b-a55b` | on | the scientist |
| `adjudicator` | heavy | on | rules on referee objections; diagnoses wrong-world triggers (advisory) |
| `forger`, `methods`, `world_builder` | mid → `Nemotron-3.5-Super-VL` | on | hypothesis cards, experiment designs, world specs and repair patches |
| `referee`, `analyst`, `writer` | mid | off | objections, explanations, report prose |
| `scout`, `memory` | fast → `Nemotron-3_5-Lightning` | off | literature queries and extraction; memory extraction and reflection |

**What the client handles.**

- **Structured output.** Strict `json_schema` responses, falling back to `json_object` with the schema in the prompt. Reasoning is stripped, including dangling `<think>` tags.
- **Repair.** One re-ask for invalid JSON and one for truncation, then fail closed.
- **Retries.** Jittered retries (4/10/25 s), honouring `Retry-After`.
- **Fallback.** A second NIM key, then a cross-provider fallback to Token Factory when NIM is unavailable.
- **Provenance.** Every call is a ledger row: role, provider, model, request id, tokens (cached and reasoning), latency, cost from the public price catalog (never invented), and key slot.

Literature comes from **Tavily** (no generated answers, domain-restricted) and **arXiv**. Every request is cached by hash, results are reranked against the question, and extracted values are kept only with a quote from the source.

## 10. The cockpit

The cockpit is a single page served by the API, in vanilla JS with no build step. It has an **intake stepper**, the **World Passport**, a live **Research Tree** (d3-org-chart; pans on scroll, zooms only on pinch, with a **▶ build** replay of the whole campaign), **Evidence & Report**, and **Observability** (per-turn span traces, health metrics and incidents). A right rail streams scientist actions, models and cost, and memory.

<table>
<tr>
<td width="50%"><img src="img/screenshot-real-intake.png" alt="Intake"><br><sub><b>Intake.</b> The scientist's readings and structured questions. Nothing runs until a human approves. <i>Real campaign.</i></sub></td>
<td width="50%"><img src="img/screenshot-real-passport-quarantine.png" alt="World passport with quarantine"><br><sub><b>World Passport.</b> v4 quarantined by code after breaking the current ceiling; versions v1–v7. <i>Real campaign.</i></sub></td>
</tr>
<tr>
<td><img src="img/screenshot-real-research-replay.png" alt="Research tree replay"><br><sub><b>Research Tree replay</b> at turn 41, with predictions vs observed. <i>Real campaign.</i></sub></td>
<td><img src="img/screenshot-real-observability.png" alt="Observability"><br><sub><b>Observability.</b> Every model call, its cost and every refusal by gate. <i>Real campaign.</i></sub></td>
</tr>
<tr>
<td><img src="img/screenshot-demo-research-tree.png" alt="Research tree with four tracks"><br><sub><b>Research Tree</b> with four tracks, locked hypotheses and verdict chips. <i>Demo dataset.</i></sub></td>
<td><img src="img/screenshot-demo-evidence-report.png" alt="Evidence and report"><br><sub><b>Evidence & Report.</b> Pareto chart and hypothesis outcomes. <i>Demo dataset.</i></sub></td>
</tr>
</table>

## 11. Results

### Planted-bug detection

Each bug is a mutated world version that goes through the full qualification suite; clean variants measure false alarms.

<p align="center"><img src="img/diagram-11-planted-bugs.png" alt="Planted-bug matrix: every expected check fired for 10 solar and 6 thermal bugs; no clean world flagged" width="900"></p>

| World | Caught | False alarms | Wall time |
|---|---|---|---|
| `solar_sj` | **10 / 10** (B1–B9 + B2s: unit slips, 10× flux, undeclared concentration, flipped voltage sign, ARC dropped from optics, Si optical data, temperature mismatch…) | 0 / 3 | 117.5 s |
| `thermal_spreader` | **6 / 6** (edge sign, missing source, k in wrong units, unscaled dx, source sign, unseeded initial guess) | 0 / 3 | 61.7 s |

Spec-level bugs land in **QUARANTINED**, which is repairable because the blocker has a spec locus. Code-level bugs land in **REJECTED**, because no spec patch can fix a compiler.

### One real autonomous campaign

<p align="center"><img src="img/diagram-12-real-campaign.png" alt="Real campaign in numbers: 134 turns, 386 simulations, 31 refusals, 7 world versions, $0.26" width="900"></p>

Campaign `camp_6b88f4b0f7b8` ran the running example end to end, with NVIDIA Nemotron 3 Ultra as the lead LLM. It took about two hours and cost $0.26 in total.

- **The scientist's own hypothesis was refuted by code.**
  - H1 predicted that the F1-optimal design would gain **+1.2 %** relative efficiency at F2 (tolerance 0.005, `refuted_if: value < 0.005`).
  - The judge measured **−2.3 %** at F2 (u = 0.0005, margin 0.028) and wrote `refuted`.
  - The qualification lab had already warned: *"F1 ranks the calibration designs [D3, D1, D4], F2 [D4, D3, D1]; confirm F1 conclusions at F2."*
- **The world was caught, not the theory.**
  - A GaInP variant produced Jsc 16.95 mA/cm², above its 16.91 ceiling.
  - Trigger R1 fired, an extra probe failed C06, and code quarantined the version and marked 60 dependent runs stale.
  - The model decided none of it.
- **An exploratory lead.** The best F2 design reached about 27.0 % against the default's 26.55 %. It was never locked and confirmed, so the report keeps it an exploratory lead, not a claim.
- **An honest draft.** The report stayed **DRAFT**, with its blockers listed: no confirmatory F2 verification, held-out test not revealed, council unavailable after a truncated referee reply. The system refused to dress up an inconclusive campaign as a finding.

### Equal-budget baselines

<p align="center"><img src="img/diagram-13-baselines.png" alt="Random search vs Optuna TPE at equal budget on solar_sj" width="900"></p>

The LLM-direct and VALO-full baselines are implemented with the same final verification but have not been recorded yet. Neither have the three acceptance questions (two solar, one thermal, never seen in development). One seed so far. **We do not claim that VALO beats state-of-the-art multi-fidelity Bayesian optimisation, or that any design is validated in the real world.**

The codebase has over 850 test functions:

- fast offline tests;
- slow simulation tests;
- physics-truth regression guards;
- held-out prompt greps;
- JS unit tests for the tree and intake;
- a smoke script.

## 12. What long campaigns taught us

| Observed | Fix that became code |
|---|---|
| The scientist forgot results as context grew | Per-turn research digest; last observation in full; world reference |
| Loops of read-only queries (51 ledger queries in one run) | Identical-call refusal (2/4) and a stagnation guard (6/10) |
| A "Pareto front" of one point: area-at-power is 1/η × constant | Redundant-objective detection |
| Predictions locked that no fidelity could ever judge | G6 at lock time, listing admissible alternatives |
| Strong optimizer results never confirmed | Exploratory leads in the digest and a nudge to lock a test |
| Every rebuild silently retired the previous world | Supersession only by explicit `replaces=` or design identity |
| A world built at 298 K for a 300 K spec | World ↔ question alignment check |
| 95 of 222 lead calls hit HTTP 429 on the free tier | Jittered backoff, Retry-After, a second key, cross-provider fallback |
| Ultra stalled with thinking + a strict schema at large `max_tokens` | A per-provider token cap and a truncation re-ask |

**The useful split is "the model proposes, code disposes."** In our tests the LLM (Nemotron 3 Ultra) was good at choosing what to try next, at recovering from refusals and at reading ambiguity. Trusted code must own what is true. Its main weakness is over-exploration: reluctance to turn its best result into a locked prediction.

## 13. The original full-resource design

Everything above runs on **one laptop CPU**, with only inference in the cloud. VALO was originally designed for a lab with GPUs and full cloud resources. The two engines were:

- **WorldForge**: build, verify and version worlds;
- **Hypothesis Arena**: competing theories selected by expected information gain.

They sat on GPU and CPU job pools, with an independent evidence plane.

<p align="center"><img src="img/diagram-10-full-resource-design.png" alt="Full-resource design: built control plane and harness, planned Nebius serverless jobs, GPU instances, sandboxed held-out judge and surrogate endpoint" width="900"></p>

- **Five world types on NVIDIA backends:**
  - numerical worlds on **Warp on GPU**;
  - domain worlds (Solcore, pvlib, PyBaMM);
  - **PhysicsNeMo** neural-operator surrogates anchored to a reference solver;
  - embodied worlds on **Isaac Sim / Isaac Lab** with **SAGE** scene construction;
  - generative visual worlds on **Cosmos**, never authoritative without a reference check.
- **A full fidelity ladder.** Above today's F0–F2: transient ionic drift-diffusion, RCWA and 3D FDTD optics, **2D/3D drift-diffusion** (edges, perimeter and lateral transport, which would let "reduce surface area" be studied as real geometry), energy yield, and **DFT / ML potentials** (via NVIDIA ALCHEMI). The ladder spans 8–9 orders of magnitude in cost.
- **Surrogates as qualified fidelities.** A learned surrogate would be a new rung with its own passport and validity domain, never a free lunch.
  - **The CPU prototype.** A 5-member PhysicsNeMo MLP ensemble, designed and measured on ThermalWorld as fidelity F0.5. It scored p95 error 5.4 %, flagged 100 % of out-of-distribution probes, and was used only to screen and rank. It is not shipped.
  - **The GPU plan.** H100-class training of neural operators on all accumulated F2 records.
- **Cloud execution.**
  - **Serverless Jobs** for F2 batches, replication and the held-out job: `cpu-d3`, `8vcpu-32gb`, results to object storage.
  - **GPU instances** (H100/H200) for surrogate training and heavy physics.
  - A **network-isolated Sandbox** for the sealed held-out judge, with a signed result.
  - A **Serverless Endpoint** serving a qualified surrogate.
  - **Data Lab** trajectory corpora for later distillation of the scientist.

  The ledger already reserves `run.executor` and `run.nebius_job_id`, so remote execution plugs in under `RunService` without touching the science core.

| Original component | What runs today | Why |
|---|---|---|
| Isaac Sim, SAGE, Cosmos worlds | Not built; SAGE's spec → validate → repair → re-validate pattern kept | They build visual and contact worlds, not semiconductor or heat physics, and need large GPUs |
| PhysicsNeMo surrogate rung | CPU prototype only | On a 3 ms F1 there is nothing to gain; the value appears when the reference costs minutes |
| GPU rungs (2D/3D DD, FDTD/RCWA, DFT) | CPU ladder F0–F2 in both worlds | No GPU allocation; the CPU ladder already spans ~1 : 30 : 190 in cost |
| Serverless Jobs | Local spawn pool with per-fidelity timeouts | Separate cloud billing, zero default CPU quota in some regions, unmeasured cold start |
| Network-isolated held-out judge | In-process HMAC-salted seal, prompt grep, memory retain cutoff | Sandboxes were in beta, by request |
| EIG / BALD / `sbi` experiment selection | Disagreement ÷ cost with a measured band | A score the passport calibration supports directly |
| Learned fidelity policy, trajectory distillation | Hand-written controller; ledger and memory as the substrate | Needs many graded campaigns first |

## 14. Limitations and next steps

**Limitations.**

- **Simulation only.** Every number VALO reports is a **simulation result** from a qualified model world. *Qualified* means it passed its checks, not that it matches a real device.
- **Limited physics.** 1D drift-diffusion and thin-plate steady state: no perimeter recombination, lateral transport, texturing, 2D/3D effects, transients or radiation.
- **One process.** A single worker, with simulations on the host CPU. Free-tier rate limits shaped the real campaign.

**Next.**

- a learned fidelity policy, compared with multi-fidelity BO at matched cost;
- a PhysicsNeMo surrogate rung with its own passport;
- GPU rungs;
- a *challenge-this-design* loop that searches for the conditions where a recommendation breaks;
- *reproduce a paper, then improve it*;
- cross-campaign strategy transfer that reports negative transfer honestly.

## 15. Quickstart

You need Python 3.12 and uv.

```bash
cd code
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[dev]'
cp ../.env.example ../.env        # set NVIDIA_API_KEY (default provider: nim), TAVILY_API_KEY, NEBIUS_API_KEY for Token Factory
.venv/bin/python -m valo.doctor   # read-only preflight
.venv/bin/python -m valo.api.app  # cockpit at http://127.0.0.1:8000
```

```bash
.venv/bin/pytest -q -m "not slow"                  # fast offline tests (no keys)
.venv/bin/python -m eval.run_eval --part bugs      # planted-bug detection, both worlds
.venv/bin/python -m eval.run_eval --part baselines # random + Optuna at equal budget
```

Without an LLM key, the cockpit, simulators, qualification and offline evaluation all work; only the scientist cannot start. The project also ships a Docker image (one uvicorn worker, non-root) and public-demo guards: daily and per-campaign spend caps, a per-IP campaign limit and an optional passcode.

Licensed under Apache-2.0.
