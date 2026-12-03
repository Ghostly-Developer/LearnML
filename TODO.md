# 📋 TODO: course roadmap

What to add next to AI Engineer Academy, in priority order.

**Today:** 43 lessons in 8 modules. MCP, agents, RAG, evals and guardrails already have one lesson each, and the `lab-agent` capstone builds a small harness. The items below go deeper or fill gaps.

**Status, 3 December 2026 (paused):** 18 new lessons are written and pass the smoke test (`test.ps1 -files`, 0 errors): `ai-map`, `ai-history`, `harness`, `context-engineering`, `tool-design`, `agent-memory`, `skills`, `multi-agent`, `agent-verification`, `sandboxing`, `computer-use`, `agent-frameworks`, `mcp-build-server`, `mcp-security`, `regression`, `metrics`, `decision-trees`, `rl-basics`.
**They are not yet added to `index.html`**, so the app does not show them. A ticked lesson below means written, not published.

### Resume here

1. Add to `index.html` and `test-routes.html`, before `roadmap.js`, in this order (load order sets lesson numbers):
   - `js/`: `m0-basics`, `m9a-harness`, `m9b-tools`, `m9c-multiagent`, `m9d-safety`, `m9e-mcp`, `m11a-classic`, `m11b-trees`, `m12-rl`
   - `js/impl/`: `i0`, `i9a`, `i9b`, `i9c`, `i9d`, `i9e`, `i11a`, `i11b`, `i12`
   - `js/simple/`: `s0`, `s9a`, `s9b`, `s9c`, `s9d`, `s9e`, `s11a`, `s11b`, `s12`
2. Add modules 0, 9, 11 and 12 to `test.html`, `test.ps1` and `test-routes.ps1`, then run `.	est.ps1` and `.	est-routes.ps1`.
3. Update the lesson counts and curriculum table in `README.md`.
4. Unfinished: `mcp-primitives` and `mcp-transports`. Only `js/m9f-mcp.js` exists (it parses; content not reviewed). `js/impl/i9f.js` and `js/simple/s9f.js` are missing. Do not add it to the app until all three exist and pass.
5. To check (reported by workers, not verified):
   - The code in the existing `mcp` lesson (`js/impl/i4b.js`) fails on `mcp` 2.3.0, and `js/m4b-building.js` teaches an older handshake.
   - Headless screenshots at 390 px cut pages off on the right, including existing lessons.
   - There is an empty folder `x` in the project root.
   - The new lesson content has not had a human review.

**Priority:** 🔴 P1 do next · 🟠 P2 soon · 🟢 P3 later
**Size:** S = one short lesson · M = normal lesson · L = lesson plus a substantial playground or code project

> Agent tooling and protocols change quickly. Before writing any lesson below, check the current official documentation or specification, and don't rely on this file for version details.

---

## Contents

1. [Definition of done for a new lesson](#1-definition-of-done-for-a-new-lesson)
2. [Module 9: Agent engineering](#2-module-9-agent-engineering--p1) 🔴
3. [MCP deep dive](#3-mcp-deep-dive--p1) 🔴
4. [Additions to existing modules](#4-additions-to-existing-modules) 🟠
5. [Module 10: Multimodal AI](#5-module-10-multimodal-ai--p2) 🟠
6. [More topics](#6-more-topics--p3) 🟢
7. [New capstone labs](#7-new-capstone-labs)
8. [Fix and verify existing content](#8-fix-and-verify-existing-content)
9. [Platform improvements](#9-platform-improvements)
10. [Suggested order](#10-suggested-order)
11. [Famous AI/ML concepts still missing](#11-famous-aiml-concepts-still-missing)

---

## 0. Requested changes

### Done (UI round)

- [x] **Simpler home page**, with modules in dropdowns that start collapsed
- [x] **Sidebar:** collapsible module lists, can be hidden, width adjustable
- [x] **Roadmap link at the top**, with settings and theme icons next to the title
- [x] **Remove the subtitle** "Interactive course · runs in your browser"
- [x] **Mobile friendly** layout (checked at phone width in a desktop browser)
- [x] **New colour scheme and theme:** neutral blue-grey backgrounds with one deep blue accent, no gradients, flatter cards, serif headings, underlined tabs, no emoji in menus or buttons, readable contrast in both themes
- [x] **Small improvements:** technical lessons open on Concept, API key field hidden by default, page icon and description, Esc closes menus

### Still pending

- [x] **AI basics module:** non-technical lessons on the main AI and ML ideas, with animations, diagrams and tasks and little or no maths. Covers `ai-map` and `ai-history` from section 11
- [x] **Roadmap with topics beyond this course:** include concepts that have no lesson yet, clearly marked as not covered
- [x] **Progress:** keep saving it in the browser (basic saving already exists) and add an option to reset the progress of any single module
- [x] **Deploy check:** make the deploy fail if a script is missing
- [ ] **Try on a real phone**, including touch dragging in the playgrounds
- [ ] **Emoji inside lessons:** decide whether to tone down the ones in playgrounds and content too

---

## 1. Definition of done for a new lesson

Copy this checklist for each new lesson.

- [ ] **Lesson** in `js/mN-*.js`: concept, worked example, use cases, playground, 1–2 tasks, 3 quiz questions, recap ([AUTHORING.md](AUTHORING.md))
- [ ] **Plain English** entry in `js/simple/`: hook, analogy, animated story, words, playground instructions, one question
- [ ] **Implementation layer** in `js/impl/`: deep dive, diagrams, steps, code, pitfalls, production checklist, find-the-bug ([AUTHORING-IMPL.md](AUTHORING-IMPL.md))
- [ ] The playground computes something real, or is clearly labelled *illustrative*
- [ ] Each task can be solved and does not pass with the default settings
- [ ] Code was run, or at least parsed, and what wasn't run is noted
- [ ] `.\test.ps1` and `.\test-routes.ps1` report `ERRORS: 0`
- [ ] Checked at phone width and in both themes

**Extra steps when adding a whole new module**

- [ ] Add the script tags to `index.html` and `test-routes.html`
- [ ] Add the module to the file map and default list in `test.html`, and to the default in `test.ps1`
- [ ] Add the module to the chunk list in `test-routes.ps1`
- [ ] Update `js/roadmap.js` and the curriculum table in `README.md`

---

## 2. Module 9: Agent engineering 🔴 P1

**Goal:** move from "I can call a model with tools" to "I can build the system around the model that makes an agent reliable".
Files: `js/m9-agent-engineering.js`, `js/impl/i9.js`, `js/simple/s4.js`

### 9.1 Agent harness `harness` (L)
- [x] **Cover:** what a harness is (everything around the model: loop, tool execution, context, permissions, state, retries, logging); model vs harness vs agent; why the same model behaves very differently in different harnesses
- [x] **Plain English:** the model is an engine, the harness is the rest of the car (steering, brakes, dashboard)
- [x] **Playground:** switch harness parts on and off (step limit, retries, tool-result truncation, verification step, permission gate) and watch the same scripted task succeed or fail
- [x] **Task:** configure a harness that completes three scenarios without exceeding a token budget
- [x] **Code:** minimal loop → add a tool registry → add limits and error results → add persistence and resume
- [x] **Diagram:** harness components and trust boundary; one turn as a sequence

### 9.2 Context engineering `context-engineering` (M)
- [x] **Cover:** what goes into the window and in what order; trimming tool output; compaction and summaries; just-in-time retrieval; prompt-cache-friendly layout; context getting stale or crowded
- [x] **Playground:** a token budget bar; choose what to keep, summarise or fetch later, then see which questions can still be answered
- [x] **Task:** fit a long session into a budget without losing the two facts needed at the end
- [x] **Link to:** `context-window`, `inference-opt`

### 9.3 Tool design for agents `tool-design` (M)
- [x] **Cover:** names and descriptions the model can choose between; few well-shaped tools vs many thin ones; compact results; helpful error messages; idempotency; pagination
- [x] **Playground:** compare a vague and a well-designed tool set on the same requests (scripted chooser, labelled illustrative)
- [x] **Task:** rewrite a bad tool definition until it passes a checker

### 9.4 Memory for agents `agent-memory` (M)
- [x] **Cover:** working, session and long-term memory; files vs database vs vector store; what is worth saving; updating and forgetting; privacy of stored memories; memory poisoning
- [x] **Playground:** a multi-day conversation where you choose what gets written to memory
- [x] **Task:** write rules that keep useful facts and reject secrets and one-off details

### 9.5 Agent Skills and project instructions `skills` (S)
- [x] **Cover:** packaged instructions plus scripts loaded only when needed; project instruction files (such as `CLAUDE.md` / `AGENTS.md`); skill vs tool vs MCP server vs prompt
- [x] **Playground:** progressive disclosure, showing the token cost of loading everything vs loading on demand
- [x] **Task:** classify ten needs into prompt, skill, tool or MCP server

### 9.6 Subagents and multi-agent patterns `multi-agent` (L)
- [x] **Cover:** orchestrator and workers; routing; parallel fan-out; evaluator and optimiser; handoffs; shared state; when one agent is the better choice; cost and rate limits of parallel agents
- [x] **Playground:** run a task with 1, 3 or 8 workers and compare time, cost, failures and hitting a usage limit
- [x] **Task:** pick the right pattern for six scenarios
- [x] **Code:** an orchestrator with a concurrency limit, checkpoints and resumable workers

### 9.7 Verification and long-running agents `agent-verification` (M)
- [x] **Cover:** tests and checks as feedback; separate reviewer pass; checkpoints; writing progress to disk; resuming after a crash or limit; not trusting an agent's own "done"
- [x] **Playground:** inject interruptions and see which saving strategy loses the least work
- [x] **Task:** design a check that catches a falsely reported success

### 9.8 Sandboxing and permissions `sandboxing` (M)
- [x] **Cover:** containers and isolated workspaces; allow, ask and deny rules; network egress control; scoped credentials; reversible vs irreversible actions; audit logs
- [x] **Playground:** write a policy, then replay a list of requested actions against it
- [x] **Task:** block every dangerous action while keeping the legitimate task working
- [x] **Link to:** `prompt-injection`

### 9.9 Computer use and browser agents `computer-use` (M)
- [x] **Cover:** screenshot → action loop; accessibility tree vs pixels; reliability and cost; confirmation before purchases or deletions; hostile page content
- [x] **Playground:** a toy web page that a scripted agent operates, with a layout change that breaks it

### 9.10 Agent SDKs and frameworks `agent-frameworks` (S)
- [x] **Cover:** writing your own loop vs vendor agent SDKs vs graph or workflow frameworks; what each hides; lock-in; how to choose
- [x] **Task:** match requirements to an approach

---

## 3. MCP deep dive 🔴 P1

The current `mcp` lesson covers the basic message flow. Add these, either as new lessons in Module 9 or as a mini-series.

- [ ] **`mcp-primitives` (M):** what servers offer (tools, resources, prompts) and what clients can offer back (such as sampling, roots, elicitation). Check which are current or deprecated in the spec revision you target
  - Playground: extend the mock server and watch capability negotiation
- [x] **`mcp-build-server` (L):** build a real server step by step in Python and TypeScript; input schemas; error handling; progress and cancellation; testing with an inspector tool
  - Task: fix a server so a set of protocol checks passes
- [ ] **`mcp-transports` (M):** local stdio vs remote HTTP; sessions; scaling; why logging to stdout breaks stdio servers
  - Task: find-the-bug on that stdout mistake
- [ ] **`mcp-auth` (M):** authorisation for remote servers; OAuth flows; token scope and audience; never passing a user's token through to another service
  - Diagram: sequence from first request to authorised tool call
- [x] **`mcp-security` (M):** malicious tool descriptions, tool shadowing, confused deputy, over-broad scopes, supply chain of third-party servers
  - Playground: inspect several server manifests and spot the unsafe ones
- [ ] **`mcp-in-practice` (S):** connecting servers to desktop, editor and agent clients; configuration files; finding and vetting existing servers; token cost of loading many tools
- [ ] **`a2a` (S):** agent-to-agent protocols and how they differ from MCP

---

## 4. Additions to existing modules

### Module 2: Deep learning 🟠
- [ ] `positional-encoding` (S): how order gets into a transformer
- [ ] `moe` (M): mixture of experts and routing, with a playground showing active experts per token
- [ ] `diffusion` (M): turning noise into images (or put it in Module 10)

### Module 3: How LLMs work 🟠
- [ ] `data-pipeline` (M): collecting, cleaning, de-duplicating and licensing training data
- [ ] `scaling` (S): scaling laws and cost of training
- [ ] `rl-reasoning` (M): training with verifiable rewards
- [ ] `model-selection` (M): reading benchmarks sceptically, building your own comparison

### Module 4: Building AI applications 🔴
- [ ] `streaming-ux` (S): streaming, cancellation, partial structured output
- [ ] `document-parsing` (M): PDFs, tables and scans before RAG
- [ ] `advanced-rag` (L): query rewriting, contextual chunking, agentic retrieval, graph-based retrieval
- [ ] `text-to-sql` (M): schema context, read-only access, validating queries
- [ ] `semantic-caching` (S): when reusing an earlier answer is safe
- [ ] `code-execution` (M): letting the model write and run code safely

### Module 5: Customising models 🟢
- [ ] `synthetic-data` (M): generating and filtering training examples
- [ ] `dpo-practice` (M): preference fine-tuning hands-on
- [ ] `local-models` (M): choosing and running open models on your own machine

### Module 6: Production 🟠
- [ ] `llm-gateway` (M): one entry point for keys, limits, fallbacks and cost tracking
- [ ] `reliability` (M): rate limits, backoff, timeouts, circuit breakers, provider outages
- [ ] `batch-processing` (S): batch APIs and offline pipelines
- [ ] `prompt-ops` (M): versioning prompts, feature flags, A/B tests, rollback
- [ ] `agent-observability` (M): tracing long multi-step runs and spotting loops

### Module 7: Security and responsible AI 🟠
- [ ] `owasp-llm` (M): walk through the OWASP risks for LLM applications
- [ ] `agent-security` (M): excessive permissions, data exfiltration paths, supply chain
- [ ] `red-teaming` (M): planning and automating attack tests
- [ ] `governance` (S): regulations (for example the EU AI Act), risk frameworks, model and system cards. Verify dates and obligations from official sources

### Evals (cross-cutting) 🔴
- [ ] `agent-evals` (L): grading outcomes and trajectories, repeated runs, flaky results
- [ ] `judge-calibration` (M): checking an LLM judge against human labels
- [ ] `eval-datasets` (S): building and maintaining test sets from real traffic

---

## 5. Module 10: Multimodal AI 🟠 P2

- [ ] `vision` (M): how images become tokens; reading charts, screenshots and documents
- [ ] `speech` (M): speech to text and text to speech
- [ ] `voice-agents` (L): latency budget, turn-taking and interruptions
- [ ] `image-generation` (M): diffusion and prompt control
- [ ] `video` (S): generation and understanding
- [ ] `multimodal-rag` (M): searching across text and images

---

## 6. More topics 🟢 P3

- [ ] AI coding assistants in daily work: planning, review, specs and tests
- [ ] Designing AI user experiences: confidence, corrections, citations, fallbacks
- [ ] Cost planning and return on investment
- [ ] Speculative decoding and attention optimisations
- [ ] Alternatives to transformers
- [ ] On-device and edge AI
- [ ] Interpretability basics
- [ ] Alignment and safety research overview
- [ ] AI for non-technical roles (marketing, HR, operations) in Plain English mode

---

## 7. New capstone labs

- [ ] `lab-harness`: build your own small coding agent with tools, permissions, compaction and resume
- [ ] `lab-mcp-server`: ship an authenticated remote MCP server with tests
- [ ] `lab-multi-agent`: a research assistant with an orchestrator, workers and a checker
- [ ] `lab-voice`: a voice assistant with a latency budget

---

## 8. Fix and verify existing content

Known gaps from when the course was built.

### Verify code against real services 🔴
- [ ] Run the Claude API samples with a real key (none made a live call)
- [ ] Run the SQL samples on Postgres with pgvector (only part of the capstone SQL ran, on an embedded Postgres)
- [ ] Build and start the capstone Docker and compose files
- [ ] Run the capstone and lesson CI workflows
- [ ] Run the embedding-model samples (`sentence-transformers`, Transformers.js)
- [ ] Run the fine-tuning and serving samples (TRL, PEFT, bitsandbytes, vLLM)

### Consistency 🟠
- [ ] Re-check MCP protocol text against the current specification
- [ ] Align MCP SDK versions: the agent lab pins `mcp<2`, while the MCP lesson code was tested on 2.x
- [ ] Decide on one policy for refusal fallbacks in Claude samples (some include them, some don't)
- [ ] Re-check model names, prices and cache rates, and mark the date on each price
- [ ] Split code blocks that are longer than about 60 lines

### Quality 🟠
- [ ] Have a developer review the technical lessons for errors
- [ ] Have a non-technical person try the Plain English lessons and note confusing words
- [ ] Look through every Architecture page for crowded or clipped labels
- [ ] Complete every task by hand in a real browser
- [ ] Test touch dragging and painting on a real phone
- [ ] Test the "Run on a real model" buttons
- [x] Quantization task: only one setting passes, with a small margin. Widen it

---

## 9. Platform improvements

### Learning 🟠
- [ ] Glossary page with search, linked from lesson text
- [ ] Full-text search across lessons and code
- [ ] "Review later" bookmarks and personal notes
- [ ] Mixed quizzes that revisit older lessons
- [ ] Skill map showing which lessons unlock which
- [ ] Export and import progress as a file
- [ ] Completion certificate
- [ ] Decide whether technical lessons should open on **Concept** instead of **Story**

### Accessibility and reach 🟠
- [ ] Keyboard and screen-reader pass (canvas playgrounds need text alternatives)
- [ ] Colour-contrast check in both themes
- [ ] Optional narration for animated stories
- [ ] Translations (move text out of code first)
- [ ] Installable offline app

### Engineering 🟢
- [ ] Cross-platform browser tests that run in CI (the current scripts need Windows)
- [x] Make the deploy fail when `index.html` references a missing file
- [ ] Load module files only when needed to speed up first load
- [ ] Remove debugging hooks left in module files
- [ ] Add a "last reviewed" date to each lesson

---

## 10. Suggested order

| Phase | Work | Why first |
|---|---|---|
| 1 | Verify code against real services (section 8) | Trust in what already exists |
| 2 | `harness`, `context-engineering`, `tool-design` | Core agent skills, building on current lessons |
| 3 | MCP deep dive: `mcp-build-server`, `mcp-security`, then the rest | Most requested next step |
| 4 | `multi-agent`, `agent-verification`, `sandboxing`, `agent-evals` | Makes agents safe and measurable |
| 5 | `lab-harness` capstone | Ties phases 2–4 together |
| 6 | Module 4 and 6 additions | Production depth |
| 7 | Multimodal module and P3 topics | Breadth |

**Tip:** build two or three lessons at a time and run the tests after each batch. Writing many lessons in parallel can hit usage limits and leave files half done.

---

## 11. Famous AI/ML concepts still missing

The course leans towards LLMs and AI engineering. These well-known topics have no lesson of their own (some are mentioned in passing).

### AI basics 🔴
- [x] `ai-map` (S): AI vs machine learning vs deep learning vs generative AI. A good first lesson for non-technical learners
- [x] `ai-history` (S): from rules and search to neural networks and LLMs

### Module: Classic machine learning 🔴
- [x] `regression` (M): linear and logistic regression
- [x] `metrics` (M): confusion matrix, accuracy, precision, recall, F1, ROC and AUC
- [x] `decision-trees` (M): decision trees and random forests
- [ ] `boosting` (M): gradient boosting (XGBoost, LightGBM)
- [ ] `svm` (S): support vector machines
- [ ] `naive-bayes` (S): naive Bayes for text
- [ ] `pca` (M): dimensionality reduction (PCA, t-SNE, UMAP)
- [ ] `clustering` (S): hierarchical clustering and DBSCAN, beyond k-means
- [ ] `features` (M): data cleaning, feature engineering, leakage and imbalanced classes
- [ ] `bias-variance` (S): bias–variance trade-off, cross-validation and ensembles

### Applied machine learning 🟠
- [ ] `recommenders` (M): recommendation systems
- [ ] `time-series` (M): forecasting
- [ ] `anomaly` (S): anomaly and fraud detection

### Deep learning 🟠
- [ ] `training-tricks` (M): activation functions, optimisers, dropout, normalisation, residual connections
- [ ] `transfer-learning` (S): reusing a pretrained model
- [ ] `autoencoders` (M): autoencoders and variational autoencoders
- [ ] `gans` (M): generative adversarial networks
- [ ] `contrastive` (M): self-supervised and contrastive learning, including image–text models
- [ ] `vision-tasks` (M): classification, object detection and segmentation
- [ ] `word-vectors` (S): bag of words, TF-IDF and word2vec
- [ ] `bert-vs-gpt` (S): encoder, decoder and encoder–decoder transformers
- [ ] `gnn` (S): graph neural networks

### Reinforcement learning 🟠
- [x] `rl-basics` (M): agent, environment, reward, exploration
- [ ] `bandits` (S): multi-armed bandits and A/B testing
- [ ] `q-learning` (M): Q-learning in a grid world
- [ ] `policy-gradient` (S): policy gradient methods

### Trust and operations 🟢
- [ ] `explainability` (M): feature importance, SHAP and LIME
- [ ] `private-learning` (S): differential privacy and federated learning
- [ ] `mlops` (M): experiment tracking, model registry, feature store

Diffusion and mixture of experts are already listed in sections 4 and 5.

**Suggested first batch:** `ai-map`, `metrics`, `regression`, `decision-trees`, `rl-basics`
