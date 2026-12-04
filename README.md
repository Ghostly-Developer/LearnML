# 🎓 AI Engineer Academy

**Learn AI by watching, clicking and building.** An interactive course that goes from "what is a vector?" to production RAG, agents, evals and security, written for both complete beginners and developers.

Runs entirely in the browser: plain HTML, CSS and JavaScript. No build step, no dependencies, no account, works offline.

## ✨ What you get

| | |
|---|---|
| 🛠 **Technical mode** (default) | Concept, worked example, deep dive, architecture diagrams, playground, code, production notes, tasks and recap. |
| 🌱 **Plain English mode** | Everyday analogies, animated stories, tap-to-explain words, a playground and one friendly question. About 5 minutes per lesson. Switch any time from the sidebar. |
| 🧪 **Live playgrounds** | Train a neural network, run a tokenizer, tune retrieval, quantize weights, attack and defend a toy assistant. |
| 🏗️ **Architecture diagrams** | Component flows and request sequences you can animate. |
| 💻 **Code** | Copyable examples with line-by-line walkthroughs; TypeScript variants for many app-building topics. |
| 🎯 **Tasks** | Hands-on challenges, find-the-bug exercises and quizzes, with progress saved in your browser. |
| 📄 **Short pages** | Lessons are split into pages with a step bar, Back / Next and ← → keys. Light and dark themes. |

**63 lessons in 12 modules.** Every lesson has both a Plain English and a Technical view.

## 📚 Curriculum

| # | Module | Topics |
|---|--------|--------|
| 0 | 🧭 AI basics | The map of AI and a short history, in plain words |
| 1 | 🧮 ML foundations | Vectors, probability, supervised vs unsupervised, loss, gradient descent, overfitting |
| 2 | 🧠 Deep learning | Neural networks, embeddings, tokenization, attention, CNNs and RNNs |
| 3 | 🤖 How LLMs work | Pre-training, fine-tuning, RLHF, sampling, context window, hallucination, reasoning |
| 4 | 🛠️ Building AI applications | Prompting, structured outputs, tool calling, RAG, vector databases, hybrid search, agents, MCP, evals, guardrails |
| 5 | 🎛️ Customising models | Prompting vs RAG vs fine-tuning, LoRA, quantization, distillation |
| 6 | 🚀 Production / LLMOps | Inference optimisation, routing, observability, serving, drift |
| 7 | 🛡️ Security & responsible AI | Prompt injection, privacy, bias and safety |
| 8 | 🏗️ Capstone build labs | RAG service, tool-using agent, evals in CI |
| 9 | 🧰 Agent engineering | Harness, context engineering, tool design, memory, skills, multi-agent patterns, verification, sandboxing, computer use, agent frameworks, building and securing MCP servers |
| 11 | 📈 Classic machine learning | Regression, metrics, decision trees and random forests |
| 12 | 🎮 Reinforcement learning | Agents, rewards and exploration |

**Suggested paths**
- *Just curious:* Module 0, then 3 and 7, in Plain English mode.
- *Developer:* Module 4 first, then 6, dipping into 1–3 when you want the "why". Add Module 8 projects alongside.
- *From the ground up:* 0 → 8 in order, then 9, 11 and 12.

## 🚀 Run it locally

Double-click `index.html`, or serve the folder:

```bash
python -m http.server 8000
# open http://localhost:8000
```

Add `?mode=simple` or `?mode=full` to the address to open in a given mode.

## 🌐 Deploy to GitHub Pages

1. Create an empty repository on GitHub (on the free plan, Pages needs it to be **public**).
2. From this folder:
   ```bash
   git init -b main                # skip if the folder is already a repository
   git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPO.git   # skip if already set
   git add -A
   git commit -m "AI Engineer Academy"
   git push -u origin HEAD
   ```
3. In the repository open **Settings → Pages → Build and deployment → Source: GitHub Actions**.
4. Watch the **Actions** tab. The site appears at `https://YOUR-USERNAME.github.io/YOUR-REPO/`.
   If the first run happened before step 3, open it and choose **Re-run all jobs**.

Every later push to `main` or `master` redeploys. The workflow ([`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml)) checks JavaScript syntax and publishes only `index.html`, `css/` and `js/`.

**GitLab instead?** [`.gitlab-ci.yml`](.gitlab-ci.yml) publishes the same files to GitLab Pages.

## 🔐 Privacy and the optional API key

- Progress, theme and mode are stored only in your browser (`localStorage`). There is no tracking and no server.
- Everything works without an API key. If you add a key in **Settings** for **Groq** (the default), **Google AI Studio** or **Anthropic**, the prompting and structured-outputs playgrounds can call a real model. The key stays in your browser and is sent only to the provider you chose when you press the run button. Usage counts against your account with that provider.
- All project sites under one `github.io` account share browser storage, so only add a key if you trust the other pages on that account.
- Never commit API keys to the repository.

## ⚠️ How accurate is it?

- Playgrounds compute real things on small toy data. Where a model's behaviour is scripted or simplified, the lesson labels it *illustrative*.
- Code samples are teaching examples. Many were run or type-checked while writing, but not all were run against live APIs or databases. Review, test and pin versions before production use.
- Model names, prices and SDKs change quickly; check the provider's current documentation.

## 🗂️ Project layout

```
index.html              entry page
css/style.css           styles and animations
js/core.js              router, lesson pages, UI kit, tasks, code blocks, diagrams
js/anim.js              animated stories and the Plain English layer
js/simple/              Plain English content
js/m0…m12-*.js          lessons per module
js/impl/                deep dives, diagrams and code per module
js/roadmap.js           roadmap and project ideas
test.html, test.ps1     headless smoke test of playgrounds and tasks
test-routes.*           renders every lesson page in both modes
AUTHORING*.md           how to write lessons
```

## ➕ Add or edit a lesson

1. Add the lesson to a module file with `LML.addModule(...)` (shape in [AUTHORING.md](AUTHORING.md)).
2. Add its Plain English story with `LML.addSimple(id, {...})` in `js/simple/`.
3. Optionally add code and diagrams with `LML.addImpl(id, {...})` in `js/impl/` (see [AUTHORING-IMPL.md](AUTHORING-IMPL.md)).

## 🧰 Testing (Windows, needs Edge or Chrome and Node)

```powershell
.\test.ps1                       # mounts every playground, task and code page; expect ERRORS: 0
.\test-routes.ps1               # renders every page in Plain English and Technical modes
```

## 🤝 Contributing

Issues and pull requests are welcome: corrections, clearer analogies, new playgrounds and translations. Run the tests before opening a pull request.

## 📄 License

[MIT](LICENSE). Free to use, change and share.
