/* Roadmap & capstone projects page */
(function () {
  const { h, ui } = LML;
  const link = (id, label) => h('a', { href: '#/lesson/' + id }, label);

  /* Topic map: [group, [[lessonId or null, label], ...]]. A topic is linked as soon as a lesson with that id is registered. */
  const TOPICS = [
    ['AI basics', [['ai-map', 'AI, machine learning, deep learning and generative AI'], ['ai-history', 'History of AI: from rules and search to LLMs']]],
    ['Agent engineering', [['harness', 'Agent harness'], ['context-engineering', 'Context engineering'], ['tool-design', 'Tool design for agents'], ['agent-memory', 'Memory for agents'], ['skills', 'Agent Skills and project instructions'], ['multi-agent', 'Subagents and multi-agent patterns'], ['agent-verification', 'Verification and long-running agents'], ['sandboxing', 'Sandboxing and permissions'], ['computer-use', 'Computer use and browser agents'], ['agent-frameworks', 'Agent SDKs and frameworks']]],
    ['MCP and agent protocols', [['mcp-build-server', 'Building an MCP server'], ['mcp-security', 'MCP security'], ['mcp-primitives', 'MCP primitives and capabilities'], ['mcp-transports', 'MCP transports: local and remote'], ['mcp-auth', 'Authorisation for remote MCP servers'], ['mcp-in-practice', 'Connecting MCP servers to clients'], ['a2a', 'Agent-to-agent protocols']]],
    ['Classic machine learning', [['regression', 'Linear and logistic regression'], ['metrics', 'Classification metrics: precision, recall, ROC'], ['decision-trees', 'Decision trees and random forests'], ['boosting', 'Gradient boosting'], ['svm', 'Support vector machines'], ['naive-bayes', 'Naive Bayes for text'], ['pca', 'Dimensionality reduction: PCA, t-SNE, UMAP'], ['clustering', 'Hierarchical clustering and DBSCAN'], ['features', 'Data cleaning, features, leakage and imbalance'], ['bias-variance', 'Bias–variance, cross-validation and ensembles']]],
    ['Applied machine learning', [['recommenders', 'Recommendation systems'], ['time-series', 'Time-series forecasting'], ['anomaly', 'Anomaly and fraud detection']]],
    ['Reinforcement learning', [['rl-basics', 'Agents, rewards and exploration'], ['bandits', 'Multi-armed bandits and A/B testing'], ['q-learning', 'Q-learning'], ['policy-gradient', 'Policy gradient methods']]],
    ['Deep learning', [['positional-encoding', 'Positional encoding'], ['moe', 'Mixture of experts'], ['diffusion', 'Diffusion models'], ['training-tricks', 'Activations, optimisers and normalisation'], ['transfer-learning', 'Transfer learning'], ['autoencoders', 'Autoencoders and VAEs'], ['gans', 'Generative adversarial networks'], ['contrastive', 'Self-supervised and contrastive learning'], ['vision-tasks', 'Image classification, detection and segmentation'], ['word-vectors', 'Bag of words, TF-IDF and word2vec'], ['bert-vs-gpt', 'Encoder and decoder transformers'], ['gnn', 'Graph neural networks']]],
    ['How LLMs are trained and chosen', [['data-pipeline', 'Training data pipelines'], ['scaling', 'Scaling laws and training cost'], ['rl-reasoning', 'Training with verifiable rewards'], ['model-selection', 'Reading benchmarks and choosing a model']]],
    ['Building AI applications', [['streaming-ux', 'Streaming and cancellation'], ['document-parsing', 'Parsing PDFs, tables and scans'], ['advanced-rag', 'Advanced RAG'], ['text-to-sql', 'Text-to-SQL'], ['semantic-caching', 'Semantic caching'], ['code-execution', 'Safe code execution']]],
    ['Customising models', [['synthetic-data', 'Synthetic training data'], ['dpo-practice', 'Preference fine-tuning in practice'], ['local-models', 'Running open models on your own machine']]],
    ['Evaluation', [['agent-evals', 'Evaluating agents'], ['judge-calibration', 'Calibrating an LLM judge'], ['eval-datasets', 'Building evaluation datasets']]],
    ['Production and operations', [['llm-gateway', 'LLM gateway'], ['reliability', 'Rate limits, retries and outages'], ['batch-processing', 'Batch processing'], ['prompt-ops', 'Prompt versioning and rollout'], ['agent-observability', 'Observability for agents'], ['mlops', 'MLOps: experiments, model registry, feature store']]],
    ['Security, trust and responsibility', [['owasp-llm', 'OWASP risks for LLM applications'], ['agent-security', 'Agent security'], ['red-teaming', 'Red teaming'], ['governance', 'Regulation and governance'], ['explainability', 'Explainability: feature importance, SHAP, LIME'], ['private-learning', 'Differential privacy and federated learning']]],
    ['Multimodal AI', [['vision', 'Vision language models'], ['speech', 'Speech to text and text to speech'], ['voice-agents', 'Voice agents'], ['image-generation', 'Image generation'], ['video', 'Video generation and understanding'], ['multimodal-rag', 'Multimodal RAG']]],
    ['Further topics', [[null, 'AI coding assistants in daily work'], [null, 'Designing AI user experiences'], [null, 'Cost planning and return on investment'], [null, 'Speculative decoding and attention optimisations'], [null, 'Alternatives to transformers'], [null, 'On-device and edge AI'], [null, 'Interpretability'], [null, 'Alignment and safety research'], [null, 'AI for non-technical roles']]],
    ['Further capstone labs', [['lab-harness', 'Build your own coding agent'], ['lab-mcp-server', 'Ship an authenticated remote MCP server'], ['lab-multi-agent', 'Multi-agent research assistant'], ['lab-voice', 'Voice assistant with a latency budget']]],
  ];
  /* these have lessons in the course: never labelled "not covered", even if their script is not loaded */
  const HAS_LESSON = ['ai-map', 'ai-history', 'harness', 'context-engineering', 'tool-design', 'agent-memory', 'skills', 'multi-agent', 'agent-verification', 'sandboxing', 'computer-use', 'agent-frameworks', 'mcp-build-server', 'mcp-security', 'metrics', 'regression', 'decision-trees', 'rl-basics'];

  /* built at render time, when every lesson file has registered */
  function topicMap() {
    let missing = 0;
    const cards = TOPICS.map(([group, items]) => h('div', { class: 'card' }, h('h3', {}, group), h('ul', { class: 'topics' }, items.map(([id, label]) => {
      const l = id && LML.byId[id] && LML.byId[id].learn ? LML.byId[id] : null;
      if (l) return h('li', {}, link(id, label));
      if (HAS_LESSON.includes(id)) return h('li', {}, h('span', {}, label));
      missing++;
      return h('li', { class: 'nc' }, h('span', {}, label), h('span', { class: 'nctag' }, 'Not covered'));
    }))));
    return [
      h('h2', { style: { marginTop: '28px' } }, 'Topics beyond the core path'),
      h('p', { class: 'muted' }, 'A linked topic has a lesson here. A topic marked “Not covered” has no lesson yet (some are only mentioned in passing); it is listed so you know what else to study. ' + missing + ' topics are not covered.'),
      h('div', { class: 'usegrid' }, cards),
    ];
  }

  LML.addPage('roadmap', view => {
    view.append(
      h('div', { class: 'lhead' }, h('div', { class: 'crumb' }, h('a', { href: '#/' }, 'Home'), ' › Roadmap'), h('h1', {}, 'Your roadmap & projects'),
        h('div', { class: 'tagline' }, 'For most developers moving into AI, the target role is AI Engineer: building products on top of models. Your backend, API and system-design skills carry over almost directly.')),
      h('div', { class: 'card' },
        h('div', { class: 'pathrow' }, h('b', {}, 'Weeks 1–4'), h('div', {}, 'Module 4 — build a ', link('rag', 'RAG chatbot'), ' over your own documents, then an ', link('agents', 'agent with tool calling'), '. Use ', link('prompting', 'prompting'), ' and ', link('structured-outputs', 'structured outputs'), ' along the way.')),
        h('div', { class: 'pathrow' }, h('b', {}, 'Weeks 5–8'), h('div', {}, 'Add ', link('evals', 'evals'), ' and ', link('observability', 'observability'), ' to that project, plus ', link('guardrails', 'guardrails'), ' and ', link('prompt-injection', 'injection defences'), '. This separates hobby demos from production AI engineering.')),
        h('div', { class: 'pathrow' }, h('b', {}, 'Build labs'), h('div', {}, 'Module 8 — build a production ', link('lab-rag-service', 'RAG service'), ', a ', link('lab-agent', 'tool-using agent with MCP'), ' and an ', link('lab-evals-ci', 'eval + CI harness'), ' from complete, working code. Do these alongside Weeks 1–8.')),
        h('div', { class: 'pathrow' }, h('b', {}, 'In parallel'), h('div', {}, 'Modules 1–3 at a conceptual level. Companion videos: Andrej Karpathy’s “Neural Networks: Zero to Hero” and 3Blue1Brown’s neural-network series.')),
        h('div', { class: 'pathrow' }, h('b', {}, 'Later'), h('div', {}, 'Module 5 (', link('lora', 'LoRA'), ', ', link('quantization', 'quantization'), ', ', link('distillation', 'distillation'), ') and running open models yourself (', link('serving', 'serving'), ').'))),
      h('h2', { style: { marginTop: '28px' } }, 'Capstone projects'),
      h('div', { class: 'usegrid' },
        h('div', { class: 'card' }, h('h3', {}, '1 · Docs Q&A chatbot'), h('div', { class: 'small muted' }, 'Chunk and embed your own PDFs/Markdown, store them in pgvector or Qdrant, add hybrid search + reranking, cite sources in answers, refuse when the context lacks the answer.')),
        h('div', { class: 'card' }, h('h3', {}, '2 · Tool-using agent'), h('div', { class: 'small muted' }, 'An agent with 3–5 tools (calendar, search, SQL read-only). Add max-step limits, retries, human approval for side effects, and an MCP server for one of the tools.')),
        h('div', { class: 'card' }, h('h3', {}, '3 · Eval harness'), h('div', { class: 'small muted' }, '50+ test cases with exact-match, rubric and LLM-judge graders. Run it on every prompt change in CI and block regressions.')),
        h('div', { class: 'card' }, h('h3', {}, '4 · Production hardening'), h('div', { class: 'small muted' }, 'Tracing for every prompt/tool call, cost dashboard, model routing, prompt caching, PII redaction and a prompt-injection test suite.'))),
      h('h2', { style: { marginTop: '28px' } }, 'Checklist: “is it production-ready?”'),
      h('div', { class: 'card' }, h('ul', {}, ['Evals run automatically and a regression fails the build', 'Every request is traced (prompt, tool calls, tokens, latency, cost)', 'Structured outputs are validated; failures retry or fall back', 'Untrusted content can’t trigger side-effect tools without approval or an allowlist', 'PII is redacted before leaving your boundary; logs are scrubbed', 'Cost and latency budgets exist, with routing/caching where it pays off', 'Quality is monitored in production, with alerts for drift'].map(t => h('li', {}, t)))));
    view.append(...topicMap());
  });
})();
