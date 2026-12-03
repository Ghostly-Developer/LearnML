/* Roadmap & capstone projects page */
(function () {
  const { h, ui } = LML;
  const link = (id, label) => h('a', { href: '#/lesson/' + id }, label);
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
  });
})();
