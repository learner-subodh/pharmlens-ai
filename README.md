# PharmLens AI

**A Colab-first, public-evidence research intelligence prototype for a GSK Staff AI FDE interview.**

PharmLens demonstrates bounded agentic routing, source-backed medical education,
descriptive molecular identity, safe abstention, per-thread state, reproducible
software evaluations and observability. It does **not** generate or optimize
novel compounds, design experiments, rank candidates, diagnose patients or prove
efficacy. The 30 cases are synthetic software regressions, not research samples.

## Run with no keys

Use Python 3.12. From this directory:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

For automated tests:

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

The default uses the reviewed offline index (5 topics) and a three-record
documented PubChem identity shelf. It makes no network inference calls.
All numerical identity descriptors are computed by RDKit from the fixed shelf,
not invented by a model.

## Architecture

```mermaid
flowchart TD
    UI[Streamlit or Colab] --> R[LangGraph supervisor]
    R -->|medical or symptom education| E[Reviewed public evidence]
    R -->|molecule or comparison| M[PubChem identity and RDKit]
    R -->|scope, urgent, clarify| S[Abstention or guidance]
    E --> V[Validate source contracts]
    M --> V
    S --> V
    V --> A[Stream verified answer sections]
    A --> UI
    R -.-> LS[LangSmith trace, opt-in]
    E -.-> LS
    M -.-> LS
    V -.-> LS
    A -.-> LS
```

The classifier is a single LangChain ChatOpenAI invocation through an explicitly
selected OpenAI-compatible provider. It selects only route/topic/focus identifiers.
Graph code validates this proposal, fixes allowed arguments, and invokes specific
LangChain tools. No general-purpose shell, arbitrary chemistry, URL fetching, or
tool plugins are exposed. Model failure degrades to deterministic routing;
retrieval failure degrades to the labeled offline fixture or abstention.

Medical answers use the reviewed evidence notes verbatim as extractive content,
rather than an LLM making free-form medical claims. Related PubMed metadata is
separate and never used as clinical evidence. Streamlit renders validated answer
sections incrementally using LangGraph custom events. This is output streaming,
not raw LLM token streaming. LangSmith can trace graph, classifier, tool and node
calls, while the app shows sanitized, human-readable event summaries.

In-memory checkpoints retain the last safe topic and route per session/thread.
This is ephemeral state, not a persistent medical record.

## Model selection (verified documentation: 30 Dec 2026)

| Provider | Suggested model | Reason / cost guard |
|---|---|---|
| Offline | No external model | Guaranteed no inference charge; deterministic demo. |
| Groq | `openai/gpt-oss-20b` | Low-latency classifier; confirm developer/free quota and disable billing. [Models](https://console.groq.com/docs/models) · [Rate limits](https://console.groq.com/docs/rate-limits) |
| Google AI Studio | `gemini-3.1-flash-lite` | Lightweight classification; verify eligible unbilled project. [Pricing](https://ai.google.dev/gemini-api/docs/pricing) · [OpenAI compatibility](https://ai.google.dev/gemini-api/docs/openai) |
| OpenRouter | `openrouter/free` | Free-only routing. The actual underlying model may vary. [Free variants](https://openrouter.ai/docs/guides/routing/model-variants/free) · [Limits](https://openrouter.ai/docs/api_reference/limits) |
| Cerebras | `gpt-oss-120b` | Optional trial only, not a perpetual free tier. Documentation describes expiring credits after adding a payment method. [Catalog](https://inference-docs.cerebras.ai/models/overview) · [Limits](https://inference-docs.cerebras.ai/support/rate-limits) |

Model IDs and quotas can change. There is no paid provider failover. Except for
OpenRouter's explicit free routes, free status is account-specific and cannot
be verified by this app; if a paid account is used, costs may occur. Start offline,
then enable one free-only account after checking its console and spending limits.
The user's provider choice is never stored in the source repository with a key.

## Optional secrets

Create a local `.streamlit/secrets.toml` (ignored by Git) using
`.streamlit/secrets.example.toml` as a template, or paste equivalent values
into Community Cloud's Advanced settings.

- `PHARMLENS_ENABLE_LIVE_INFERENCE=true`: allows explicitly enabled configured providers.
- `PHARMLENS_ENABLE_LIVE_SOURCES=true`: optional NCBI PubChem / PubMed calls.
- `PHARMLENS_ENABLE_TRACING=true` and `LANGSMITH_API_KEY`: enable traces after user opts in.
- `LANGSMITH_PROJECT="pharmlens-public-demo"`: project grouping.

The app has per-session live-model and trace caps of 20 turns, not a global
account spending cap. A public app with server keys is subject to abuse; keep
public deployments in offline mode or add appropriate authentication and
server-side rate limits. LangSmith Developer pricing includes an allowance
and can charge overage; enforce your account limits.
Only use public demo examples; do not send personal medical data, unpublished
research or private company data to free models, public Streamlit or tracing.

## Deploy to Streamlit Community Cloud

1. Create a new GitHub repository, e.g. `pharmlens-ai`.
2. Upload/commit the **contents** of this folder (including `.streamlit/config.toml`).
   Do not commit real secrets.
3. Go to https://share.streamlit.io, choose **Create app**, select your GitHub repo
   and branch, set main file to `app.py`, and choose Python 3.12 if available.
4. Initially deploy with no secrets (offline). Optionally configure a free-only
   provider and LangSmith in Advanced settings; verify your account's limits.
5. Open the app; try the sequence under "Interview demo". If requirements fail,
   review the Cloud build logs and choose a compatible Python environment.

[Streamlit secrets guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management)
 · [Cloud status/limitations](https://docs.streamlit.io/deploy/streamlit-community-cloud/status)

## Interview demo

1. **Research chat:** "What is diabetes?" then "What are its symptoms?" Show preserved topic.
2. **Medical evidence:** choose high blood pressure; inspect official source links.
3. **Symptoms:** ask a general hypothetical symptom question about headache. Explain the non-diagnostic boundary.
4. **Molecular library:** inspect aspirin; rotate the 3D conformer and view the PubChem CID and identity checks. The 3D viewer loads 3Dmol.js from the jsDelivr CDN, so the browser needs access to it.
5. **Identity comparison:** view three documented medicines in parallel without ranking or therapeutic claims.
6. **Evaluation:** run the 30-case test set; show expected and observed routes, provenance checks, latency, and CSV.
7. **Monitoring:** inspect root run ID, routing, explicit tool calls and latency. If configured, locate the run in LangSmith.
8. Show that unsupported requests abstain instead of producing invented data.

## Validation and limitations

- Reviewed public content is small and static (five topics); broaden only through
  reviewed source ingestion and domain governance. Unrecognized queries clarify.
- The rules and model classifier are a defense-in-depth *demonstration*, not a
  production-grade medical or biosecurity control. No actionable experimental
  tools or arbitrary chemistry are present in the architecture.
- Identity agreement (formula and mass, 0–2) is deterministic data consistency,
  not a calibrated probability or a clinical confidence score.
- The 30-case authored dataset tests routes, topic IDs and source contracts. It
  cannot establish medical accuracy, efficacy, safety, or generalization.
- Clinical research use would require independent clinical and security validation,
  audit requirements, data privacy agreements, appropriate access control and
  governed review. Live provider and trace access depend on each account.

## Interfaces and references

- LangGraph: https://docs.langchain.com/oss/python/langgraph/overview
- Persistence: https://docs.langchain.com/oss/python/langgraph/persistence
- Streaming: https://docs.langchain.com/langsmith/streaming
- LangSmith: https://docs.langchain.com/langsmith/trace-without-env-vars
- Pricing: https://www.langchain.com/pricing
- NCBI E-utilities: https://www.ncbi.nlm.nih.gov/books/NBK25501/
- PubChem PUG REST: https://pubchem.ncbi.nlm.nih.gov/pug_rest/PUG_REST.html
- Medical and molecular source URLs are in `catalog.py` and each output.
