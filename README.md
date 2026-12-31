# PharmLens AI

**Traceable intelligence for pharmaceutical research.**
Explore reviewed medical evidence, molecular structures and documented synthesis routes in one workspace, with every answer auditable from source to conclusion.

![Python](https://img.shields.io/badge/python-3.12-blue) ![Streamlit](https://img.shields.io/badge/streamlit-1.69-ff4b4b) ![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-1c3c3c) ![Mode](https://img.shields.io/badge/default-offline%2C%20no%20API%20keys-087f80)

> **Status:** research-education prototype. Not a clinical, laboratory or manufacturing decision system. Use public, non-sensitive examples only.

---

## Why PharmLens

Researchers lose time reconciling three kinds of information: what the medical literature says, what a molecule actually is, and how it is made. General-purpose chatbots blur these together and cannot show their working.

PharmLens takes the opposite approach:

- **Answers are grounded, not generated.** Medical content comes from reviewed notes with source links. Chemistry is computed by RDKit. A language model, when enabled, only chooses which kind of question was asked.
- **Everything is traceable.** Each answer has an execution audit: routing, tool calls, validation and timing.
- **It knows its limits.** Requests to diagnose, rank medicines, prescribe or design new compounds are declined, and that behaviour is tested.
- **It works with no keys.** The default mode is fully offline and deterministic, so a deployment cannot spend anyone's money by accident.

## Features

| Tab | What it does |
|---|---|
| **Assistant** | Plain-language questions with follow-ups that keep the current topic |
| **Medical evidence** | Reviewed notes for five conditions, with source links |
| **Symptoms** | General symptom information; urgent phrasing triggers a prompt to seek care |
| **Molecules** | Interactive 3D structures; search PubChem by medicine name or molecular formula |
| **Comparison** | Formula, weight and consistency checks for the reviewed medicines, side by side |
| **Synthesis** | Documented routes with RDKit-verified atom balance and atom economy |
| **Treatment evidence** | Official FDA label wording for a condition, plus links to systematic reviews and trials |
| **Evaluation** | 30 fixed regression cases run through the full workflow, with CSV export |
| **Monitoring** | Per-run routing, tool calls, validation and latency |
| **About** | In-app guide with examples and the platform's limits |

**Reviewed content:** 5 conditions (diabetes, high blood pressure, headache, COVID-19, common cold) and 3 medicines (aspirin, acetaminophen, ibuprofen).

## Quick start

Requires Python 3.12.

```bash
git clone https://github.com/learner-subodh/pharmlens-ai.git
cd pharmlens-ai
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Run the tests:

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

No API keys are needed. Live PubChem/FDA lookups, model inference and tracing are opt-in (see [Configuration](#configuration)).

## Architecture

```mermaid
flowchart TD
    UI[Streamlit UI] --> R[LangGraph supervisor]
    R -->|medical / symptoms| E[Reviewed evidence notes]
    R -->|molecule / comparison| M[Catalog + RDKit]
    R -->|out of scope / urgent / unclear| S[Decline or guidance]
    E --> V[Validate source contracts]
    M --> V
    S --> V
    V --> A[Stream verified answer sections]
    A --> UI
    UI --> X[Direct tools]
    X --> P[PubChem search + 3D model]
    X --> F[openFDA label wording]
    X --> Y[Synthesis routes + atom balance]
    R -.-> LS[LangSmith trace, opt-in]
```

**Design principles**

1. **Constrained routing.** The classifier proposes only a route and topic identifier. Graph code validates it and calls fixed tools. There is no shell, arbitrary URL fetching or free-form chemistry.
2. **Graceful degradation.** If the model fails, deterministic routing takes over. If live retrieval fails, the app uses labelled offline fixtures or says so.
3. **Computed, not claimed.** Formulas, weights, 3D conformers, atom balance and atom economy are calculated, never written by a model.
4. **Per-thread state.** The last safe topic is kept in memory for follow-ups. It is ephemeral and is not a medical record.

### Project structure

```
app.py            Streamlit UI and navigation
engine.py         LangGraph workflow, validation, answer streaming
policy.py         Routing rules and safety boundaries
catalog.py        Reviewed topics, medicines and source links
scientific.py     RDKit identity checks and 3D rendering
lookup.py         PubChem search by name or formula
evidence.py       openFDA label wording lookup
synthesis.py      Documented routes, atom balance, atom economy
about.py          In-app guide
evaluation.py     30-case regression suite
providers.py      Opt-in OpenAI-compatible model adapters
tests/            Platform, UI, evidence and synthesis tests
```

## Quality and testing

- **Unit and integration tests** cover routing, safety boundaries, source contracts, provider fallback and live-source failure.
- **Headless UI tests** click through the real `app.py` for every tab, including repeated actions in one session.
- **Chemistry is verified, not asserted:** every synthesis step and net reaction must balance atom for atom, and each route must end at the catalog structure.
- **30-case regression suite** checks routes, topic IDs, source contracts and refusals. It tests the software only. It cannot show medical accuracy, efficacy or safety.
- **Browser checks** confirm the 3D viewers render without console errors.

## Configuration

Offline mode needs no configuration. To enable optional features, set these in `.streamlit/secrets.toml` locally (ignored by Git) or in Streamlit Community Cloud under **Settings → Secrets**:

| Setting | Effect |
|---|---|
| `PHARMLENS_ENABLE_LIVE_SOURCES = true` | PubChem search, PubMed records and FDA label lookup |
| `PHARMLENS_ENABLE_LIVE_INFERENCE = true` | Allows a model provider (with its API key) to classify questions |
| `PHARMLENS_ENABLE_TRACING = true` and `LANGSMITH_API_KEY` | LangSmith traces, after the user opts in |

`.streamlit/secrets.example.toml` is a template.

### Optional model providers

The model only classifies the question type. Medical text always comes from reviewed notes.

| Provider | Default model | Key |
|---|---|---|
| Groq | `openai/gpt-oss-20b` | `GROQ_API_KEY` |
| Google AI Studio | `gemini-3.1-flash-lite` | `GEMINI_API_KEY` |
| OpenRouter | `openrouter/free` | `OPENROUTER_API_KEY` |
| Cerebras (trial) | `gpt-oss-120b` | `CEREBRAS_API_KEY` |

Model names and free quotas change. Confirm limits in your provider's console and disable billing if you want a hard cap. A provider must also be ticked as free-tier in the sidebar before it is used, and there is no automatic paid fallback.

## Deployment (Streamlit Community Cloud)

1. Push the contents of this folder to a GitHub repository (keep it **private** while testing).
2. At [share.streamlit.io](https://share.streamlit.io), choose **Create app**, select the repo and branch, and set the main file to `app.py`.
3. Under **Advanced settings**, choose **Python 3.12**. Leave Secrets empty for the offline demo.
4. After it deploys, add secrets one at a time and re-test.

> **Public deployments:** the 20-turn cap is per session, not a global spending limit. If you add server-side API keys, add authentication and rate limits, or keep the app offline.

## Security and privacy

- Do not enter patient data, unpublished research or confidential company information.
- Secrets live only in Streamlit Secrets or a local ignored file, never in the repository.
- Compound search and label lookup validate input before building any request.
- The rule-based and model-based routing is a defence-in-depth **demonstration**, not a production biosecurity control.

## Scope and limitations

- **Does not** diagnose, recommend doses or treatments, rank medicines, or say which is best for a disease. That needs clinical trials and clinicians.
- **Does not** generate or optimise new molecules or design experiments. Synthesis views cover only the three reviewed medicines, at overview level, with no quantities or procedures.
- Reviewed medical content is small (five topics). Unrecognised questions ask the user to choose a supported topic.
- Atom economy measures route design efficiency only, not yield, cost or safety.
- PubChem matches are not necessarily approved medicines, and FDA label wording does not indicate which medicine is better.
- Production research use would need independent scientific, clinical and security validation, access control and governed review.

## Roadmap

- [ ] Reviewed-source ingestion pipeline to broaden medical coverage
- [ ] More verified synthesis routes, each with chemist sign-off
- [ ] Authentication and server-side rate limiting
- [ ] Persistent audit log export

## References

- [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) · [LangSmith](https://docs.langchain.com/langsmith/trace-without-env-vars)
- [RDKit](https://www.rdkit.org/docs/) · [PubChem PUG REST](https://pubchem.ncbi.nlm.nih.gov/docs/pug-rest) · [NCBI E-utilities](https://www.ncbi.nlm.nih.gov/books/NBK25501/) · [openFDA drug labels](https://open.fda.gov/apis/drug/label/)
- Medical and molecular source URLs are listed in `catalog.py` and shown with each answer.
