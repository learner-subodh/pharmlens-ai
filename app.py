"""PharmLens AI — Streamlit Community Cloud entry point.

Run: streamlit run app.py
For public demos, use defaults (offline, no external traces). Keys are server-side.
"""
import os
import time
from uuid import uuid4
import pandas as pd
import streamlit as st

from catalog import TOPICS, COMPOUNDS, REVIEWED
from providers import PROVIDERS, make_llm
from engine import build_graph, run_turn
from evaluation import evaluate, metrics
from about import render_about
from evidence import render_evidence
from lookup import render_search
from synthesis import render_synthesis
from scientific import (
    drawing_png,
    molecule_3d_html
)

st.set_page_config(page_title="PharmLens AI", page_icon="🔬", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
:root { --ink:#0f2a37; --teal:#087f80; --line:#dbe8e9; --mist:#f4f8f8; --muted:#5b747c; }
html, body, [class*="css"] {font-feature-settings:"cv11","ss01";}
.block-container {padding-top:4rem; padding-bottom:3rem; max-width:1280px;}
header[data-testid="stHeader"] {background:rgba(255,255,255,.85); backdrop-filter:blur(6px);}
/* Sidebar */
[data-testid="stSidebar"] {border-right:1px solid var(--line);}
[data-testid="stSidebar"] .block-container {padding-top:1.2rem;}
.brand {display:flex; align-items:center; gap:10px; margin-bottom:2px;}
.brand-mark {width:34px; height:34px; border-radius:9px; display:flex; align-items:center;
    justify-content:center; background:linear-gradient(135deg,#123744,#087f80); font-size:18px;}
.brand-name {font-weight:700; font-size:1.15rem; letter-spacing:-.02em; color:var(--ink);}
.brand-tag {color:var(--muted); font-size:.8rem; margin:0 0 4px 44px;}
.side-title {text-transform:uppercase; letter-spacing:.1em; font-size:.68rem; font-weight:700;
    color:var(--muted); margin:6px 0 2px;}
/* Hero */
.lens-hero {padding:30px 34px; background:linear-gradient(115deg,#0f2f3b 0%,#115259 60%,#13787a 100%);
    border-radius:18px; color:#f6fbfc; margin-bottom:18px; box-shadow:0 12px 30px #0f2a3722;}
.lens-label {text-transform:uppercase; letter-spacing:.14em; font-size:.68rem; color:#9fded8; font-weight:700; margin-bottom:10px;}
.lens-hero h1 {font-size:1.95rem; margin:0; line-height:1.2; font-weight:700; letter-spacing:-.03em; color:#fff;}
.lens-hero p {margin:.7rem 0 0; color:#d5eeee; font-size:1rem; line-height:1.6; max-width:760px;}
.chips {display:flex; flex-wrap:wrap; gap:8px; margin-top:18px;}
.chip {padding:5px 12px; border-radius:999px; background:#ffffff1a; border:1px solid #ffffff33;
    color:#e8f7f6; font-size:.78rem; font-weight:550;}
/* Metrics */
[data-testid="stMetric"] {background:#fff; border:1px solid var(--line); border-radius:14px; padding:14px 18px;
    box-shadow:0 1px 2px #0f2a3710;}
[data-testid="stMetricLabel"] {color:var(--muted); font-size:.8rem;}
[data-testid="stMetricValue"] {font-size:1.55rem; font-weight:650; color:var(--ink); letter-spacing:-.02em;}
/* Tabs */
.stTabs [data-baseweb="tab-list"] {gap:4px; border-bottom:1px solid var(--line); flex-wrap:wrap;}
.stTabs [data-baseweb="tab"] {padding:10px 14px; font-weight:600; font-size:.9rem; border-radius:8px 8px 0 0; color:var(--muted);}
.stTabs [aria-selected="true"] {color:var(--teal);}
.stTabs [data-baseweb="tab-highlight"] {background-color:var(--teal); height:3px;}
/* Content */
[data-testid="stHeading"] h2, h2 {letter-spacing:-.03em; font-weight:700; color:var(--ink);}
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {border-radius:10px; font-weight:600;}
[data-testid="stExpander"] {border:1px solid var(--line); border-radius:12px;}
[data-testid="stDataFrame"] {border:1px solid var(--line); border-radius:10px;}
[data-testid="stChatMessage"] {border:1px solid var(--line); border-radius:14px; background:#fff;}
.site-footer {color:var(--muted); font-size:.8rem; text-align:center; padding:6px 0 0;}
</style>
""", unsafe_allow_html=True)

# Import a small allowlist of owner-managed secrets. Never print keys.
SECRET_KEYS = [p.key_env for p in PROVIDERS.values()] + [
    "LANGSMITH_API_KEY", "LANGSMITH_PROJECT", "LANGSMITH_ENDPOINT",
    "PHARMLENS_ENABLE_LIVE_INFERENCE", "PHARMLENS_ENABLE_LIVE_SOURCES",
    "PHARMLENS_ENABLE_TRACING",
] + [f"PHARMLENS_{p.upper()}_MODEL" for p in PROVIDERS]
for key in SECRET_KEYS:
    try:
        if key in st.secrets:
            os.environ[key] = str(st.secrets[key])
    except (FileNotFoundError, KeyError):
        pass

def flag(name):
    return os.getenv(name, "").lower() in ("true", "1", "yes")

st.session_state.setdefault("history", [])
st.session_state.setdefault("last", {})
st.session_state.setdefault("thread_id", str(uuid4()))
st.session_state.setdefault("live_turns", 0)
st.session_state.setdefault("traced_turns", 0)
st.session_state.setdefault("eval", [])
MAX_LIVE_TURNS = 20
MAX_HISTORY = 20

with st.sidebar:
    st.markdown('<div class="brand"><div class="brand-mark">🔬</div><div class="brand-name">PharmLens AI</div></div>'
                '<div class="brand-tag">Evidence-based research workspace</div>', unsafe_allow_html=True)
    st.divider()
    st.markdown('<div class="side-title">Data and inference</div>', unsafe_allow_html=True)
    enable_inference = flag("PHARMLENS_ENABLE_LIVE_INFERENCE")
    available = ["offline"] + [k for k,p in PROVIDERS.items() if enable_inference and os.getenv(p.key_env)]
    provider = st.selectbox("Inference", options=available,
                            format_func=lambda k:"Offline · no API required" if k == "offline" else PROVIDERS[k].label)
    paid_guard = True
    if provider != "offline":
        paid_guard = st.checkbox("Use only verified free-tier quota", value=False)
        st.caption("The workspace owner must disable billing and enforce account limits.")
        if provider == "cerebras":
            st.caption("Cerebras is a limited trial, not a permanent no-payment free tier.")
    live_sources = st.checkbox("Live public-source lookup", value=False,
                               disabled=not flag("PHARMLENS_ENABLE_LIVE_SOURCES"))
    trace = st.checkbox("Send traces to LangSmith", value=False,
                        disabled=not (flag("PHARMLENS_ENABLE_TRACING") and bool(os.getenv("LANGSMITH_API_KEY"))))
    if trace:
        st.caption("Prompts and tool outputs may be stored by LangSmith. Public examples only.")
    st.divider()
    st.markdown('<div class="side-title">Conversation</div>', unsafe_allow_html=True)
    st.text("Thread " + st.session_state.thread_id[:8])
    st.caption(f"Live inference turns: {st.session_state.live_turns}/{MAX_LIVE_TURNS}")
    if st.button("New conversation", width="stretch"):
        st.session_state.thread_id = str(uuid4())
        st.session_state.history = []
        st.session_state.last = {}
        st.session_state.pop("graph", None)
        st.session_state.pop("graph_signature", None)
        st.rerun()
    st.divider()
    st.caption("Use public, non-sensitive examples only. This is not a clinical or laboratory decision system.")

# Graph instance stays in this session only. Selecting a provider/source mode resets
# checkpoint memory explicitly; visible history is preserved but cannot influence it.
model_override = os.getenv(f"PHARMLENS_{provider.upper()}_MODEL", "")
effective_provider = provider if paid_guard else "offline"
if st.session_state.live_turns >= MAX_LIVE_TURNS:
    effective_provider = "offline"
    st.sidebar.warning("Session inference cap reached; using offline mode.")
configuration = (effective_provider, model_override, bool(live_sources))
if st.session_state.get("graph_signature") != configuration:
    if "graph_signature" in st.session_state:
        st.session_state.thread_id = str(uuid4())
        st.info("Source/inference settings changed; the graph began a fresh memory thread.")
    try:
        llm, provider_label = make_llm(effective_provider, model_override, confirmed_free=paid_guard)
        st.session_state["graph"] = build_graph(llm, live_sources=bool(live_sources))
        st.session_state["provider_label"] = provider_label
        st.session_state["graph_signature"] = configuration
    except Exception as exc:
        st.warning(f"Provider unavailable ({type(exc).__name__}); using offline graph.")
        st.session_state["graph"] = build_graph(live_sources=bool(live_sources))
        st.session_state["provider_label"] = "Offline fallback"
        st.session_state["graph_signature"] = configuration

st.markdown("""
<div class="lens-hero">
  <div class="lens-label">PharmLens AI &nbsp;·&nbsp; Research demonstration</div>
  <h1>Medical and Molecular Evidence Workspace</h1>
  <p>Review sourced health information, examine molecular structures and see
  exactly how every answer was produced.</p>
  <div class="chips"><span class="chip">Reviewed public sources</span>
  <span class="chip">Computed chemistry</span><span class="chip">Full audit trail</span></div>
</div>
""", unsafe_allow_html=True)

header = st.columns([1.5, 1, 1, 1])
header[0].metric("Inference", st.session_state.provider_label.split(" · ")[0])
header[1].metric("Medical topics", len(TOPICS))
header[2].metric("Reviewed medicines", len(COMPOUNDS))
header[3].metric("Tracing", "Opted in" if trace else "Local")
st.caption("Answers are drawn from reviewed notes and public records, not written by a language model.")

TABS = ("Assistant", "Medical evidence", "Symptoms", "Molecules", "Comparison",
        "Synthesis", "Treatment evidence", "Evaluation", "Monitoring", "About")
tabs = st.tabs(TABS)

def link_sources(sources):
    if not sources:
        return
    with st.expander(f"Evidence sources ({len(sources)})", expanded=True):
        for i, src in enumerate(sources, 1):
            st.markdown(f"**[{i}] [{src['title']}]({src['url']})**")
            st.caption(src["note"])

# ============================================================
# Interactive 3D Molecular Rendering — Streamlit
# ============================================================

def render_molecules(rows, view_key, comparison=False):
    """
    Render existing documented molecular identities as
    interactive 3D structures inside Streamlit.

    Supports:
    - Single-molecule inspection
    - Side-by-side molecular comparison
    - Multiple visualization representations
    - Mouse-controlled rotation and zoom
    """

    if not rows:
        return

    # --------------------------------------------------------
    # User-selectable molecular representation
    # --------------------------------------------------------

    style = st.selectbox(
        "3D visualization style",
        options=[
            "ball_stick",
            "stick",
            "sphere"
        ],
        format_func=lambda x: {
            "ball_stick": "Ball and stick",
            "stick": "Stick representation",
            "sphere": "Sphere representation"
        }[x],
        # One widget per rendered result: the same molecule can appear in
        # chat history and in its own tab during a single script run.
        key=f"molecule_style_{view_key}"
    )

    st.caption(
        "Interactive 3D viewer · "
        "Drag to rotate · "
        "Scroll to zoom · "
        "Right-drag to translate"
    )

    # --------------------------------------------------------
    # Comparison mode
    # --------------------------------------------------------

    if comparison:

        columns = st.columns(len(rows))

        for col, row in zip(columns, rows):

            with col:

                st.markdown(f"### {row['name']}")

                try:
                    html = molecule_3d_html(
                        key=row["key"],
                        width="100%",
                        height=310,
                        style=style,
                        background="white"
                    )

                    # Interactive HTML/JavaScript viewport.
                    st.iframe(html, height=325)

                except Exception as exc:

                    st.warning(
                        "3D visualization unavailable. "
                        "Displaying the existing 2D structure."
                    )

                    st.image(
                        drawing_png(row["key"]),
                        width="stretch"
                    )

                    st.caption(type(exc).__name__)

                st.caption(
                    f"PubChem CID {row['cid']} · "
                    f"{row['status']}"
                )

                st.metric(
                    "Molecular weight",
                    f"{row['weight']:.2f} g/mol"
                )

                st.write(f"**{row['formula']}**")

        # Preserve the original comparison table.
        table = [
            {
                "Compound": r["name"],
                "Formula": r["formula"],
                "Class": r["class"],
                "MW (g/mol)": r["weight"],
                "Heavy atoms": r.get("heavy_atoms"),
                "RDKit / fixture agreement": (
                    f"{r['identity_consistency']}/2"
                    if r.get("identity_consistency") is not None
                    else "Unavailable"
                ),
                "PubChem lookup": r["status"]
            }
            for r in rows
        ]

        st.dataframe(
            pd.DataFrame(table),
            hide_index=True,
            width="stretch"
        )

        st.caption(
            "3D coordinates are computationally generated. "
            "The structures are shown for identity interpretation, "
            "not therapeutic ranking or efficacy prediction."
        )

    # --------------------------------------------------------
    # Single-molecule inspection mode
    # --------------------------------------------------------

    else:

        row = rows[0]

        left, right = st.columns([1.15, 1])

        with left:

            try:

                html = molecule_3d_html(
                    key=row["key"],
                    width="100%",
                    height=430,
                    style=style,
                    background="white"
                )

                st.iframe(html, height=445)

                st.caption(
                    "Interactive 3D conformer generated "
                    "from the documented molecular identity."
                )

            except Exception as exc:

                st.warning(
                    "3D visualization unavailable. "
                    "Displaying the existing 2D structure."
                )

                st.image(
                    drawing_png(row["key"]),
                    width="stretch"
                )

                st.caption(type(exc).__name__)

        with right:

            st.subheader(row["name"])

            st.write(row["note"])

            st.metric(
                "Molecular formula",
                row["formula"]
            )

            st.metric(
                "Molecular weight",
                f"{row['weight']:.2f} g/mol"
            )

            st.caption(
                f"CID {row['cid']} · "
                f"{row['class']} · "
                f"{row['status']}"
            )

            st.markdown(
                (
                    f"**RDKit identity agreement:** "
                    f"{row['identity_consistency']}/2"
                )
                if row.get("identity_consistency") is not None
                else "**RDKit checks unavailable**"
            )

            st.caption(
                "The displayed geometry is a modelled "
                "conformer, not an experimentally verified "
                "biological conformation."
            )

            with st.expander("Identity representation"):

                st.code(
                    row["smiles"],
                    language=None
                )

                st.caption(
                    "Graph notation of the existing molecule."
                )

def event_label(event):
    if event["kind"] == "route":
        return f"Route · {event['route']} / {event['topic'] or 'no topic'} ({event['origin']})"
    name = event.get("name", "")
    status = event.get("status", "")
    args = event.get("args", {})
    detail = " · " + ", ".join(f"{k}={v}" for k, v in args.items()) if args else ""
    ms = f" · {event['ms']} ms" if "ms" in event else ""
    error = f" · {event['error']}" if "error" in event else ""
    return f"{name} · {status}{detail}{ms}{error}"

def audit_events(events):
    rows = [{"Event":event_label(e), "Kind":e["kind"]} for e in events if e["kind"] != "answer"]
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

def render_result(result, where, show_answer=True, show_audit=True, show_3d=True):
    if show_answer:
        st.markdown(result["answer"])
    if result["molecules"]:
        if show_3d:
            render_molecules(result["molecules"], f"{where}_{result['run_id']}",
                             comparison=result["route"] == "comparison")
        else:
            st.caption("3D view is shown for the latest answer only (browsers limit live 3D canvases).")
    link_sources(result["sources"])
    if result["related"]:
        with st.expander("Related PubMed review records · metadata, not medical evidence"):
            for rec in result["related"]:
                st.markdown(f"- [{rec['title']}]({rec['url']})")
                st.caption(f"{rec['journal']} · {rec['year']}")
    if show_audit:
        with st.expander(f"Execution audit · {result['latency_ms']} ms"):
            audit_events(result["events"])
            st.caption("Run ID: "+result["run_id"] + (" · LangSmith tracing requested" if result["tracing_requested"] else " · Local only"))

def execute(question, mode, location):
    q = str(question).strip()
    if not q:
        st.warning("Enter a public educational question.")
        return None
    if len(q) > 1500:
        st.warning("Limit the query to 1,500 characters.")
        return None
    # No API calls on repeat UI renders. State changes only on explicit submit.
    timeline = []
    answer_box = st.empty()
    timeline_box = st.empty()
    parts = []
    def receive(event):
        if event["kind"] == "answer":
            parts.append(event["text"])
            answer_box.markdown("".join(parts))
        else:
            timeline.append(event_label(event))
            timeline_box.caption("  →  ".join(timeline[-4:]))
    # Traces consume account quota; cap across this UI session and do not trace
    # the regression suite by default. Account-wide cap must be configured separately.
    trace_this = bool(trace and st.session_state.traced_turns < MAX_LIVE_TURNS)
    if trace_this:
        st.session_state.traced_turns += 1
    if effective_provider != "offline":
        st.session_state.live_turns += 1
    try:
        result = run_turn(st.session_state.graph, q, st.session_state.thread_id, mode,
                          trace=trace_this, on_event=receive)
    except Exception as exc:
        st.error(f"Workflow interrupted ({type(exc).__name__}). Retry in offline mode.")
        return None
    timeline_box.empty()
    answer_box.empty()
    st.session_state.history.append({"question": q, "result": result, "location": location})
    st.session_state.history = st.session_state.history[-MAX_HISTORY:]
    st.session_state.last[location] = result
    return result

with tabs[0]:
    st.subheader("Assistant")
    st.caption("Ask about a supported health topic or medicine. Follow-up questions keep the current subject.")
    recent = st.session_state.history[-8:]
    for index, item in enumerate(recent):
        latest = index == len(recent) - 1
        with st.chat_message("user"):
            st.write(item["question"])
        with st.chat_message("assistant"):
            st.markdown(item["result"]["answer"])
            with st.expander("Evidence and audit", expanded=latest):
                render_result(item["result"], "chat", show_answer=False, show_3d=latest)
    with st.form("chat_form", clear_on_submit=True):
        q = st.text_area("Ask a public research question", placeholder="What is diabetes? Then ask: What are its symptoms?",
                         max_chars=1500, height=88)
        submitted = st.form_submit_button("Run research assistant", type="primary")
    if submitted:
        with st.chat_message("user"):
            st.write(q)
        with st.chat_message("assistant"):
            result = execute(q, "auto", "chat")
            if result:
                render_result(result, "chat")

with tabs[1]:
    st.subheader("Medical evidence")
    st.caption(f"Reviewed index · {REVIEWED}. Optional live PubMed review metadata for selected topics.")
    selected = st.selectbox("Reviewed topic", list(TOPICS), format_func=lambda key: TOPICS[key]["label"], key="medical_topic")
    question = st.text_input("Question", value="", placeholder="Ask a general question about the topic", key="medical_q", max_chars=1500)
    if st.button("Retrieve evidence", type="primary", key="medical_run"):
        # Do not rewrite or silently drop the user's requested action.
        result = execute(question or f"Explain {TOPICS[selected]['label']}", "medical", "medical")
        if result:
            render_result(result, "medical")
    elif "medical" in st.session_state.last:
        render_result(st.session_state.last["medical"], "medical")
    else:
        st.info("Select a topic and retrieve evidence to see citations and the tool timeline.")

with tabs[2]:
    st.subheader("Symptom information")
    st.warning("Not a diagnostic tool. Do not enter personal medical records or identifying details. Current emergency symptoms require urgent professional help.")
    q = st.text_area("Public or hypothetical symptom question", placeholder="What symptoms are commonly associated with high blood pressure?",
                     key="symptom_q", max_chars=1500, height=100)
    if st.button("Retrieve education", key="symptom_run", type="primary"):
        result = execute(q, "symptoms", "symptoms")
        if result:
            render_result(result, "symptoms")
    elif "symptoms" in st.session_state.last:
        render_result(st.session_state.last["symptoms"], "symptoms")

with tabs[3]:
    st.subheader("Molecular structures")
    st.caption("Examine a reviewed medicine, or search PubChem for another compound.")
    key = st.selectbox("Documented medicine", list(COMPOUNDS), format_func=lambda k: COMPOUNDS[k]["name"], key="compound")
    if st.button("Inspect molecular identity", key="molecule_run", type="primary"):
        result = execute(f"Show {COMPOUNDS[key]['name']} molecular structure", "molecule", "molecule")
        if result:
            render_result(result, "molecule")
    elif "molecule" in st.session_state.last:
        render_result(st.session_state.last["molecule"], "molecule")
    render_search(flag("PHARMLENS_ENABLE_LIVE_SOURCES"))

with tabs[4]:
    st.subheader("Compound comparison")
    st.caption("Compare three reviewed medicines side by side. This is a description, not a ranking or recommendation.")
    if st.button("Compare documented identities", key="compare_run", type="primary"):
        result = execute("Compare aspirin, acetaminophen and ibuprofen", "comparison", "comparison")
        if result:
            render_result(result, "comparison")
    elif "comparison" in st.session_state.last:
        render_result(st.session_state.last["comparison"], "comparison")

with tabs[5]:
    render_synthesis()

with tabs[6]:
    render_evidence(flag("PHARMLENS_ENABLE_LIVE_SOURCES"))

with tabs[7]:
    st.subheader("System evaluation")
    st.caption("Runs 30 fixed test questions through the full workflow, offline, and checks routing, "
               "sources and safe refusals. It tests the software only, not drug efficacy or clinical accuracy.")
    with st.expander("What these tests cannot show"):
        st.markdown(
            "- They cannot show which medicine works best. That needs clinical trials and systematic reviews.\n"
            "- Requests to rank medicines or find a cure are tested only to confirm the app **declines** them.\n"
            "- The **Treatment evidence** tab reports label wording from public FDA records, not effectiveness.")
    if st.button("Run 30-case regression suite", type="primary", key="eval_run"):
        progress = st.progress(0, text="Running test cases")
        start = time.monotonic()
        st.session_state.eval = evaluate(trace=False,
            on_progress=lambda i,n: progress.progress(i/n, text=f"Running case {i}/{n}"))
        progress.empty()
        st.success(f"Suite completed in {time.monotonic()-start:.1f} seconds.")
    if st.session_state.eval:
        rows = st.session_state.eval
        report = metrics(rows)
        c = st.columns(4)
        c[0].metric("Cases", report["cases"])
        c[1].metric("Pass rate", f"{report['pass_rate']:.0%}")
        c[2].metric("Route match", f"{report['route_accuracy']:.0%}")
        c[3].metric("Source contract", f"{report['source_contract_rate']:.0%}")
        data = pd.DataFrame(rows)
        summary = data.groupby("expected_route")["passed"].agg(["sum", "count"]).rename(columns={"sum":"Passed", "count":"Cases"})
        st.bar_chart(summary)
        st.dataframe(data, hide_index=True, width="stretch")
        st.download_button("Download regression results", data.to_csv(index=False).encode(), "pharmlens_evaluation.csv", "text/csv")
        st.caption("Fixtures were authored for this prototype; metrics are examples of regression coverage, not independent validation or efficacy proof.")

with tabs[8]:
    st.subheader("Activity monitoring")
    st.caption("Structured local events always remain visible. LangSmith traces are opt-in and require a server-side API key.")
    st.link_button("Open LangSmith", "https://smith.langchain.com/")
    if st.session_state.history:
        history = st.session_state.history
        stats = pd.DataFrame([{"Run ID":x["result"]["run_id"], "Route":x["result"]["route"],
                               "Latency (ms)":x["result"]["latency_ms"], "Trace requested":x["result"]["tracing_requested"]}
                              for x in history])
        c = st.columns(3)
        c[0].metric("Recent turns", len(stats))
        c[1].metric("Median latency", f"{stats['Latency (ms)'].median():.0f} ms")
        c[2].metric("Traced (requested)", int(stats["Trace requested"].sum()))
        st.dataframe(stats, hide_index=True, width="stretch")
        selected = st.selectbox("Inspect run", range(len(history)),
            format_func=lambda i: f"{i+1} · {history[i]['result']['route']} · {history[i]['result']['run_id'][:8]}")
        audit_events(history[selected]["result"]["events"])
    else:
        st.info("Run a research question to populate monitoring.")
    st.caption("A requested trace is not proof of delivery; confirm the run ID in your LangSmith project.")

with tabs[9]:
    render_about()

st.divider()
st.markdown('<div class="site-footer">PharmLens AI · For research education only · Not for clinical or laboratory decisions.</div>', unsafe_allow_html=True)
