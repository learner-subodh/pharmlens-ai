"""Official label wording for a medicine and condition (openFDA).

This reports what a regulator-approved label says. It does NOT rank medicines or
say which is best: that needs clinical trial evidence and professional judgement.
"""
import re
from urllib.parse import quote

import pandas as pd
import requests
import streamlit as st

from catalog import COMPOUNDS, TOPICS

OPENFDA = "https://api.fda.gov/drug/label.json"
NAME_OK = re.compile(r"[A-Za-z0-9][A-Za-z0-9 \-]{1,59}")
FIELDS = ("indications_and_usage", "purpose", "use")
CONDITION_TERMS = {
    "diabetes": r"diabet|glycemic",
    "hypertension": r"hypertens|blood pressure",
    "headache": r"headache|migraine",
    "covid": r"covid|sars-cov",
    "cold": r"common cold|\bcold\b|runny nose",
}


def mentions(text, topic):
    """True when the label text uses wording for this condition."""
    return bool(re.search(CONDITION_TERMS[topic], text or "", re.I))


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_label(name):
    """Return the first openFDA label with indication text, or None."""
    if not NAME_OK.fullmatch(name):
        raise ValueError("Enter a plain generic medicine name.")
    response = requests.get(OPENFDA, params={"search": f'openfda.generic_name:"{name}"',
                                             "limit": 5}, timeout=20)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    for item in response.json().get("results", []):
        for field in FIELDS:
            value = item.get(field)
            if value:
                text = " ".join(value) if isinstance(value, list) else str(value)
                brands = item.get("openfda", {}).get("brand_name", [])[:3]
                return {"text": text, "brands": brands, "updated": item.get("effective_time", "")}
    return None


def plain(text, limit=900):
    text = re.sub(r"\s+", " ", text).strip()[:limit]
    return re.sub(r"([\\`*_{}\[\]<>#|~$])", r"\\\1", text)


def links(medicine, topic):
    label = TOPICS[topic]["label"]
    term = quote(f"{medicine} AND {label} AND systematic[sb]")
    return (f"[Systematic reviews on PubMed](https://pubmed.ncbi.nlm.nih.gov/?term={term}) · "
            f"[Clinical trials registry](https://clinicaltrials.gov/search?cond={quote(label)}&intr={quote(medicine)})")


def render_evidence(enabled):
    st.subheader("Treatment evidence")
    st.caption("See which medicines have official label wording for a condition, with links to "
               "the trial and review literature. This is not a ranking and not medical advice.")
    if not enabled:
        st.info("This tab reads public FDA labels. The app owner can enable it with "
                "PHARMLENS_ENABLE_LIVE_SOURCES = true in Secrets.")
        return
    topic = st.selectbox("Condition", list(TOPICS), format_func=lambda k: TOPICS[k]["label"],
                         key="ev_condition")
    extra = st.text_input("Another medicine (generic name, optional)", key="ev_extra", max_chars=60,
                          placeholder="For example: metformin")
    if st.button("Check label wording", type="primary", key="evidence_run"):
        names = [c["name"] for c in COMPOUNDS.values()]
        if extra.strip():
            names.append(extra.strip())
        rows = []
        for name in sorted(set(names), key=str.lower):
            try:
                label = fetch_label(name)
                state = "ok" if label else "none"
            except ValueError:
                label, state = None, "invalid"
            except requests.RequestException:
                label, state = None, "error"
            rows.append({"name": name, "label": label, "state": state})
        st.session_state["evidence_result"] = {"topic": topic, "rows": rows}
    result = st.session_state.get("evidence_result")
    if not result:
        st.info("Choose a condition and check the label wording.")
        return
    shown = {"ok": None, "none": "No label found", "invalid": "Invalid name",
             "error": "FDA service unavailable"}
    table = []
    for row in result["rows"]:
        if row["state"] == "ok":
            says = "Yes" if mentions(row["label"]["text"], result["topic"]) else "No"
        else:
            says = shown[row["state"]]
        table.append({"Medicine": row["name"], "Label mentions this condition": says})
    st.markdown(f"**Condition: {TOPICS[result['topic']]['label']}**  ·  listed alphabetically")
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
    for row in result["rows"]:
        if row["state"] != "ok":
            continue
        with st.expander(f"{row['name']} · label excerpt"):
            st.markdown(plain(row["label"]["text"]))
            if row["label"]["brands"]:
                st.caption("Example brands: " + ", ".join(row["label"]["brands"]))
            st.markdown(links(row["name"], result["topic"]))
    st.caption("'Yes' means the label text uses wording for the condition. It does not mean "
               "the medicine is the best choice, and 'No' does not mean it is unsafe or useless.")
    with st.expander("Why is there no 'best medicine' ranking?"):
        st.markdown(
            "- A molecule's formula, weight or shape does not show whether it treats a disease.\n"
            "- Which medicine is best depends on the person: age, other conditions, other medicines, dose.\n"
            "- Real comparisons come from randomised trials and systematic reviews, and a clinician decides.")
