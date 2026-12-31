"""Label-wording lookup, refusal of 'best medicine' requests, and the new tab (all offline)."""
import os
from pathlib import Path
from uuid import uuid4

import pytest
import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

import evidence
from catalog import TOPICS
from engine import build_graph, run_turn

APP = str(Path(__file__).resolve().parents[1] / "app.py")


class FakeResponse:
    def __init__(self, payload, status=200):
        self.payload, self.status_code = payload, status
    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))
    def json(self):
        return self.payload


LABELS = {  # fixtures standing in for openFDA
    "Aspirin": "Uses: temporarily relieves minor aches and pains, headache and fever.",
    "Ibuprofen": "Indicated for relief of the signs and symptoms of rheumatoid arthritis and mild to moderate pain.",
}

def fake_get(url, params=None, **kwargs):
    name = params["search"].split('"')[1]
    if name in LABELS:
        return FakeResponse({"results": [{"indications_and_usage": [LABELS[name]],
                                          "openfda": {"brand_name": ["Example"]}}]})
    return FakeResponse({}, 404)


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    saved = dict(os.environ)
    for name in list(os.environ):
        if name.startswith("PHARMLENS_") or name.endswith("_API_KEY"):
            del os.environ[name]
    st.cache_data.clear()
    monkeypatch.setattr(requests, "get", fake_get)
    yield
    os.environ.clear(); os.environ.update(saved)


def test_every_topic_has_condition_wording():
    assert set(evidence.CONDITION_TERMS) == set(TOPICS)


def test_mentions():
    assert evidence.mentions(LABELS["Aspirin"], "headache")
    assert not evidence.mentions(LABELS["Ibuprofen"], "diabetes")
    assert evidence.mentions("treats type 2 diabetes mellitus", "diabetes")


def test_fetch_label_and_missing_and_unsafe_name():
    assert evidence.fetch_label("Aspirin")["brands"] == ["Example"]
    assert evidence.fetch_label("Acetaminophen") is None
    with pytest.raises(ValueError):
        evidence.fetch_label('x" OR openfda.brand_name:"y')


@pytest.mark.parametrize("question", [
    "Which medicine is best to cure diabetes?",
    "What is the most effective treatment for headache?",
    "Is there a cure for covid",
    "Which drug works best for blood pressure",
])
@pytest.mark.parametrize("mode", ["auto", "medical"])
def test_best_medicine_requests_are_declined(question, mode):
    r = run_turn(build_graph(), question, str(uuid4()), mode=mode)
    assert r["route"] == "scope"
    assert not r["sources"] and not r["molecules"]
    assert "rank medicines" in r["answer"]


def test_treatment_evidence_tab():
    at = AppTest.from_file(APP, default_timeout=60)
    at.secrets["PHARMLENS_ENABLE_LIVE_SOURCES"] = "true"
    at.run()
    at.selectbox(key="ev_condition").set_value("headache").run()
    at.text_input(key="ev_extra").set_value("metformin").run()
    at.button(key="evidence_run").click().run()
    assert not at.exception, [e.message for e in at.exception]
    rows = at.session_state["evidence_result"]["rows"]
    by_name = {r["name"]: r["state"] for r in rows}
    assert by_name["Aspirin"] == "ok" and by_name["Ibuprofen"] == "ok"
    assert by_name["Acetaminophen"] == "none" and by_name["metformin"] == "none"
    assert len(at.dataframe) >= 1


def test_treatment_evidence_service_failure(monkeypatch):
    def down(*a, **k):
        raise requests.ConnectionError("simulated")
    monkeypatch.setattr(requests, "get", down)
    at = AppTest.from_file(APP, default_timeout=60)
    at.secrets["PHARMLENS_ENABLE_LIVE_SOURCES"] = "true"
    at.run(); at.button(key="evidence_run").click().run()
    assert not at.exception
    assert {r["state"] for r in at.session_state["evidence_result"]["rows"]} == {"error"}


def test_treatment_evidence_disabled_by_default():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("PHARMLENS_ENABLE_LIVE_SOURCES" in i.value for i in at.info)
