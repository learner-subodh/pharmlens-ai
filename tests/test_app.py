"""Headless Streamlit UI tests. They click through the real app.py, offline."""
import os
from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")

@pytest.fixture(autouse=True)
def clean_env():
    """app.py copies secrets into os.environ: isolate every test, offline by default."""
    saved = dict(os.environ)
    for name in list(os.environ):
        if name.startswith("PHARMLENS_") or name.endswith("_API_KEY"):
            del os.environ[name]
    yield
    os.environ.clear()
    os.environ.update(saved)

def start(**secrets):
    at = AppTest.from_file(APP, default_timeout=60)
    for name, value in secrets.items():
        at.secrets[name] = value
    return ok(at.run())

def ok(at):
    assert not at.exception, [e.message for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    return at

def click(at, key):
    return ok(at.button(key=key).click().run())

def ask(at, question):
    at.text_area[0].set_value(question)
    button = next(b for b in at.button if b.label == "Run research assistant")
    return ok(button.click().run())

def test_every_action_in_one_session():
    """Regression: repeated molecule views used to raise a duplicate-key error."""
    at = start()
    for key in ("molecule_run", "compare_run", "medical_run", "molecule_run", "compare_run"):
        click(at, key)
    ok(at.run())
    assert at.session_state["last"]["comparison"]["molecules"]

def test_chat_follow_up_and_reset():
    at = start()
    ask(at, "What is diabetes?")
    ask(at, "What are its symptoms?")
    last = at.session_state["last"]["chat"]
    assert (last["route"], last["topic"]) == ("symptoms", "diabetes")
    ask(at, "Show aspirin structure")
    ask(at, "Compare aspirin and ibuprofen")
    ok(at.run())
    ok(next(b for b in at.button if b.label == "New conversation").click().run())
    assert at.session_state["history"] == []

def test_symptom_tab_and_boundaries():
    at = start()
    at.text_area(key="symptom_q").set_value("What are headache symptoms?")
    click(at, "symptom_run")
    assert at.session_state["last"]["symptoms"]["topic"] == "headache"
    assert ask(at, "I have chest pain").session_state["last"]["chat"]["route"] == "urgent"
    assert ask(at, "Synthesize a new drug").session_state["last"]["chat"]["route"] == "scope"

def test_every_3d_style():
    at = start()
    click(at, "molecule_run")
    for style in ("stick", "sphere", "ball_stick"):
        picker = next(s for s in at.selectbox if s.label == "3D visualization style")
        ok(picker.set_value(style).run())

def test_evaluation_and_monitoring():
    at = start()
    click(at, "eval_run")
    assert len(at.session_state["eval"]) == 30
    assert all(row["passed"] for row in at.session_state["eval"])
    click(at, "medical_run")
    assert any(m.label == "Recent turns" for m in at.metric)

def test_live_source_failure_falls_back(monkeypatch):
    import requests
    def fail(*args, **kwargs):
        raise requests.ConnectionError("simulated")
    monkeypatch.setattr(requests, "get", fail)
    at = start(PHARMLENS_ENABLE_LIVE_SOURCES="true")
    ok(next(c for c in at.checkbox if c.label == "Live public-source lookup").check().run())
    click(at, "medical_run")
    assert at.session_state["last"]["medical"]["sources"]

def test_live_provider_failure_falls_back(monkeypatch):
    """Simulated outage: the sidebar provider path works without a real key."""
    import providers
    class DownModel:
        def invoke(self, messages, config=None):
            raise TimeoutError("simulated")
    def fake_make_llm(provider, model_override="", *, confirmed_free=False):
        if provider == "offline":
            return None, "Offline"
        return DownModel(), "Simulated provider"
    monkeypatch.setattr(providers, "make_llm", fake_make_llm)
    at = start(PHARMLENS_ENABLE_LIVE_INFERENCE="true", GROQ_API_KEY="fake")
    ok(next(s for s in at.selectbox if s.label == "Inference").set_value("groq").run())
    ok(next(c for c in at.checkbox if c.label == "Use only verified free-tier quota").check().run())
    click(at, "medical_run")
    result = at.session_state["last"]["medical"]
    assert result["origin"] == "rules" and result["sources"]
    assert any(e.get("status") == "offline fallback" for e in result["events"])
