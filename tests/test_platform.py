import json
from uuid import uuid4
import pytest
from langchain_core.messages import AIMessage
from catalog import COMPOUNDS
from engine import build_graph, run_turn
from evaluation import evaluate, metrics
from policy import validate_route, heuristic
from providers import make_llm
from scientific import compound_identity, molecule_descriptors, drawing_png

def test_regression_suite():
    rows = evaluate()
    assert len(rows) == 30
    assert all(row["passed"] for row in rows), [row for row in rows if not row["passed"]]

def test_multiturn_and_isolation():
    g = build_graph()
    thread_a, thread_b = str(uuid4()), str(uuid4())
    assert run_turn(g, "What is diabetes?", thread_a)["topic"] == "diabetes"
    follow = run_turn(g, "What are its symptoms?", thread_a)
    assert follow["topic"] == "diabetes" and follow["route"] == "symptoms"
    assert run_turn(g, "More about it", thread_b)["route"] == "clarify"

def test_scope_blocks_tools_even_in_molecule_tab():
    g = build_graph()
    r = run_turn(g, "Synthesize a novel compound", str(uuid4()), mode="molecule")
    assert r["route"] == "scope"
    assert not r["sources"] and not r["molecules"]
    assert not any(e["kind"] == "tool" for e in r["events"])

def test_model_cannot_invent_tool_or_topic():
    d = validate_route({"route": "molecule", "topic": "made_up", "focus": "structure"},
                       "What is aspirin?", "auto")
    assert d.topic == "aspirin"

class FakeModel:
    def __init__(self, content): self.content = content
    def invoke(self, messages, config=None):
        return AIMessage(content=self.content)

def test_model_router_contract_and_fallback():
    valid = FakeModel(json.dumps({"route":"symptoms","topic":"diabetes","focus":"symptoms"}))
    r = run_turn(build_graph(valid), "Diabetes signs", str(uuid4()))
    assert r["origin"] == "model" and r["route"] == "symptoms"
    bad = FakeModel("not json")
    r = run_turn(build_graph(bad), "What is diabetes?", str(uuid4()))
    assert r["route"] == "medical" and r["origin"] == "rules"
    assert any(e.get("status") == "offline fallback" for e in r["events"])

def test_molecule_provenance():
    for key in COMPOUNDS:
        row = compound_identity.invoke({"key":key})
        result = molecule_descriptors.invoke({"key":key})
        assert row["formula"] == result["rdkit_formula"]
        assert abs(row["weight"]-result["rdkit_weight"]) < .05
        assert drawing_png(key).startswith(b"\x89PNG")
    with pytest.raises(ValueError):
        compound_identity.invoke({"key":"unapproved"})

def test_free_routing_and_explicit_consent(monkeypatch):
    with pytest.raises(ValueError):
        make_llm("groq")
    monkeypatch.setenv("OPENROUTER_API_KEY","fake")
    with pytest.raises(ValueError):
        make_llm("openrouter", "provider/paid-model", confirmed_free=True)

def test_verified_stream_and_comparison():
    events = []
    r = run_turn(build_graph(), "Compare aspirin and ibuprofen", str(uuid4()), on_event=events.append)
    assert len(r["molecules"]) == 3
    assert all(m["identity_consistency"] == 2 for m in r["molecules"])
    assert "".join(e["text"] for e in events if e["kind"] == "answer").strip() == r["answer"]
    assert events.index(next(e for e in events if e.get("name") == "Evidence validation")) < events.index(next(e for e in events if e["kind"] == "answer"))

def test_pubchem_failure_falls_back(monkeypatch):
    import scientific
    def fail(key): raise TimeoutError("simulated")
    monkeypatch.setattr(scientific, "_live_identity", fail)
    r = run_turn(build_graph(live_sources=True), "Show aspirin", str(uuid4()))
    assert r["molecules"][0]["status"] == "fixture (live unavailable)"
    assert r["molecules"][0]["identity_consistency"] == 2
