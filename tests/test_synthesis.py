"""Synthesis overviews: chemistry is verified, not asserted; About and tabs render."""
from pathlib import Path

import pytest
from rdkit import Chem
from streamlit.testing.v1 import AppTest

import synthesis as syn
from catalog import COMPOUNDS

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_routes_cover_exactly_the_reviewed_medicines():
    assert set(syn.ROUTES) == set(COMPOUNDS)


@pytest.mark.parametrize("key", list(syn.ROUTES))
def test_every_step_and_net_reaction_is_balanced(key):
    for item in syn.ROUTES[key]["steps"]:
        assert syn.is_balanced(item["reactants"], item["products"]), item["name"]
    net = syn.overall(key)
    assert syn.is_balanced(net["reactants"], net["products"])


@pytest.mark.parametrize("key", list(syn.ROUTES))
def test_route_ends_at_the_catalog_structure(key):
    final = syn.ROUTES[key]["steps"][-1]["products"][0][1]
    assert Chem.CanonSmiles(final) == Chem.CanonSmiles(COMPOUNDS[key]["smiles"])


def test_steps_chain_together():
    steps = syn.ROUTES["ibuprofen"]["steps"]
    for before, after in zip(steps, steps[1:]):
        made = {Chem.CanonSmiles(s) for _, s in before["products"]}
        used = {Chem.CanonSmiles(s) for _, s in after["reactants"]}
        assert made & used


def test_atom_economy_values():
    for key, expected in {"aspirin": 75.0, "acetaminophen": 71.6, "ibuprofen": 77.5}.items():
        net = syn.overall(key)
        value = syn.atom_economy(net["reactants"], net["products"], COMPOUNDS[key]["name"])
        assert value == pytest.approx(expected, abs=0.1)


def test_unbalanced_reaction_is_detected():
    assert not syn.is_balanced([("Salicylic acid", "OC(=O)c1ccccc1O")], [("Aspirin", "CC(=O)Oc1ccccc1C(=O)O")])


@pytest.mark.parametrize("key", list(syn.ROUTES))
def test_synthesis_tab_renders_each_route(key):
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.selectbox(key="syn_compound").set_value(key).run()
    assert not at.exception, [e.message for e in at.exception]
    assert any(m.label == "Overall atom economy" for m in at.metric)


def test_about_tab_renders():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any(s.value == "About PharmLens AI" for s in at.subheader)


def test_chat_still_declines_novel_synthesis():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.text_area[0].set_value("Synthesize a new drug")
    next(b for b in at.button if b.label == "Run research assistant").click().run()
    assert at.session_state["last"]["chat"]["route"] == "scope"
