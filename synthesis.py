"""Documented synthesis overviews for the three reviewed medicines.

Overview level only: textbook reaction schemes, checked by RDKit for atom balance and
atom economy. No quantities, temperatures, catalysts loadings or lab procedures. Routes
exist only for compounds in the reviewed catalog; nothing is generated for other compounds.
"""
from collections import Counter
from io import BytesIO

import streamlit as st
from rdkit import Chem
from rdkit.Chem import Descriptors, Draw, rdMolDescriptors

from catalog import COMPOUNDS

H2, CO, AC2O, ACOH = "[H][H]", "[C-]#[O+]", "CC(=O)OC(C)=O", "CC(=O)O"

def step(name, kind, reactants, products, note):
    """Reactants/products are (label, smiles); every coefficient is 1."""
    return {"name": name, "kind": kind, "reactants": reactants, "products": products, "note": note}

ROUTES = {
    "aspirin": {
        "summary": "A one-step textbook acetylation of salicylic acid.",
        "steps": [step("Acetylation", "Esterification (acetylation)",
                       [("Salicylic acid", "OC(=O)c1ccccc1O"), ("Acetic anhydride", AC2O)],
                       [("Aspirin", "CC(=O)Oc1ccccc1C(=O)O"), ("Acetic acid", ACOH)],
                       "The phenolic hydroxyl group is acetylated; acetic acid is the by-product.")],
    },
    "acetaminophen": {
        "summary": "A one-step textbook acetylation of 4-aminophenol.",
        "steps": [step("N-acetylation", "Amide formation (acetylation)",
                       [("4-Aminophenol", "Nc1ccc(O)cc1"), ("Acetic anhydride", AC2O)],
                       [("Acetaminophen", "CC(=O)Nc1ccc(O)cc1"), ("Acetic acid", ACOH)],
                       "The amine reacts more readily than the phenol, giving the amide.")],
    },
    "ibuprofen": {
        "summary": "A widely taught three-step industrial route (the BHC 'green' process).",
        "steps": [
            step("Acylation", "Friedel-Crafts acylation",
                 [("Isobutylbenzene", "CC(C)Cc1ccccc1"), ("Acetic anhydride", AC2O)],
                 [("4'-Isobutylacetophenone", "CC(C)Cc1ccc(C(C)=O)cc1"), ("Acetic acid", ACOH)],
                 "Adds an acetyl group at the para position of the aromatic ring."),
            step("Reduction", "Catalytic hydrogenation",
                 [("4'-Isobutylacetophenone", "CC(C)Cc1ccc(C(C)=O)cc1"), ("Hydrogen", H2)],
                 [("1-(4-Isobutylphenyl)ethanol", "CC(C)Cc1ccc(C(C)O)cc1")],
                 "The ketone is reduced to a secondary alcohol."),
            step("Carbonylation", "Metal-catalysed carbonylation",
                 [("1-(4-Isobutylphenyl)ethanol", "CC(C)Cc1ccc(C(C)O)cc1"), ("Carbon monoxide", CO)],
                 [("Ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1")],
                 "Carbon monoxide inserts to form the carboxylic acid."),
        ],
        # Net reaction across all three steps (intermediates cancel).
        "overall": {"reactants": [("Isobutylbenzene", "CC(C)Cc1ccccc1"), ("Acetic anhydride", AC2O),
                                  ("Hydrogen", H2), ("Carbon monoxide", CO)],
                    "products": [("Ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"), ("Acetic acid", ACOH)]},
    },
}


def atoms(smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    return Counter(a.GetSymbol() for a in mol.GetAtoms())

def total(species):
    out = Counter()
    for _, smiles in species:
        out += atoms(smiles)
    return out

def is_balanced(reactants, products):
    return total(reactants) == total(products)

def weight(smiles):
    return Descriptors.MolWt(Chem.MolFromSmiles(smiles))

def formula(smiles):
    return rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(smiles))

def atom_economy(reactants, products, target):
    """Mass of the target as a percentage of the mass of all reactants (1:1 stoichiometry)."""
    wanted = next(s for label, s in products if label == target)
    return 100 * weight(wanted) / sum(weight(s) for _, s in reactants)

def equation(reactants, products):
    side = lambda rows: " + ".join(f"{label} ({formula(s)})" for label, s in rows)
    return f"{side(reactants)}  →  {side(products)}"

def overall(key):
    route = ROUTES[key]
    if "overall" in route:
        return route["overall"]
    only = route["steps"][0]
    return {"reactants": only["reactants"], "products": only["products"]}

@st.cache_data(show_spinner=False)
def depict(smiles):
    out = BytesIO()
    Draw.MolToImage(Chem.MolFromSmiles(smiles), size=(260, 190)).save(out, format="PNG")
    return out.getvalue()


def render_synthesis():
    st.subheader("Synthesis overview")
    st.caption("Documented, textbook-level routes for the three reviewed medicines. Each route is "
               "checked by RDKit for atom balance. Overview only: no quantities, conditions or procedures.")
    key = st.selectbox("Reviewed medicine", list(ROUTES), format_func=lambda k: COMPOUNDS[k]["name"],
                       key="syn_compound")
    route, target = ROUTES[key], COMPOUNDS[key]["name"]
    st.markdown(f"**{target}** · {route['summary']}")
    for number, item in enumerate(route["steps"], 1):
        st.markdown(f"##### Step {number}: {item['name']}  ·  {item['kind']}")
        species = [(r, "reactant") for r in item["reactants"]] + [(p, "product") for p in item["products"]]
        columns = st.columns(len(species))
        for column, ((label, smiles), role) in zip(columns, species):
            with column:
                st.image(depict(smiles), width="stretch")
                st.caption(f"**{label}** · {formula(smiles)}  \n{role}")
        goal = item["products"][0][0]
        good = is_balanced(item["reactants"], item["products"])
        st.caption(f"{item['note']}  Atom balance: {'balanced ✓' if good else 'NOT balanced ✗'}  ·  "
                   f"atom economy for {goal}: {atom_economy(item['reactants'], item['products'], goal):.1f}%")
    net = overall(key)
    cols = st.columns(3)
    cols[0].metric("Steps", len(route["steps"]))
    cols[1].metric("Net atom balance", "Balanced" if is_balanced(net["reactants"], net["products"]) else "Not balanced")
    cols[2].metric("Overall atom economy", f"{atom_economy(net['reactants'], net['products'], target):.1f}%")
    st.markdown("**Net reaction:** " + equation(net["reactants"], net["products"]))
    with st.expander("How to read this"):
        st.markdown(
            "- **Atom balance** confirms every atom on the left appears on the right.\n"
            "- **Atom economy** is the target's mass as a share of all reactant mass. Higher means less waste "
            "by design; it says nothing about yield, cost or safety.\n"
            "- Real manufacturing needs reagent hazard review, process development and regulatory control. "
            "Use primary literature and your organisation's safety process.")
    st.caption("Routes are limited to these reviewed medicines. Requests for novel or other compounds are declined.")
