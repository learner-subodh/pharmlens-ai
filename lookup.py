"""PubChem search by name or molecular formula, with 3D rendering.

Only compounds already registered in PubChem can be shown.
"""
import re
from urllib.parse import quote

import py3Dmol
import requests
import streamlit as st

BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound"
PROPS = "property/Title,MolecularFormula,MolecularWeight,SMILES/JSON"
FORMULA = re.compile(r"(?:[A-Z][a-z]?\d*)+")


@st.cache_data(ttl=3600, show_spinner=False)
def search(text):
    """Return up to 10 PubChem records for a name or a formula."""
    paths = [f"name/{quote(text, safe='')}"]
    if FORMULA.fullmatch(text) and any(c.isdigit() for c in text):
        paths = [f"fastformula/{text}"]
    response = requests.get(f"{BASE}/{paths[0]}/{PROPS}",
                            params={"MaxRecords": 10}, timeout=20)
    if response.status_code == 404:
        return []
    response.raise_for_status()
    return response.json()["PropertyTable"]["Properties"][:10]


@st.cache_data(show_spinner=False)
def mol_block(smiles):
    """Model 3D coordinates for the largest fragment (salts are dropped)."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("unreadable structure")
    mol = max(Chem.GetMolFrags(mol, asMols=True), key=lambda m: m.GetNumAtoms())
    if mol.GetNumHeavyAtoms() > 80:
        raise ValueError("molecule too large to model here")
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.maxIterations = 200
    if AllChem.EmbedMolecule(mol, params) != 0:
        raise ValueError("no 3D model could be generated")
    if AllChem.MMFFHasAllMoleculeParams(mol):
        AllChem.MMFFOptimizeMolecule(mol)
    return Chem.MolToMolBlock(mol)


def render_search(enabled):
    st.divider()
    st.subheader("Search PubChem")
    if not enabled:
        st.info("Compound search needs live public sources. The app owner can enable "
                "it with PHARMLENS_ENABLE_LIVE_SOURCES = true in Secrets.")
        return
    with st.form("pubchem_form"):
        text = st.text_input("Medicine name or molecular formula", max_chars=100,
                             placeholder="For example: metformin, or C8H10N4O2")
        if st.form_submit_button("Search", type="primary"):
            st.session_state.pubchem_query = text.strip()
    query = st.session_state.get("pubchem_query")
    if not query:
        return
    try:
        rows = search(query)
    except requests.RequestException:
        st.warning("PubChem could not be reached. Please try again shortly.")
        return
    if not rows:
        st.info("No match found. Check the spelling or capitalisation.")
        return
    index = st.selectbox(
        "Matching compounds", range(len(rows)), key=f"match_{query}",
        format_func=lambda i: f"{rows[i].get('Title', 'Unnamed')} · CID {rows[i]['CID']}")
    row = rows[index]
    left, right = st.columns([1.4, 1])
    with right:
        st.markdown(f"**{row.get('Title', 'Unnamed')}**")
        st.metric("Molecular formula", row.get("MolecularFormula", "Unavailable"))
        st.metric("Molecular weight (g/mol)", row.get("MolecularWeight", "Unavailable"))
        st.markdown(f"[View the PubChem record](https://pubchem.ncbi.nlm.nih.gov/compound/{row['CID']})")
        st.caption("A PubChem match does not mean the compound is an approved medicine.")
    with left:
        try:
            viewer = py3Dmol.view(width="100%", height=420)
            viewer.addModel(mol_block(row["SMILES"]), "mol")
            viewer.setStyle({"stick": {"radius": 0.16, "colorscheme": "Jmol"},
                             "sphere": {"scale": 0.25, "colorscheme": "Jmol"}})
            viewer.zoomTo()
            viewer.zoom(0.85)
            st.iframe(viewer._make_html(), height=435)
            st.caption("Computer-modelled shape of the main component.")
        except (KeyError, ValueError, RuntimeError) as exc:
            st.warning(f"3D view unavailable: {exc}")
