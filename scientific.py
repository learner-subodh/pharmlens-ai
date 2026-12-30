"""Narrow LangChain tools. Public sources only; all URLs and catalog IDs fixed."""
import time
from io import BytesIO
from functools import lru_cache
from catalog import TOPICS, COMPOUNDS, REVIEWED, compound_sources
from langchain_core.tools import tool

@tool
def education_index(topic: str) -> dict:
    """Retrieve reviewed public medical education notes for an approved topic ID."""
    if topic not in TOPICS:
        raise ValueError("Topic is not in the reviewed index.")
    record = TOPICS[topic]
    return {"label": record["label"], "sources": record["sources"], "reviewed": REVIEWED}

@lru_cache(maxsize=32)
def _pubmed(topic):
    # No arbitrary user text, URLs, or agent-authored search query reaches E-utilities.
    query = TOPICS.get(topic, {}).get("query")
    if not query:
        return []
    import requests
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
    params = {"db": "pubmed", "retmode": "json", "tool": "pharmlens_demo"}
    response = requests.get(base+"esearch.fcgi", params={**params, "term": query,
                            "retmax": 3, "sort": "relevance"}, timeout=8)
    response.raise_for_status()
    ids = response.json()["esearchresult"]["idlist"]
    if not ids:
        return []
    time.sleep(0.4)  # Respect NCBI's shared request limit.
    response = requests.get(base+"esummary.fcgi", params={**params, "id": ",".join(ids)}, timeout=8)
    response.raise_for_status()
    result = response.json()["result"]
    return [{"title": result[pid].get("title", "")[:350],
             "year": result[pid].get("pubdate", "")[:4],
             "journal": result[pid].get("source", ""),
             "url": f"https://pubmed.ncbi.nlm.nih.gov/{pid}/"} for pid in ids if pid in result]

@tool
def related_literature(topic: str) -> dict:
    """Find related education review citations for an approved non-pathogen topic.
    Returns bibliographic metadata only, not evidence for clinical conclusions.
    """
    if topic not in TOPICS:
        raise ValueError("Unapproved topic.")
    try:
        rows = _pubmed(topic)
        return {"rows": rows, "status": "ok" if rows else "no_related_records"}
    except Exception as exc:
        return {"rows": [], "status": "unavailable", "error_type": type(exc).__name__}

@lru_cache(maxsize=8)
def _live_identity(key):
    import requests
    cid = COMPOUNDS[key]["cid"]
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/property/MolecularFormula,MolecularWeight,SMILES/JSON"
    response = requests.get(url, timeout=8)
    response.raise_for_status()
    result = response.json()["PropertyTable"]["Properties"][0]
    if int(result["CID"]) != cid:
        raise ValueError("Unexpected PubChem CID")
    # Do not accept arbitrary structures or use live SMILES in drawing; compare only known records.
    return {"formula": str(result["MolecularFormula"]), "weight": float(result["MolecularWeight"])}

@tool
def compound_identity(key: str, live: bool = False) -> dict:
    """Return identity information for one of three pre-approved documented medicines."""
    if key not in COMPOUNDS:
        raise ValueError("Compound is outside the educational shelf.")
    c = COMPOUNDS[key]
    fields = {k: c[k] for k in ("name", "cid", "formula", "weight", "smiles", "class", "note")}
    fields.update({"sources": compound_sources(key), "status": "fixture", "key": key, "verified_fields": 0})
    if live:
        try:
            remote = _live_identity(key)
            matches = int(remote["formula"] == c["formula"]) + int(abs(remote["weight"]-c["weight"]) < 0.05)
            fields.update({"status": "live match" if matches == 2 else "live mismatch",
                           "verified_fields": matches, "live_fields": remote})
        except Exception as exc:
            fields.update({"status": "fixture (live unavailable)", "error_type": type(exc).__name__})
    return fields

@tool
def molecule_descriptors(key: str) -> dict:
    """Compute only identity descriptors of a pre-approved existing medicine using RDKit."""
    if key not in COMPOUNDS:
        raise ValueError("Unapproved compound.")
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors
    mol = Chem.MolFromSmiles(COMPOUNDS[key]["smiles"])
    if mol is None:
        raise ValueError("Invalid fixture structure.")
    return {"rdkit_formula": rdMolDescriptors.CalcMolFormula(mol),
            "rdkit_weight": round(Descriptors.MolWt(mol), 2),
            "heavy_atoms": int(mol.GetNumHeavyAtoms())}

def drawing_png(key: str) -> bytes:
    """RDKit depiction of a documented shelf compound, not a novel structure."""
    if key not in COMPOUNDS:
        raise ValueError("Unapproved structure.")
    from rdkit import Chem
    from rdkit.Chem import Draw
    mol = Chem.MolFromSmiles(COMPOUNDS[key]["smiles"])
    png = Draw.MolToImage(mol, size=(640, 400), kekulize=True)
    out = BytesIO()
    png.save(out, format="PNG")
    return out.getvalue()

# ============================================================
# PharmLens AI — Interactive 3D Molecular Visualization
# ============================================================

from functools import lru_cache
import py3Dmol


@lru_cache(maxsize=32)
def molecule_3d_block(key: str) -> str:
    """
    Generate a 3D MOL block for an existing documented molecule.

    Uses the same allowlisted compound catalog as the original
    2D renderer. The result is cached to avoid regenerating
    coordinates during Streamlit reruns.

    This is a modelled molecular geometry, not experimentally
    measured structural evidence.
    """

    if key not in COMPOUNDS:
        raise ValueError("Unapproved compound.")

    from rdkit import Chem
    from rdkit.Chem import AllChem

    # Read the existing documented molecular representation.
    smiles = COMPOUNDS[key]["smiles"]

    # Convert SMILES into an RDKit molecular graph.
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError("Unable to parse molecular identity.")

    # Add explicit hydrogen atoms for 3D visualization.
    mol = Chem.AddHs(mol)

    # Generate reproducible 3D coordinates.
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.maxIterations = 500

    status = AllChem.EmbedMolecule(mol, params)

    # Fallback if the first embedding attempt fails.
    if status != 0:
        params.useRandomCoords = True
        status = AllChem.EmbedMolecule(mol, params)

    if status != 0:
        raise RuntimeError("3D coordinate generation failed.")

    # Refine the generated geometry where supported.
    # Optimization failure should not prevent visualization.
    try:
        if AllChem.MMFFHasAllMoleculeParams(mol):
            AllChem.MMFFOptimizeMolecule(
                mol,
                maxIters=500
            )
        elif AllChem.UFFHasAllMoleculeParams(mol):
            AllChem.UFFOptimizeMolecule(
                mol,
                maxIters=500
            )
    except Exception:
        pass

    # Export atomic coordinates and bonds as a MOL block.
    return Chem.MolToMolBlock(mol)


def molecule_3d_view(
    key: str,
    width: int | str = 650,
    height: int = 420,
    style: str = "ball_stick",
    background: str = "white"
):
    """
    Create an interactive py3Dmol molecular viewer.

    The returned viewer supports mouse rotation, zooming
    and translation in a browser.
    """

    if key not in COMPOUNDS:
        raise ValueError("Unapproved compound.")

    mol_block = molecule_3d_block(key)

    viewer = py3Dmol.view(
        width=width,
        height=height
    )

    viewer.addModel(mol_block, "mol")
    viewer.setBackgroundColor(background)

    # Apply the requested visual representation.
    if style == "stick":

        viewer.setStyle({
            "stick": {
                "radius": 0.18,
                "colorscheme": "Jmol"
            }
        })

    elif style == "sphere":

        viewer.setStyle({
            "sphere": {
                "scale": 0.28,
                "colorscheme": "Jmol"
            },
            "stick": {
                "radius": 0.12,
                "colorscheme": "Jmol"
            }
        })

    elif style == "ball_stick":

        viewer.setStyle({
            "stick": {
                "radius": 0.16,
                "colorscheme": "Jmol"
            },
            "sphere": {
                "scale": 0.25,
                "colorscheme": "Jmol"
            }
        })

    else:
        raise ValueError("Unsupported visualization style.")

    # Automatically fit the molecule inside the viewport.
    viewer.zoomTo()
    viewer.zoom(0.85)  # Margin so wide molecules are not clipped in narrow columns.

    return viewer


def molecule_3d_html(
    key: str,
    width: int | str = 650,
    height: int = 420,
    style: str = "ball_stick",
    background: str = "white"
) -> str:
    """
    Return standalone HTML for Streamlit embedding.

    Streamlit components require HTML rather than the
    notebook-specific display representation.
    """

    viewer = molecule_3d_view(
        key=key,
        width=width,
        height=height,
        style=style,
        background=background
    )

    return viewer._make_html()
