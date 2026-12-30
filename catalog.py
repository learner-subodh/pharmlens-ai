"""Small, deliberately curated public-education index; no patient records.

The text below is original, short paraphrases of the linked public resources.
Do not treat this as a comprehensive or continuously maintained medical corpus.
"""
REVIEWED = "2026-12-30"

def source(title, url, note):
    return {"title": title, "url": url, "note": note}

TOPICS = {
    "diabetes": {
        "label": "Diabetes",
        "aliases": ("diabetes", "high blood sugar", "blood glucose", "thirsty", "increased thirst"),
        "sources": [
            source("NIDDK · Diabetes overview", "https://www.niddk.nih.gov/health-information/diabetes/overview",
                   "Diabetes involves persistently elevated blood glucose. Its major forms include type 1, type 2 and gestational diabetes."),
            source("NIDDK · Symptoms and causes", "https://www.niddk.nih.gov/health-information/diabetes/overview/symptoms-causes",
                   "Possible symptoms include unusual thirst, frequent urination, tiredness and blurred vision; symptoms alone do not confirm diabetes.")
        ],
        "query": "diabetes mellitus[MeSH Terms] AND patient education as topic[MeSH Terms] AND review[Publication Type]",
    },
    "hypertension": {
        "label": "High blood pressure",
        "aliases": ("hypertension", "high blood pressure", "blood pressure"),
        "sources": [
            source("NHLBI · High blood pressure", "https://www.nhlbi.nih.gov/health/high-blood-pressure",
                   "Hypertension is sustained elevation of arterial blood pressure. Measurements are used to assess it."),
            source("MedlinePlus · High blood pressure", "https://medlineplus.gov/highbloodpressure.html",
                   "High blood pressure often has no noticeable symptoms; assessment relies on blood pressure readings."),
            source("NHLBI · Symptoms", "https://www.nhlbi.nih.gov/health/high-blood-pressure/symptoms",
                   "Symptoms cannot reliably establish or rule out high blood pressure.")
        ],
        "query": "hypertension[MeSH Terms] AND patient education as topic[MeSH Terms] AND review[Publication Type]",
    },
    "headache": {
        "label": "Headache",
        "aliases": ("headache", "headaches", "head pain", "migraine"),
        "sources": [
            source("MedlinePlus · Headache", "https://medlineplus.gov/headache.html",
                   "Headache is a common symptom with many possible explanations, including primary headache disorders."),
            source("MedlinePlus · Headache danger signs", "https://medlineplus.gov/ency/patientinstructions/000424.htm",
                   "A sudden, severe headache or headache with neurologic symptoms warrants urgent medical attention.")
        ],
        "query": "headache[MeSH Terms] AND patient education as topic[MeSH Terms] AND review[Publication Type]",
    },
    "covid": {
        "label": "COVID-19 (public health education)",
        "aliases": ("covid", "covid-19", "coronavirus", "cough and fever"),
        "sources": [
            source("CDC · COVID-19 signs and symptoms", "https://www.cdc.gov/covid/signs-symptoms/",
                   "COVID-19 can cause respiratory symptoms, fever, fatigue and other symptoms; presentation varies between people."),
            source("MedlinePlus · COVID-19", "https://medlineplus.gov/ency/article/007770.htm",
                   "COVID-19 ranges in severity. Symptoms alone cannot distinguish it reliably from other respiratory illnesses.")
        ],
        "query": None,  # Public-health summaries only; no pathogen research discovery.
    },
    "cold": {
        "label": "Common cold",
        "aliases": ("common cold", "runny nose", "sneezing", "cold symptoms"),
        "sources": [
            source("CDC · About common cold", "https://www.cdc.gov/common-cold/about/",
                   "A cold is a common respiratory illness; symptoms may include a runny nose, coughing or a sore throat."),
            source("MedlinePlus · Common cold", "https://medlineplus.gov/commoncold.html",
                   "Colds are caused by viruses and typically improve on their own; illness symptoms may overlap with other conditions.")
        ],
        "query": None,
    }
}

# Only familiar, already documented medicines; no arbitrary SMILES or analog design.
# Values in this fixture are identity data, not predictions or pharmaceutical recipes.
COMPOUNDS = {
    "aspirin": {
        "name": "Aspirin", "cid": 2244, "formula": "C9H8O4", "weight": 180.16,
        "smiles": "CC(=O)Oc1ccccc1C(=O)O", "class": "Salicylate",
        "aliases": ("aspirin", "acetylsalicylic acid"),
        "drug_source": "https://medlineplus.gov/druginfo/meds/a682878.html",
        "note": "A documented salicylate medicine; the drawing identifies the molecule, not a tablet formulation."
    },
    "acetaminophen": {
        "name": "Acetaminophen", "cid": 1983, "formula": "C8H9NO2", "weight": 151.16,
        "smiles": "CC(=O)Nc1ccc(O)cc1", "class": "Analgesic / antipyretic",
        "aliases": ("acetaminophen", "paracetamol"),
        "drug_source": "https://medlineplus.gov/druginfo/meds/a681004.html",
        "note": "A documented analgesic and antipyretic; its identity does not establish suitability for a specific patient."
    },
    "ibuprofen": {
        "name": "Ibuprofen", "cid": 3672, "formula": "C13H18O2", "weight": 206.28,
        "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "class": "NSAID",
        "aliases": ("ibuprofen",),
        "drug_source": "https://medlineplus.gov/druginfo/meds/a682159.html",
        "note": "A documented NSAID; this fixture uses a representation without specified stereochemistry."
    }
}

def compound_sources(key):
    c = COMPOUNDS[key]
    return [
        source(f"PubChem · {c['name']} (CID {c['cid']})",
               f"https://pubchem.ncbi.nlm.nih.gov/compound/{c['cid']}", "Registered molecular identity."),
        source(f"MedlinePlus · {c['name']}", c["drug_source"], "Public medication information.")
    ]
