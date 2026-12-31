"""About page: what each tab does, how to get the most from it, and where the limits are."""
import streamlit as st


def render_about():
    st.subheader("About PharmLens AI")
    st.markdown(
        "PharmLens AI helps researchers **explore reviewed medical information, examine molecular structures, "
        "check documented synthesis routes and see exactly how each answer was produced.** Every answer comes "
        "from reviewed sources or deterministic calculation, so each one can be traced and checked.")
    st.info("This is a research-education prototype. It supports learning and orientation. It does not give "
            "clinical advice, and it is not a laboratory or manufacturing instruction system.")

    st.markdown("#### What each section does")
    st.dataframe([
        {"Section": "Assistant", "Use it to": "Ask a question in plain language and follow up on it",
         "Try": "What is diabetes?  then  What are its symptoms?"},
        {"Section": "Medical evidence", "Use it to": "Retrieve reviewed notes with source links for one condition",
         "Try": "Pick High blood pressure and retrieve evidence"},
        {"Section": "Symptoms", "Use it to": "Read general symptom information (not a diagnosis)",
         "Try": "What are headache symptoms?"},
        {"Section": "Molecules", "Use it to": "Rotate a medicine in 3D; search PubChem by name or formula",
         "Try": "Inspect aspirin, then search C8H10N4O2"},
        {"Section": "Comparison", "Use it to": "Compare formula, weight and checks for the three reviewed medicines",
         "Try": "Compare documented identities"},
        {"Section": "Synthesis", "Use it to": "See a documented route with atom balance and atom economy",
         "Try": "Choose Ibuprofen and read the three steps"},
        {"Section": "Treatment evidence", "Use it to": "Check official FDA label wording for a condition, with links to reviews and trials",
         "Try": "Condition: Headache; add a medicine such as naproxen"},
        {"Section": "Evaluation", "Use it to": "Run 30 fixed test questions and download the results",
         "Try": "Run the suite and check for 100%"},
        {"Section": "Monitoring", "Use it to": "Inspect every step, tool call and timing of your recent runs",
         "Try": "Pick a run and read its events"},
    ], hide_index=True, width="stretch")

    st.markdown("#### Getting the most from the platform")
    with st.expander("A typical research workflow", expanded=True):
        st.markdown(
            "1. **Orient:** ask the Assistant about a condition, then follow up on its symptoms.\n"
            "2. **Go to the sources:** open the numbered references and read the original pages.\n"
            "3. **Look at the chemistry:** inspect a medicine in 3D, or search PubChem for another compound.\n"
            "4. **Understand its manufacture:** open Synthesis and compare atom economy.\n"
            "5. **Check the label:** use Treatment evidence to see whether official wording covers your condition, "
            "then follow the PubMed and ClinicalTrials.gov links for the real evidence.\n"
            "6. **Audit:** open Monitoring to confirm how each answer was produced.")
    with st.expander("Tips for better answers"):
        st.markdown(
            "- Name the **condition or medicine** explicitly. 'Tell me about diabetes' works better than 'tell me about it' at the start of a thread.\n"
            "- Use **follow-up questions** such as 'What are its symptoms?'. The thread remembers the last topic.\n"
            "- Use **New conversation** when you change subject, so earlier context cannot carry over.\n"
            "- Use the **specific tab** for a task: it fixes the question type and avoids misrouting.\n"
            "- Search PubChem by **name** when you can. A formula such as C8H10N4O2 matches many compounds.")
    with st.expander("How to read the results"):
        st.markdown(
            "- **Sources** link to public pages. The summary shown is a short reviewed paraphrase, not the full text.\n"
            "- **RDKit agreement 2/2** means the stored formula and weight match the computed ones.\n"
            "- **Atom economy** measures design efficiency of a route, not yield, cost or safety.\n"
            "- **Label mentions this condition: Yes** means the FDA label uses wording for it. It does not mean best.\n"
            "- **Execution audit** lists each step with its timing, so any answer can be reconstructed.")

    st.markdown("#### What the platform does not do")
    st.markdown(
        "- It does **not** rank medicines or say which is best for a disease. That needs clinical trials and clinicians.\n"
        "- It does **not** generate or optimise new molecules, or design experiments and assays.\n"
        "- Synthesis overviews cover **only the three reviewed medicines**, at overview level, with no quantities "
        "or procedures. Requests for other compounds are declined.\n"
        "- It does **not** diagnose, or recommend doses or treatments. Urgent symptoms get a prompt to seek care.\n"
        "- Live lookups (PubChem, FDA) depend on those services being available, and PubChem matches are not "
        "necessarily approved medicines.")

    st.markdown("#### Data, privacy and settings")
    st.markdown(
        "- Use **public, non-sensitive examples only**. Do not enter patient data or confidential research.\n"
        "- By default the app runs **offline** on reviewed content. Live sources, model inference and tracing are opt-in "
        "and are set by the app owner.\n"
        "- A language model, when enabled, only chooses which kind of question you asked. It does not write medical content.")
