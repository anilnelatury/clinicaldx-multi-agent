"""ClinicalDx — Multi-Agent Disease Triage, Parallel Workup & Safety Review."""

import os
import time
from datetime import datetime

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from clinical_graph import GROQ_MODEL, build_clinical_graph

load_dotenv()

st.set_page_config(
    page_title="ClinicalDx — Multi-agent disease board",
    page_icon=":material/medical_services:",
    layout="wide",
)

SAMPLE_CASES = {
    "Complex sepsis + DKA overlap (CKD on metformin)": {
        "age_sex": "64-year-old male",
        "vitals": "T 38.9 C, HR 118 bpm, BP 92/58 mmHg, RR 26/min, SpO2 94% on RA",
        "hpi": (
            "3 days of progressive dysuria, flank pain, nausea, vomiting, and confusion since this morning. "
            "Fruity breath odor noted. Decreased urine output over 24 hours."
        ),
        "comorbidities": "Type 2 diabetes mellitus, Stage 3b CKD (baseline eGFR 38), hypertension",
        "medications": "Metformin 1000 mg BID, Lisinopril 20 mg daily, Empagliflozin 10 mg daily",
        "allergies": "Penicillin (anaphylaxis/urticaria)",
    },
    "Acute chest pain & dyspnea (post-op on warfarin)": {
        "age_sex": "58-year-old female",
        "vitals": "T 37.3 C, HR 112 bpm, BP 104/68 mmHg, RR 24/min, SpO2 89% on RA",
        "hpi": (
            "Sudden-onset pleuritic right-sided chest pain and dyspnea 10 days after total knee arthroplasty. "
            "Mild hemoptysis once this morning. Left calf swelling and tenderness."
        ),
        "comorbidities": "Atrial fibrillation, osteoarthritis, obesity, prior peptic ulcer",
        "medications": "Warfarin 5 mg daily (missed last 5 days around surgery), Metoprolol 50 mg daily",
        "allergies": "Iodinated contrast (mild hives); Aspirin (GI bleed)",
    },
    "Fever, RUQ pain & jaundice (biliary vs pancreatitis)": {
        "age_sex": "71-year-old female",
        "vitals": "T 39.2 C, HR 122 bpm, BP 88/54 mmHg, RR 22/min, SpO2 95% on RA",
        "hpi": (
            "Severe epigastric and RUQ abdominal pain radiating to the back for 18 hours, "
            "accompanied by rigors, scleral icterus, dark urine, and new-onset lethargy."
        ),
        "comorbidities": "Cholelithiasis, hypertriglyceridemia, coronary artery disease",
        "medications": "Atorvastatin 40 mg daily, Clopidogrel 75 mg daily",
        "allergies": "No known drug allergies (NKDA)",
    },
    "Fever, rash & arthralgia (dengue vs autoimmune)": {
        "age_sex": "29-year-old female",
        "vitals": "T 38.7 C, HR 106 bpm, BP 102/66 mmHg, RR 18/min, SpO2 98% on RA",
        "hpi": (
            "5 days of high fever, retro-orbital headache, severe myalgia, symmetric wrist/knee arthralgia, "
            "and a diffuse maculopapular rash. Developed mild gum bleeding today."
        ),
        "comorbidities": "History of mild intermittent asthma",
        "medications": "Taking OTC Ibuprofen 600 mg TID for joint pain",
        "allergies": "Sulfa drugs (rash)",
    },
}


def resolve_groq_api_key() -> str:
    """Read GROQ_API_KEY from Streamlit secrets first, then environment/.env."""
    try:
        secret_val = st.secrets.get("GROQ_API_KEY", "")
        if isinstance(secret_val, str) and secret_val.strip():
            return secret_val.strip()
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY", "").strip()


@st.cache_resource(max_entries=4)
def get_compiled_graph(api_key: str):
    return build_clinical_graph(api_key)


def init_session_state():
    default_case = SAMPLE_CASES["Complex sepsis + DKA overlap (CKD on metformin)"]
    st.session_state.setdefault("age_sex", default_case["age_sex"])
    st.session_state.setdefault("vitals", default_case["vitals"])
    st.session_state.setdefault("hpi", default_case["hpi"])
    st.session_state.setdefault("comorbidities", default_case["comorbidities"])
    st.session_state.setdefault("medications", default_case["medications"])
    st.session_state.setdefault("allergies", default_case["allergies"])
    st.session_state.setdefault("last_result", None)
    st.session_state.setdefault("last_elapsed", None)


init_session_state()

# ------------------------------------------------------------------ Sidebar
with st.sidebar:
    st.header("ClinicalDx board", anchor=False)
    st.caption(f"Powered by Groq `{GROQ_MODEL}`")

    st.subheader("Load sample vignette", anchor=False)
    selected_sample = st.selectbox(
        "Clinical scenario",
        options=list(SAMPLE_CASES.keys()),
        key="sample_selector",
    )
    if st.button("Load vignette into form", icon=":material/clinical_notes:", width="stretch"):
        sample = SAMPLE_CASES[selected_sample]
        for field in ("age_sex", "vitals", "hpi", "comorbidities", "medications", "allergies"):
            st.session_state[field] = sample[field]
        st.rerun()

    st.divider()
    st.subheader("Multi-agent pattern", anchor=False)
    st.markdown(
        "- **Stage 1 (Router):** Triage acuity & organ systems\n"
        "- **Stage 2 (Parallel workers):** Differential, Diagnostics & Pharmacology agents run concurrently\n"
        "- **Stage 3 (Maker-Checker):** Chief Synthesizer drafted plan audited by Safety Reviewer"
    )

    st.divider()
    st.warning(
        "Educational clinical decision-support prototype. Always verify with clinical judgment and local protocols.",
        title="Clinical disclaimer",
        icon=":material/health_and_safety:",
    )

# ------------------------------------------------------------------ Header
st.title("ClinicalDx: Multi-agent disease consultation", anchor=False)
st.caption(
    "Complex multi-system differential diagnosis, parallel diagnostic/pharmacology workup, "
    "and automated safety reflection powered by LangGraph + Groq."
)

api_key = resolve_groq_api_key()
if not api_key:
    st.error(
        "No `GROQ_API_KEY` found. Add it to `.streamlit/secrets.toml` (for Streamlit Cloud / local secrets) "
        "or `.env` in the project root.",
        title="Missing Groq API key",
        icon=":material/key_off:",
    )
    st.stop()

# ------------------------------------------------------------------ Intake Form
with st.container(border=True):
    st.subheader("Patient clinical intake", anchor=False)
    with st.form("patient_intake_form", border=False):
        col1, col2 = st.columns([1, 2])
        with col1:
            age_sex = st.text_input("Age & sex", key="age_sex")
        with col2:
            vitals = st.text_input("Vital signs", key="vitals")

        hpi = st.text_area(
            "Chief complaint & history of present illness (HPI)",
            key="hpi",
            height=95,
        )

        c1, c2, c3 = st.columns(3)
        with c1:
            comorbidities = st.text_area("Comorbidities", key="comorbidities", height=80)
        with c2:
            medications = st.text_area("Current medications", key="medications", height=80)
        with c3:
            allergies = st.text_area("Allergies", key="allergies", height=80)

        submitted = st.form_submit_button(
            "Run multi-agent clinical board",
            type="primary",
            icon=":material/play_arrow:",
            width="stretch",
        )

# ------------------------------------------------------------------ Execution
if submitted:
    if not hpi.strip():
        st.error("Please enter a chief complaint and HPI before running the board.", title="Missing clinical history")
    else:
        patient_case = (
            f"Patient: {age_sex.strip()}\n"
            f"Vitals: {vitals.strip()}\n"
            f"Chief Complaint & HPI: {hpi.strip()}\n"
            f"Comorbidities: {comorbidities.strip() or 'None reported'}\n"
            f"Current Medications: {medications.strip() or 'None reported'}\n"
            f"Allergies: {allergies.strip() or 'NKDA'}"
        )

        graph = get_compiled_graph(api_key)
        initial_state = {
            "patient_case": patient_case,
            "acuity": "",
            "primary_systems": [],
            "triage_summary": "",
            "specialist_reports": [],
            "primary_disease": "",
            "recommended_medicines": [],
            "medications_to_hold": [],
            "draft_plan": "",
            "revision_round": 0,
            "safety_verdict": "",
            "safety_score": 0,
            "safety_issues": [],
            "revision_instructions": "",
            "audit_history": [],
        }

        final_state = dict(initial_state)
        start_time = time.perf_counter()

        try:
            with st.status("Running multi-agent clinical board...", expanded=True) as status:
                for update in graph.stream(initial_state, stream_mode="updates"):
                    for node_name, node_output in update.items():
                        if node_name == "triage_router":
                            final_state.update(node_output)
                            st.write(
                                f":material/emergency: **Triage Router:** Acuity `{node_output['acuity']}` — "
                                f"{node_output['triage_summary']}"
                            )
                        elif node_name.endswith("_specialist"):
                            reports = node_output.get("specialist_reports", [])
                            final_state["specialist_reports"].extend(reports)
                            for rep in reports:
                                st.write(f":material/biotech: **{rep['specialist']}** completed parallel workup.")
                        elif node_name == "clinical_synthesizer":
                            final_state.update(node_output)
                            st.write(
                                f":material/edit_note: **Chief Synthesizer (Maker):** "
                                f"Drafted plan (Round {node_output['revision_round']})."
                            )
                        elif node_name == "safety_reviewer":
                            audits = node_output.get("audit_history", [])
                            for k, v in node_output.items():
                                if k != "audit_history":
                                    final_state[k] = v
                            final_state["audit_history"].extend(audits)
                            st.write(
                                f":material/verified_user: **Safety Reviewer (Checker):** "
                                f"`{node_output['safety_verdict']}` (Score: {node_output['safety_score']}/10)."
                            )

                elapsed = time.perf_counter() - start_time
                status.update(
                    label=f"Clinical board completed in {elapsed:.1f}s ({final_state['safety_verdict']})",
                    state="complete",
                    expanded=False,
                )
            st.session_state["last_result"] = final_state
            st.session_state["last_elapsed"] = elapsed
        except Exception as exc:
            st.error(
                f"Multi-agent execution failed: {exc}",
                title="Execution error",
                icon=":material/error:",
            )

# ------------------------------------------------------------------ Results
result = st.session_state.get("last_result")
elapsed = st.session_state.get("last_elapsed")

if result:
    st.divider()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Triage acuity", result["acuity"], border=True, height="stretch")
    m2.metric(
        "Safety audit",
        f"{result['safety_score']}/10",
        delta=result["safety_verdict"],
        border=True,
        height="stretch",
    )
    m3.metric(
        "Parallel specialists",
        str(len(result["specialist_reports"])),
        delta="Executed concurrently",
        border=True,
        height="stretch",
    )
    m4.metric(
        "Synthesis rounds",
        str(result["revision_round"]),
        delta=f"{elapsed:.1f}s total" if elapsed else None,
        border=True,
        height="stretch",
    )

    tab_report, tab_specialists, tab_audit, tab_arch = st.tabs(
        [
            ":material/assignment: Clinical report & medicines",
            ":material/groups: Parallel specialist reports",
            ":material/verified_user: Safety & reflection audit",
            ":material/hub: Architecture & benefits",
        ]
    )

    with tab_report:
        primary_disease = result.get("primary_disease") or "Pending confirmation"
        meds = result.get("recommended_medicines", [])
        hold_meds = result.get("medications_to_hold", [])

        with st.container(border=True):
            st.subheader("Clinical consultation report", anchor=False)
            r1, r2 = st.columns(2)
            with r1:
                st.markdown(f"**Primary suspected disease:** {primary_disease}")
                st.markdown(f"**Primary organ systems:** {', '.join(result['primary_systems'])}")
            with r2:
                st.markdown(f"**Triage acuity:** `{result['acuity']}`")
                st.markdown(f"**Safety audit sign-off:** `{result['safety_verdict']}` ({result['safety_score']}/10)")
            st.markdown(f"**Triage summary:** {result['triage_summary']}")

        st.subheader("Medicines needed for affected disease", anchor=False)
        if meds:
            meds_df = pd.DataFrame(meds).rename(
                columns={
                    "medicine_name": "Medicine",
                    "indication": "Indication",
                    "dose_and_route": "Dose & route",
                    "safety_note": "Safety & monitoring note",
                }
            )
            st.dataframe(
                meds_df,
                hide_index=True,
                alt="Recommended medicines, dosing, and safety notes for the affected disease",
            )
        else:
            st.info("No structured medication list was returned; see the narrative plan below.")

        if hold_meds:
            st.warning(
                "\n".join(f"- {item}" for item in hold_meds),
                title="Medications to hold or avoid",
                icon=":material/medication_liquid:",
            )

        st.subheader("Full clinical assessment & plan", anchor=False)
        st.markdown(result["draft_plan"])

        meds_md = "\n".join(
            f"| {m.get('medicine_name', '')} | {m.get('indication', '')} | "
            f"{m.get('dose_and_route', '')} | {m.get('safety_note', '')} |"
            for m in meds
        )
        hold_md = "\n".join(f"- {item}" for item in hold_meds) if hold_meds else "- None flagged"
        full_report_md = (
            f"# ClinicalDx Consultation Report\n"
            f"- **Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
            f"- **Primary Suspected Disease:** {primary_disease}\n"
            f"- **Triage Acuity:** {result['acuity']}\n"
            f"- **Primary Organ Systems:** {', '.join(result['primary_systems'])}\n"
            f"- **Safety Audit:** {result['safety_verdict']} ({result['safety_score']}/10)\n\n"
            f"## Patient Case\n{result['patient_case']}\n\n"
            f"## Recommended Medicines for Affected Disease\n"
            f"| Medicine | Indication | Dose & Route | Safety & Monitoring Note |\n"
            f"|---|---|---|---|\n"
            f"{meds_md}\n\n"
            f"## Medications to Hold or Avoid\n{hold_md}\n\n"
            f"## Clinical Assessment & Management Plan\n{result['draft_plan']}\n"
        )
        st.download_button(
            label="Download complete clinical report (Markdown)",
            data=full_report_md,
            file_name="clinicaldx_report.md",
            mime="text/markdown",
            icon=":material/download:",
        )

    with tab_specialists:
        reports = result["specialist_reports"]
        if reports:
            cols = st.columns(len(reports))
            for col, rep in zip(cols, reports):
                with col:
                    with st.container(border=True, height="stretch"):
                        st.subheader(rep["specialist"], anchor=False)
                        st.markdown(rep["report"])

    with tab_audit:
        for entry in result["audit_history"]:
            verdict = entry["verdict"]
            with st.container(border=True):
                st.markdown(
                    f"**Round {entry['round']} — Verdict:** `{verdict}` | "
                    f"**Safety Score:** {entry['score']}/10"
                )
                if entry["issues"]:
                    st.markdown("**Issues flagged:**")
                    for issue in entry["issues"]:
                        st.markdown(f"- {issue}")
                else:
                    st.success("No safety gaps or contraindications flagged.", icon=":material/check_circle:")
                if entry["instructions"] and entry["instructions"].lower() != "none":
                    st.info(entry["instructions"], title="Revision instructions")

    with tab_arch:
        st.subheader("Why multi-agent instead of a single LLM prompt?", anchor=False)
        b1, b2, b3 = st.columns(3)
        with b1:
            with st.container(border=True, height="stretch"):
                st.markdown("**:material/bolt: Parallel speed (Orchestrator-Workers)**")
                st.markdown(
                    "Differential Diagnosis, Diagnostic Workup, and Pharmacology run concurrently via LangGraph `Send`, "
                    "reducing end-to-end latency compared to sequential prompting."
                )
        with b2:
            with st.container(border=True, height="stretch"):
                st.markdown("**:material/construction: Tool & prompt specialization**")
                st.markdown(
                    "Each specialist has focused clinical instructions and isolated tools "
                    "(`lookup_disease_criteria`, `lookup_diagnostic_panel`, `check_drug_safety`), "
                    "preventing cross-domain cognitive overload."
                )
        with b3:
            with st.container(border=True, height="stretch"):
                st.markdown("**:material/shield: Maker-Checker safety reflection**")
                st.markdown(
                    "An independent Safety Reviewer audits the synthesized plan against allergies, "
                    "renal/hepatic comorbidities, and red-flag mimics before final sign-off."
                )
