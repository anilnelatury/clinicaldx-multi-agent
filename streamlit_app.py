"""ClinicalDx — Multi-Agent Disease Triage, Parallel Workup, Diet & Safety Review."""

import io
import os
import time
from datetime import datetime

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from PIL import Image, ImageStat
from pypdf import PdfReader

from clinical_graph import GROQ_MODEL, analyze_food_ingredients, build_clinical_graph

load_dotenv()

st.set_page_config(
    page_title="ClinicalDx — Multi-agent disease board",
    page_icon=":material/medical_services:",
    layout="wide",
)

PATIENT_GROUPS = ["Adult Male", "Adult Female", "Child (Male)", "Child (Female)"]
DIET_OPTIONS = ["Vegetarian", "Non-Vegetarian", "Vegan"]
IMAGING_MODALITIES = ["None", "X-Ray", "CT Scan", "MRI"]

DISEASE_OPTIONS = [
    "Auto-detect from symptoms",
    "Sepsis / Septic Shock",
    "Diabetic Ketoacidosis (DKA)",
    "Pulmonary Embolism (PE)",
    "Acute Coronary Syndrome (ACS)",
    "Bacterial Meningitis",
    "Acute Pancreatitis",
    "Acute Cholangitis",
    "Dengue Fever",
    "Community-Acquired Pneumonia",
    "Acute Decompensated Heart Failure",
    "Systemic Lupus Erythematosus (SLE)",
    "Typhoid / Enteric Fever",
    "Malaria",
    "Chronic Kidney Disease (CKD) Flare",
    "Asthma / COPD Exacerbation",
    "Acute Ischemic Stroke / TIA",
    "Acute Appendicitis",
    "Acute Viral Hepatitis",
]

SAMPLE_CASES = {
    "Adult Male: Sepsis + DKA overlap (CKD on metformin)": {
        "patient_group": "Adult Male",
        "age_text": "64 years",
        "weight_kg": "74",
        "diet_preference": "Vegetarian",
        "focus_disease": "Auto-detect from symptoms",
        "vitals": "T 38.9 C, HR 118 bpm, BP 92/58 mmHg, RR 26/min, SpO2 94% on RA",
        "hpi": (
            "3 days of progressive dysuria, flank pain, nausea, vomiting, and confusion since this morning. "
            "Fruity breath odor noted. Decreased urine output over 24 hours."
        ),
        "comorbidities": "Type 2 diabetes mellitus, Stage 3b CKD (baseline eGFR 38), hypertension",
        "medications": "Metformin 1000 mg BID, Lisinopril 20 mg daily, Empagliflozin 10 mg daily",
        "allergies": "Penicillin (anaphylaxis/urticaria)",
        "imaging_modality": "CT Scan",
        "imaging_findings": "Non-contrast CT abdomen/pelvis: Left perinephric fat stranding and mild hydronephrosis; no obstructing calculus.",
    },
    "Child (Female): Severe pneumonia & wheezing (6 yrs)": {
        "patient_group": "Child (Female)",
        "age_text": "6 years",
        "weight_kg": "20",
        "diet_preference": "Non-Vegetarian",
        "focus_disease": "Community-Acquired Pneumonia",
        "vitals": "T 39.1 C, HR 132 bpm, BP 94/60 mmHg, RR 34/min, SpO2 90% on RA",
        "hpi": (
            "4 days of high fever, productive cough, fast breathing, and subcostal retractions. "
            "Poor oral intake today and persistent wheezing."
        ),
        "comorbidities": "Mild persistent childhood asthma",
        "medications": "Albuterol inhaler PRN",
        "allergies": "No known drug allergies (NKDA)",
        "imaging_modality": "X-Ray",
        "imaging_findings": "CXR PA: Right lower lobe alveolar consolidation with air bronchograms; mild hyperinflation; no pleural effusion.",
    },
    "Adult Female: Acute chest pain & dyspnea (post-op on warfarin)": {
        "patient_group": "Adult Female",
        "age_text": "58 years",
        "weight_kg": "78",
        "diet_preference": "Vegan",
        "focus_disease": "Pulmonary Embolism (PE)",
        "vitals": "T 37.3 C, HR 112 bpm, BP 104/68 mmHg, RR 24/min, SpO2 89% on RA",
        "hpi": (
            "Sudden-onset pleuritic right-sided chest pain and dyspnea 10 days after total knee arthroplasty. "
            "Mild hemoptysis once this morning. Left calf swelling and tenderness."
        ),
        "comorbidities": "Atrial fibrillation, osteoarthritis, obesity, prior peptic ulcer",
        "medications": "Warfarin 5 mg daily (missed last 5 days around surgery), Metoprolol 50 mg daily",
        "allergies": "Iodinated contrast (mild hives); Aspirin (GI bleed)",
        "imaging_modality": "MRI",
        "imaging_findings": "Lower extremity venous Doppler + MRA chest (contrast-sparing): Left popliteal DVT; filling defect in right interlobar pulmonary artery.",
    },
    "Adult Female: Fever, rash & arthralgia (dengue vs autoimmune)": {
        "patient_group": "Adult Female",
        "age_text": "29 years",
        "weight_kg": "58",
        "diet_preference": "Vegetarian",
        "focus_disease": "Dengue Fever",
        "vitals": "T 38.7 C, HR 106 bpm, BP 102/66 mmHg, RR 18/min, SpO2 98% on RA",
        "hpi": (
            "5 days of high fever, retro-orbital headache, severe myalgia, symmetric wrist/knee arthralgia, "
            "and a diffuse maculopapular rash. Developed mild gum bleeding today."
        ),
        "comorbidities": "History of mild intermittent asthma",
        "medications": "Taking OTC Ibuprofen 600 mg TID for joint pain",
        "allergies": "Sulfa drugs (rash)",
        "imaging_modality": "None",
        "imaging_findings": "",
    },
}

SAMPLE_FOOD_PRODUCTS = {
    "Instant Salted Masala Noodles": (
        "Product: Instant Salted Masala Noodles\n"
        "Ingredients: Refined wheat flour (maida), palm oil, iodized salt, monosodium glutamate (MSG), "
        "garlic powder, onion powder, chili, turmeric, potassium chloride, hydrolyzed vegetable protein, "
        "maltodextrin, sugar. Sodium: 1180 mg per serving. Potassium: 420 mg per serving."
    ),
    "Whey & Peanut Protein Bar": (
        "Product: High-Protein Whey & Peanut Bar\n"
        "Ingredients: Whey protein isolate (milk), roasted peanuts, honey, glucose syrup, dark chocolate coating "
        "(sugar, cocoa butter, milk solids, soy lecithin), chicory root fiber, sea salt. "
        "Protein: 20 g, Added Sugar: 14 g, Potassium: 280 mg."
    ),
    "Oats, Chia & Almond Unsweetened Bowl": (
        "Product: Plain Rolled Oats, Chia & Almond Mix\n"
        "Ingredients: 100% whole grain rolled oats, chia seeds, sliced almonds, ground flaxseed, cinnamon. "
        "Added Sugar: 0 g, Sodium: 5 mg, Fiber: 9 g."
    ),
    "Carbonated Cola Soft Drink": (
        "Product: Classic Cola Soda (350 mL)\n"
        "Ingredients: Carbonated water, high-fructose corn syrup (39 g sugar), caramel color, phosphoric acid, "
        "natural flavors, caffeine (34 mg)."
    ),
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


def extract_uploaded_document_text(uploaded_file) -> str:
    """Extract readable text from an uploaded PDF, TXT, or MD medical document."""
    if uploaded_file is None:
        return ""
    name = uploaded_file.name.lower()
    raw_bytes = uploaded_file.getvalue()
    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages[:15]]
        return "\n".join(pages).strip()[:6000]
    return raw_bytes.decode("utf-8", errors="replace").strip()[:6000]


def inspect_uploaded_image(uploaded_image) -> tuple[Image.Image | None, str]:
    """Load uploaded X-ray/CT/MRI or food cover image and compute basic image metadata."""
    if uploaded_image is None:
        return None, ""
    img = Image.open(uploaded_image)
    gray = img.convert("L")
    stat = ImageStat.Stat(gray)
    meta = (
        f"File: {uploaded_image.name} | Format: {img.format or 'Image'} | "
        f"Resolution: {img.width}x{img.height}px | Mean intensity: {stat.mean[0]:.1f}/255"
    )
    return img, meta


def init_session_state():
    default_case = SAMPLE_CASES["Adult Male: Sepsis + DKA overlap (CKD on metformin)"]
    for key, val in default_case.items():
        st.session_state.setdefault(key, val)
    st.session_state.setdefault("last_result", None)
    st.session_state.setdefault("last_elapsed", None)
    st.session_state.setdefault("food_analysis", None)
    st.session_state.setdefault("food_product_name", "Instant Salted Masala Noodles")
    st.session_state.setdefault("food_ingredients", SAMPLE_FOOD_PRODUCTS["Instant Salted Masala Noodles"])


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
        for field, val in sample.items():
            st.session_state[field] = val
        st.rerun()

    st.divider()
    st.subheader("4-Specialist parallel board", anchor=False)
    st.markdown(
        "- **Stage 1 (Router):** Triage acuity & organ systems\n"
        "- **Stage 2 (Parallel workers):** Differential, Diagnostics/Imaging, Pharmacology & Nutrition agents\n"
        "- **Stage 3 (Maker-Checker):** Chief Synthesizer + Safety Reviewer loop"
    )

    st.divider()
    st.warning(
        "Educational clinical decision-support prototype. Always verify imaging, pediatric dosing, "
        "and diet plans with a licensed physician.",
        title="Clinical disclaimer",
        icon=":material/health_and_safety:",
    )

# ------------------------------------------------------------------ Header
st.title("ClinicalDx: Multi-agent disease consultation", anchor=False)
st.caption(
    "Adult & pediatric multi-system diagnosis, X-ray/CT/MRI & prior-record integration, "
    "medicines for the affected disease, tailored Veg/Non-Veg/Vegan diet, and food-label safety scoring."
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

# ------------------------------------------------------------------ Intake & Uploads
with st.container(border=True):
    st.subheader("1. Patient demographics, diet & disease focus", anchor=False)
    d1, d2, d3 = st.columns([2, 1, 1])
    with d1:
        patient_group = st.segmented_control(
            "Patient group",
            options=PATIENT_GROUPS,
            key="patient_group",
        )
        if not patient_group:
            patient_group = "Adult Male"
    with d2:
        age_text = st.text_input("Age", key="age_text", placeholder="e.g., 64 years or 6 years")
    with d3:
        weight_kg = st.text_input("Weight (kg)", key="weight_kg", placeholder="e.g., 70 or 20")

    f1, f2 = st.columns([1, 1])
    with f1:
        diet_preference = st.segmented_control(
            "Dietary preference",
            options=DIET_OPTIONS,
            key="diet_preference",
        )
        if not diet_preference:
            diet_preference = "Vegetarian"
    with f2:
        focus_disease = st.selectbox(
            "Suspected / focus disease",
            options=DISEASE_OPTIONS,
            key="focus_disease",
        )

    st.subheader("2. Clinical history & vitals", anchor=False)
    vitals = st.text_input("Vital signs", key="vitals")
    hpi = st.text_area(
        "Chief complaint & history of present illness (HPI)",
        key="hpi",
        height=90,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        comorbidities = st.text_area("Comorbidities", key="comorbidities", height=75)
    with c2:
        medications = st.text_area("Current medications", key="medications", height=75)
    with c3:
        allergies = st.text_area("Allergies", key="allergies", height=75)

    st.subheader("3. Imaging scan (X-ray / CT / MRI) & previous medical document", anchor=False)
    img_col, doc_col = st.columns(2)

    with img_col:
        imaging_modality = st.segmented_control(
            "Imaging modality",
            options=IMAGING_MODALITIES,
            key="imaging_modality",
        )
        if not imaging_modality:
            imaging_modality = "None"
        scan_file = st.file_uploader(
            "Upload X-ray, CT, or MRI scan image (optional)",
            type=["png", "jpg", "jpeg", "webp"],
            key="scan_uploader",
        )
        scan_meta = ""
        if scan_file is not None:
            scan_img, scan_meta = inspect_uploaded_image(scan_file)
            if scan_img is not None:
                st.image(
                    scan_img,
                    caption=scan_meta,
                    alt=f"Uploaded {imaging_modality} medical scan preview",
                    width=320,
                )
                st.caption(
                    "Note: Groq `gpt-oss-120b` is text-only; enter or paste radiology findings below so specialists correlate the scan."
                )
        imaging_findings = st.text_area(
            "Radiology scan findings / impression",
            key="imaging_findings",
            height=80,
            placeholder="Paste X-ray, CT, or MRI findings here (e.g., RLL consolidation, perinephric stranding)...",
        )

    with doc_col:
        prior_doc = st.file_uploader(
            "Upload previous medical document (PDF, TXT, MD)",
            type=["pdf", "txt", "md"],
            key="prior_doc_uploader",
        )
        prior_doc_text = ""
        if prior_doc is not None:
            try:
                prior_doc_text = extract_uploaded_document_text(prior_doc)
                st.success(f"Extracted {len(prior_doc_text)} characters from `{prior_doc.name}`.", icon=":material/description:")
                doc_preview = st.expander("Preview extracted medical document", on_change="rerun")
                if doc_preview.open:
                    with doc_preview:
                        st.text(prior_doc_text[:2000])
            except Exception as exc:
                st.error(f"Could not read `{prior_doc.name}`: {exc}", title="Document parse error")

        prior_notes = st.text_area(
            "Additional prior history / lab notes (optional)",
            key="prior_notes",
            height=80,
            placeholder="Paste prior discharge summary, creatinine trend, or recent labs...",
        )

    run_board = st.button(
        "Run multi-agent clinical board",
        type="primary",
        icon=":material/play_arrow:",
        width="stretch",
    )

# ------------------------------------------------------------------ Execution
if run_board:
    if not hpi.strip():
        st.error("Please enter a chief complaint and HPI before running the board.", title="Missing clinical history")
    else:
        imaging_block = (
            f"Imaging Modality: {imaging_modality}\n"
            f"Scan Attachment: {scan_meta or 'None'}\n"
            f"Radiology Findings: {imaging_findings.strip() or 'None provided'}"
        )
        prior_block = "\n".join(p for p in [prior_doc_text, prior_notes.strip()] if p) or "None provided"

        patient_case = (
            f"Patient Group: {patient_group} | Age: {age_text.strip() or 'Not specified'} | "
            f"Weight: {weight_kg.strip() + ' kg' if weight_kg.strip() else 'Not specified'}\n"
            f"Dietary Preference: {diet_preference}\n"
            f"Selected / Focus Disease: {focus_disease}\n"
            f"Vitals: {vitals.strip()}\n"
            f"Chief Complaint & HPI: {hpi.strip()}\n"
            f"Comorbidities: {comorbidities.strip() or 'None reported'}\n"
            f"Current Medications: {medications.strip() or 'None reported'}\n"
            f"Allergies: {allergies.strip() or 'NKDA'}\n\n"
            f"{imaging_block}\n\n"
            f"Previous Medical Document / Prior History:\n{prior_block}"
        )

        graph = get_compiled_graph(api_key)
        initial_state = {
            "patient_case": patient_case,
            "diet_preference": diet_preference,
            "patient_group": patient_group,
            "acuity": "",
            "primary_systems": [],
            "triage_summary": "",
            "specialist_reports": [],
            "primary_disease": "",
            "recommended_medicines": [],
            "medications_to_hold": [],
            "diet_precautions": [],
            "meal_plan_for_preference": "",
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
            with st.status("Running 4-specialist multi-agent clinical board...", expanded=True) as status:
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
                                f"Drafted report, medicines & {diet_preference} plan (Round {node_output['revision_round']})."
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

# ------------------------------------------------------------------ Results Tabs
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

    tab_report, tab_diet, tab_food_label, tab_specialists, tab_audit = st.tabs(
        [
            ":material/assignment: Clinical report & medicines",
            ":material/restaurant: Diet & food precautions",
            ":material/qr_code_scanner: Food label checker (%)",
            ":material/groups: Parallel specialist reports",
            ":material/verified_user: Safety & reflection audit",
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
                st.markdown(f"**Patient group:** {result.get('patient_group', 'Adult')}")
                st.markdown(f"**Primary organ systems:** {', '.join(result['primary_systems'])}")
            with r2:
                st.markdown(f"**Triage acuity:** `{result['acuity']}`")
                st.markdown(f"**Diet preference:** {result.get('diet_preference', 'Vegetarian')}")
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
        diet_prec_md = "\n".join(f"- {p}" for p in result.get("diet_precautions", [])) or "- None"
        full_report_md = (
            f"# ClinicalDx Consultation Report\n"
            f"- **Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
            f"- **Patient Group:** {result.get('patient_group', '')}\n"
            f"- **Diet Preference:** {result.get('diet_preference', '')}\n"
            f"- **Primary Suspected Disease:** {primary_disease}\n"
            f"- **Triage Acuity:** {result['acuity']}\n"
            f"- **Safety Audit:** {result['safety_verdict']} ({result['safety_score']}/10)\n\n"
            f"## Patient Case\n{result['patient_case']}\n\n"
            f"## Recommended Medicines for Affected Disease\n"
            f"| Medicine | Indication | Dose & Route | Safety & Monitoring Note |\n"
            f"|---|---|---|---|\n"
            f"{meds_md}\n\n"
            f"## Medications to Hold or Avoid\n{hold_md}\n\n"
            f"## Food Precautions\n{diet_prec_md}\n\n"
            f"## Tailored Meal Plan ({result.get('diet_preference', '')})\n"
            f"{result.get('meal_plan_for_preference', '')}\n\n"
            f"## Clinical Assessment & Management Plan\n{result['draft_plan']}\n"
        )
        st.download_button(
            label="Download complete clinical report (Markdown)",
            data=full_report_md,
            file_name="clinicaldx_report.md",
            mime="text/markdown",
            icon=":material/download:",
        )

    with tab_diet:
        st.subheader(
            f"Food precautions & {result.get('diet_preference', 'Vegetarian')} meal plan",
            anchor=False,
        )
        precautions = result.get("diet_precautions", [])
        if precautions:
            with st.container(border=True):
                st.markdown("**Disease & medication food precautions:**")
                for item in precautions:
                    st.markdown(f"- {item}")
        meal_plan = result.get("meal_plan_for_preference", "")
        if meal_plan:
            with st.container(border=True):
                st.markdown(f"**Tailored {result.get('diet_preference', '')} meal plan ({result.get('patient_group', '')}):**")
                st.markdown(meal_plan)

    with tab_food_label:
        st.subheader("Product cover & ingredients safety checker", anchor=False)
        st.caption(
            "Import or paste packaged food cover ingredients to evaluate whether it is good to eat "
            "for this patient's affected disease, medications, allergies, and diet preference."
        )

        p1, p2 = st.columns([1, 1])
        with p1:
            sample_food_key = st.selectbox(
                "Load sample packaged product cover",
                options=list(SAMPLE_FOOD_PRODUCTS.keys()),
                key="sample_food_select",
            )
            if st.button("Load sample ingredients", icon=":material/inventory_2:"):
                st.session_state["food_product_name"] = sample_food_key
                st.session_state["food_ingredients"] = SAMPLE_FOOD_PRODUCTS[sample_food_key]
                st.rerun()

            cover_img_file = st.file_uploader(
                "Upload product cover photo (optional preview)",
                type=["png", "jpg", "jpeg", "webp"],
                key="cover_img_uploader",
            )
            if cover_img_file is not None:
                c_img, c_meta = inspect_uploaded_image(cover_img_file)
                if c_img is not None:
                    st.image(c_img, caption=c_meta, alt="Uploaded packaged food cover preview", width=260)

        with p2:
            label_doc = st.file_uploader(
                "Import ingredients from TXT or PDF label",
                type=["txt", "pdf", "md"],
                key="label_doc_uploader",
            )
            if label_doc is not None:
                try:
                    extracted_label = extract_uploaded_document_text(label_doc)
                    st.session_state["food_ingredients"] = extracted_label
                    st.success(f"Imported ingredients from `{label_doc.name}`.", icon=":material/check:")
                except Exception as exc:
                    st.error(f"Could not read `{label_doc.name}`: {exc}", title="Label import error")

            food_product_name = st.text_input("Product name", key="food_product_name")
            food_ingredients = st.text_area(
                "Product cover ingredients & nutrition facts",
                key="food_ingredients",
                height=130,
            )

        if st.button("Analyze ingredients (%)", type="primary", icon=":material/fact_check:"):
            if not food_ingredients.strip():
                st.error("Please paste or import ingredients to analyze.", title="Missing ingredients")
            else:
                with st.spinner("Evaluating ingredients against disease, meds, allergies & diet..."):
                    analysis = analyze_food_ingredients(
                        api_key=api_key,
                        ingredients_text=food_ingredients.strip(),
                        product_name=food_product_name.strip(),
                        patient_context=result["patient_case"],
                        primary_disease=result.get("primary_disease", ""),
                        diet_preference=result.get("diet_preference", diet_preference),
                        patient_group=result.get("patient_group", patient_group),
                    )
                    st.session_state["food_analysis"] = analysis.model_dump()

        food_res = st.session_state.get("food_analysis")
        if food_res:
            pct = max(0, min(100, int(food_res["suitability_percentage"])))
            verdict = food_res["verdict"]
            with st.container(border=True):
                fc1, fc2 = st.columns([1, 2])
                with fc1:
                    st.metric("Suitability score", f"{pct}%", delta=verdict, border=True)
                    st.progress(pct / 100.0)
                with fc2:
                    if verdict == "Good to Eat":
                        st.success(food_res["summary_explanation"], title=f"{verdict} ({pct}%)", icon=":material/check_circle:")
                    elif verdict == "Eat with Caution":
                        st.warning(food_res["summary_explanation"], title=f"{verdict} ({pct}%)", icon=":material/warning:")
                    else:
                        st.error(food_res["summary_explanation"], title=f"{verdict} ({pct}%)", icon=":material/block:")
                    st.markdown(f"**Diet match:** {food_res['diet_compatibility']}")
                    st.markdown(f"**Safer alternative:** {food_res['safer_alternative']}")

                if food_res["flagged_ingredients"]:
                    st.markdown("**Ingredient-by-ingredient clinical & dietary flags:**")
                    for flag in food_res["flagged_ingredients"]:
                        st.markdown(f"- {flag}")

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
