"""LangGraph Multi-Agent Clinical Disease System.

Patterns combined:
1. Router / Triage Step: Classifies acuity & organ systems, then fans out.
2. Orchestrator-Workers (Parallel Send): Dispatches 3 specialized tool-using
   clinical agents concurrently (Differential, Diagnostics, Pharmacology).
3. Maker-Checker Reflection Loop: Synthesizer drafts the integrated clinical
   plan; Safety Reviewer audits against allergies, meds, comorbidities & red
   flags, triggering targeted revisions when needed.
"""

import operator
from typing import Annotated, Literal

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from clinical_tools import (
    calculate_clinical_score,
    check_drug_safety,
    lookup_diagnostic_panel,
    lookup_disease_criteria,
    lookup_disease_diet,
    lookup_disease_treatment,
)

GROQ_MODEL = "openai/gpt-oss-120b"
MAX_REVISIONS = 2


class TriageAssessment(BaseModel):
    acuity: Literal["EMERGENCY", "URGENT", "ROUTINE"] = Field(
        description="Clinical acuity level based on vitals, red flags, and presentation."
    )
    primary_systems: list[str] = Field(
        description="1 to 3 primary organ systems or clinical domains involved."
    )
    triage_summary: str = Field(
        description="One concise sentence summarizing immediate clinical concern and why."
    )


class SafetyAudit(BaseModel):
    verdict: Literal["APPROVED", "REVISE"] = Field(
        description="APPROVED if safe, complete, and consistent with allergies/meds/comorbidities; REVISE if any safety gap exists."
    )
    safety_score: int = Field(
        description="Clinical safety and completeness score from 1 to 10."
    )
    issues_found: list[str] = Field(
        description="Specific omissions, contraindications, or red-flag gaps found (empty list if none)."
    )
    revision_instructions: str = Field(
        description="Actionable instructions for the synthesizer if REVISE, or 'None' if APPROVED."
    )


class MedicineRecommendation(BaseModel):
    medicine_name: str = Field(description="Generic medicine name (and class if helpful).")
    indication: str = Field(description="Target disease or symptom being treated.")
    dose_and_route: str = Field(description="Typical adult dose, route (IV/PO/SC), and frequency.")
    safety_note: str = Field(description="Allergy, renal/hepatic adjustment, or monitoring note.")


class ClinicalReport(BaseModel):
    primary_suspected_disease: str = Field(
        description="Most likely primary disease/syndrome driving the presentation."
    )
    medications_to_hold_or_avoid: list[str] = Field(
        description="Current meds to hold or drug classes strictly avoided given allergies/comorbidities/age."
    )
    recommended_medicines: list[MedicineRecommendation] = Field(
        description="Specific medicines needed for the affected disease, adjusted for allergies, age (adult vs child), and organ function."
    )
    diet_precautions: list[str] = Field(
        description="3 to 5 specific food habit precautions and drug-food interactions for the affected disease."
    )
    meal_plan_for_preference: str = Field(
        description=(
            "Detailed meal plan tailored specifically to the patient's dietary preference "
            "(Vegetarian, Non-Vegetarian, or Vegan) and age group (Adult or Child), "
            "covering Breakfast, Lunch, Snack, Dinner, and Hydration."
        )
    )
    narrative_plan: str = Field(
        description=(
            "Concise physician-ready markdown report (under 250 words) with 5 short sections: "
            "1. Clinical Summary & Acuity, 2. Ranked Differential, "
            "3. Prioritized Workup & Imaging Correlation, 4. Management & Medicines, 5. Red Flags & Disposition."
        )
    )


class IngredientSafetyAnalysis(BaseModel):
    suitability_percentage: int = Field(
        description="Overall suitability score from 0 (dangerous/avoid) to 100 (completely safe & beneficial)."
    )
    verdict: Literal["Good to Eat", "Eat with Caution", "Not Recommended / Avoid"] = Field(
        description="Good to Eat (>=75%), Eat with Caution (45-74%), Not Recommended / Avoid (<45%)."
    )
    diet_compatibility: str = Field(
        description="Whether the ingredients comply with the patient's Vegetarian, Non-Vegetarian, or Vegan preference."
    )
    flagged_ingredients: list[str] = Field(
        description="Specific ingredients from the label with clinical, allergen, or dietary reasons."
    )
    summary_explanation: str = Field(
        description="2-3 sentence clinical explanation of why this product is or isn't suitable for this patient."
    )
    safer_alternative: str = Field(
        description="One practical, safer food alternative matching the patient's diet preference and disease."
    )


class ClinicalState(TypedDict):
    patient_case: str
    diet_preference: str
    patient_group: str
    acuity: str
    primary_systems: list[str]
    triage_summary: str
    specialist_reports: Annotated[list[dict], operator.add]
    primary_disease: str
    recommended_medicines: list[dict]
    medications_to_hold: list[str]
    diet_precautions: list[str]
    meal_plan_for_preference: str
    draft_plan: str
    revision_round: int
    safety_verdict: str
    safety_score: int
    safety_issues: list[str]
    revision_instructions: str
    audit_history: Annotated[list[dict], operator.add]


class SpecialistInput(TypedDict):
    patient_case: str
    diet_preference: str
    patient_group: str
    acuity: str
    triage_summary: str
    role: str


def build_clinical_graph(api_key: str):
    """Build and compile the multi-agent LangGraph workflow using Groq gpt-oss-120b."""
    base_model = ChatGroq(
        model=GROQ_MODEL,
        api_key=api_key,
        temperature=0.0,
        max_tokens=1200,
        reasoning_effort="low",
        max_retries=8,
    )
    synthesizer_model = ChatGroq(
        model=GROQ_MODEL,
        api_key=api_key,
        temperature=0.0,
        max_tokens=1900,
        reasoning_effort="low",
        max_retries=8,
    )
    specialist_model = ChatGroq(
        model=GROQ_MODEL,
        api_key=api_key,
        temperature=0.1,
        max_tokens=750,
        reasoning_effort="low",
        max_retries=8,
    )

    triage_llm = base_model.with_structured_output(
        TriageAssessment, method="json_schema", strict=True
    )
    synthesizer_llm = synthesizer_model.with_structured_output(
        ClinicalReport, method="json_schema", strict=True
    )
    reviewer_llm = base_model.with_structured_output(
        SafetyAudit, method="json_schema", strict=True
    )

    differential_agent = create_agent(
        model=specialist_model,
        tools=[lookup_disease_criteria, calculate_clinical_score],
        system_prompt=(
            "You are a senior Internal Medicine & Differential Diagnosis Specialist. "
            "Use your tools to check disease criteria and clinical scores when relevant. "
            "Provide a ranked Top-3 differential diagnosis with likelihood (High/Moderate/Low), "
            "key supporting features, and critical 'must-not-miss' mimics. "
            "Keep your response concise (under 180 words) using short markdown bullets."
        ),
    )

    diagnostics_agent = create_agent(
        model=specialist_model,
        tools=[lookup_diagnostic_panel],
        system_prompt=(
            "You are a Diagnostic Workup & Laboratory Strategist. "
            "Use lookup_diagnostic_panel to verify high-yield tests. "
            "Output a concise prioritized workup: (1) STAT Bedside/Labs, (2) Cultures/Targeted Labs, "
            "(3) Imaging, with a one-line rationale each. Keep under 160 words."
        ),
    )

    pharmacology_agent = create_agent(
        model=specialist_model,
        tools=[lookup_disease_treatment, check_drug_safety],
        system_prompt=(
            "You are a Clinical Pharmacology & Medication Safety Specialist. "
            "Use lookup_disease_treatment for first-line/alternative medicines for the suspected disease(s), "
            "then check_drug_safety against the patient's meds, allergies, comorbidities, and patient group (Adult Male/Female vs Child). "
            "For children, ensure pediatric-safe choices and weight-based dosing notes (no aspirin, avoid fluoroquinolones if safer options exist). "
            "List concisely (under 180 words): (1) Recommended medicines, (2) Meds to HOLD/AVOID, (3) Key monitoring."
        ),
    )

    nutrition_agent = create_agent(
        model=specialist_model,
        tools=[lookup_disease_diet],
        system_prompt=(
            "You are a Clinical Nutrition & Dietetics Specialist. "
            "Use lookup_disease_diet to check disease-specific food precautions and drug-food interactions. "
            "Respect the patient's exact Dietary Preference (Vegetarian, Non-Vegetarian, or Vegan) and age group (Adult vs Child). "
            "Output concisely (under 180 words): (1) Foods/habits to avoid, (2) Tailored meal plan for their diet preference."
        ),
    )

    def triage_router(state: ClinicalState):
        assessment: TriageAssessment = triage_llm.invoke(
            "Assess the clinical acuity and primary organ systems for this patient case:\n\n"
            + state["patient_case"]
        )
        return {
            "acuity": assessment.acuity,
            "primary_systems": assessment.primary_systems,
            "triage_summary": assessment.triage_summary,
        }

    def dispatch_specialists(state: ClinicalState):
        roles = ["differential", "diagnostics", "pharmacology", "nutrition"]
        return [
            Send(
                f"{role}_specialist",
                {
                    "patient_case": state["patient_case"],
                    "diet_preference": state.get("diet_preference", "Vegetarian"),
                    "patient_group": state.get("patient_group", "Adult Male"),
                    "acuity": state["acuity"],
                    "triage_summary": state["triage_summary"],
                    "role": role,
                },
            )
            for role in roles
        ]

    def _run_specialist(agent, title: str, state: SpecialistInput) -> dict:
        prompt = (
            f"Patient Group: {state['patient_group']} | Diet Preference: {state['diet_preference']}\n"
            f"Triage Acuity: {state['acuity']} ({state['triage_summary']})\n\n"
            f"Patient Case:\n{state['patient_case']}"
        )
        result = agent.invoke({"messages": [HumanMessage(content=prompt)]})
        content = result["messages"][-1].content.strip()
        return {"specialist_reports": [{"specialist": title, "report": content}]}

    def differential_specialist(state: SpecialistInput):
        return _run_specialist(differential_agent, "Differential Diagnosis Specialist", state)

    def diagnostics_specialist(state: SpecialistInput):
        return _run_specialist(diagnostics_agent, "Diagnostic Workup Strategist", state)

    def pharmacology_specialist(state: SpecialistInput):
        return _run_specialist(pharmacology_agent, "Pharmacology & Safety Specialist", state)

    def nutrition_specialist(state: SpecialistInput):
        return _run_specialist(nutrition_agent, "Nutrition & Dietetics Specialist", state)

    def clinical_synthesizer(state: ClinicalState):
        reports_text = "\n\n".join(
            f"### {item['specialist']}\n{item['report']}"
            for item in state["specialist_reports"]
        )
        revision_round = state.get("revision_round", 0)
        feedback_block = ""
        if revision_round > 0 and state.get("revision_instructions"):
            feedback_block = (
                f"\n\nSAFETY REVIEWER CRITIQUE (Round {revision_round} - MUST ADDRESS):\n"
                f"Issues: {state.get('safety_issues', [])}\n"
                f"Instructions: {state['revision_instructions']}\n"
                f"Previous Draft:\n{state.get('draft_plan', '')}"
            )

        prompt = (
            "You are the Attending Chief Medical Synthesizer. Integrate the 4 parallel specialist reports "
            "into a clear, actionable Clinical Assessment & Treatment Report for the treating physician.\n\n"
            f"Patient Group: {state.get('patient_group', 'Adult')} | Diet Preference: {state.get('diet_preference', 'Vegetarian')}\n"
            "Make sure `recommended_medicines` lists every specific medicine needed for the suspected affected disease "
            "(adjusted for age/adult-vs-child, allergies, and organ function), `medications_to_hold_or_avoid` lists drugs to stop/avoid, "
            "and `diet_precautions` + `meal_plan_for_preference` provide disease-safe nutrition strictly matching their diet preference.\n\n"
            f"Patient Case:\n{state['patient_case']}\n\n"
            f"Triage: {state['acuity']} — {state['triage_summary']}\n\n"
            f"Specialist Reports:\n{reports_text}"
            f"{feedback_block}"
        )
        report: ClinicalReport = synthesizer_llm.invoke(prompt)
        return {
            "primary_disease": report.primary_suspected_disease,
            "recommended_medicines": [m.model_dump() for m in report.recommended_medicines],
            "medications_to_hold": report.medications_to_hold_or_avoid,
            "diet_precautions": report.diet_precautions,
            "meal_plan_for_preference": report.meal_plan_for_preference.strip(),
            "draft_plan": report.narrative_plan.strip(),
            "revision_round": revision_round + 1,
        }

    def safety_reviewer(state: ClinicalState):
        audit: SafetyAudit = reviewer_llm.invoke(
            "You are an independent Clinical Safety & Quality Reviewer (Checker). "
            "Audit the synthesized clinical plan against the original patient case.\n"
            "Verify: (1) No contraindicated drugs given allergies, comorbidities, or current meds; "
            "(2) Life-threatening mimics and red flags are addressed; "
            "(3) STAT diagnostics and disposition are appropriate for the acuity.\n"
            "Approve if safe and thorough; request REVISE only for genuine clinical safety or completeness gaps.\n\n"
            f"Patient Case:\n{state['patient_case']}\n\n"
            f"Synthesized Plan (Round {state['revision_round']}):\n{state['draft_plan']}"
        )
        audit_entry = {
            "round": state["revision_round"],
            "verdict": audit.verdict,
            "score": audit.safety_score,
            "issues": audit.issues_found,
            "instructions": audit.revision_instructions,
        }
        return {
            "safety_verdict": audit.verdict,
            "safety_score": audit.safety_score,
            "safety_issues": audit.issues_found,
            "revision_instructions": audit.revision_instructions,
            "audit_history": [audit_entry],
        }

    def route_after_review(state: ClinicalState):
        if state["safety_verdict"] == "APPROVED":
            return "done"
        if state["revision_round"] >= MAX_REVISIONS + 1:
            return "done"
        return "revise"

    builder = StateGraph(ClinicalState)
    builder.add_node("triage_router", triage_router)
    builder.add_node("differential_specialist", differential_specialist)
    builder.add_node("diagnostics_specialist", diagnostics_specialist)
    builder.add_node("pharmacology_specialist", pharmacology_specialist)
    builder.add_node("nutrition_specialist", nutrition_specialist)
    builder.add_node("clinical_synthesizer", clinical_synthesizer)
    builder.add_node("safety_reviewer", safety_reviewer)

    builder.add_edge(START, "triage_router")
    builder.add_conditional_edges(
        "triage_router",
        dispatch_specialists,
        [
            "differential_specialist",
            "diagnostics_specialist",
            "pharmacology_specialist",
            "nutrition_specialist",
        ],
    )
    builder.add_edge("differential_specialist", "clinical_synthesizer")
    builder.add_edge("diagnostics_specialist", "clinical_synthesizer")
    builder.add_edge("pharmacology_specialist", "clinical_synthesizer")
    builder.add_edge("nutrition_specialist", "clinical_synthesizer")
    builder.add_edge("clinical_synthesizer", "safety_reviewer")
    builder.add_conditional_edges(
        "safety_reviewer",
        route_after_review,
        {"revise": "clinical_synthesizer", "done": END},
    )

    return builder.compile()


def analyze_food_ingredients(
    api_key: str,
    ingredients_text: str,
    product_name: str,
    patient_context: str,
    primary_disease: str,
    diet_preference: str,
    patient_group: str,
) -> IngredientSafetyAnalysis:
    """Evaluate packaged food ingredients for a patient and return a suitability percentage & verdict."""
    model = ChatGroq(
        model=GROQ_MODEL,
        api_key=api_key,
        temperature=0.0,
        max_tokens=1100,
        reasoning_effort="low",
        max_retries=6,
    ).with_structured_output(IngredientSafetyAnalysis, method="json_mode")

    prompt = (
        "You are a Clinical Nutrition & Food Safety Auditor. Evaluate whether this packaged food product "
        "is safe and suitable for the patient based on their affected disease, medications, allergies, "
        "age/demographic group, and dietary preference.\n\n"
        f"Product Name: {product_name or 'Packaged Food Item'}\n"
        f"Ingredients / Nutrition Label:\n{ingredients_text}\n\n"
        f"Affected / Suspected Disease: {primary_disease or 'See clinical context'}\n"
        f"Patient Group: {patient_group}\n"
        f"Dietary Preference: {diet_preference}\n"
        f"Patient Clinical Context:\n{patient_context}\n\n"
        "Respond ONLY with valid JSON containing these exact keys:\n"
        '- "suitability_percentage": integer 0 to 100\n'
        '- "verdict": one of "Good to Eat", "Eat with Caution", or "Not Recommended / Avoid"\n'
        '- "diet_compatibility": string\n'
        '- "flagged_ingredients": list of strings\n'
        '- "summary_explanation": string\n'
        '- "safer_alternative": string\n\n'
        "If it violates their Vegan/Vegetarian diet or triggers an allergy or dangerous drug-food/disease-food interaction, "
        "score low (< 45) and set verdict to 'Not Recommended / Avoid'."
    )
    return model.invoke(prompt)
