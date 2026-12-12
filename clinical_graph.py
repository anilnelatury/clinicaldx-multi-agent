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


class ClinicalState(TypedDict):
    patient_case: str
    acuity: str
    primary_systems: list[str]
    triage_summary: str
    specialist_reports: Annotated[list[dict], operator.add]
    draft_plan: str
    revision_round: int
    safety_verdict: str
    safety_score: int
    safety_issues: list[str]
    revision_instructions: str
    audit_history: Annotated[list[dict], operator.add]


class SpecialistInput(TypedDict):
    patient_case: str
    acuity: str
    triage_summary: str
    role: str


def build_clinical_graph(api_key: str):
    """Build and compile the multi-agent LangGraph workflow using Groq gpt-oss-120b."""
    base_model = ChatGroq(
        model=GROQ_MODEL,
        api_key=api_key,
        temperature=0.0,
        max_tokens=1600,
        reasoning_effort="low",
        max_retries=6,
    )
    specialist_model = ChatGroq(
        model=GROQ_MODEL,
        api_key=api_key,
        temperature=0.1,
        max_tokens=1500,
        reasoning_effort="low",
        max_retries=6,
    )

    triage_llm = base_model.with_structured_output(
        TriageAssessment, method="json_schema", strict=True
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
            "Provide a ranked Top-4 differential diagnosis with likelihood (High/Moderate/Low), "
            "supporting vs. refuting features, and critical 'must-not-miss' life-threatening mimics. "
            "Be concise, structured with markdown bullets, and grounded in the patient's data."
        ),
    )

    diagnostics_agent = create_agent(
        model=specialist_model,
        tools=[lookup_diagnostic_panel],
        system_prompt=(
            "You are a Diagnostic Workup & Laboratory Strategist. "
            "Use lookup_diagnostic_panel to verify high-yield tests. "
            "Output a prioritized workup split into: (1) Immediate Bedside/STAT Tests, "
            "(2) Targeted Labs & Cultures, and (3) Imaging & Confirmatory Studies, "
            "with a brief clinical rationale for each."
        ),
    )

    pharmacology_agent = create_agent(
        model=specialist_model,
        tools=[check_drug_safety],
        system_prompt=(
            "You are a Clinical Pharmacology & Medication Safety Specialist. "
            "Use check_drug_safety to screen the patient's current medications, comorbidities, "
            "and likely empiric/symptomatic treatments. Explicitly list: "
            "(1) Medications to HOLD or AVOID (and why), "
            "(2) Safe empiric/initial therapy options adjusted for organ function & allergies, and "
            "(3) Key monitoring parameters (e.g., K+, Cr, INR, QTc)."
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
        roles = ["differential", "diagnostics", "pharmacology"]
        return [
            Send(
                f"{role}_specialist",
                {
                    "patient_case": state["patient_case"],
                    "acuity": state["acuity"],
                    "triage_summary": state["triage_summary"],
                    "role": role,
                },
            )
            for role in roles
        ]

    def _run_specialist(agent, title: str, state: SpecialistInput) -> dict:
        prompt = (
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
            "You are the Attending Chief Medical Synthesizer. Integrate the parallel specialist reports "
            "into a clear, actionable Clinical Assessment & Management Plan for the treating physician.\n\n"
            "Required sections:\n"
            "1. **Clinical Summary & Acuity**\n"
            "2. **Ranked Differential Diagnosis** (including must-not-miss mimics)\n"
            "3. **Prioritized Diagnostic Workup** (STAT vs. follow-up)\n"
            "4. **Safe Initial Management & Medication Adjustments** (explicitly honoring allergies, renal/hepatic function, and drugs to hold)\n"
            "5. **Red Flags, Escalation Criteria & Disposition**\n\n"
            f"Patient Case:\n{state['patient_case']}\n\n"
            f"Triage: {state['acuity']} — {state['triage_summary']}\n\n"
            f"Specialist Reports:\n{reports_text}"
            f"{feedback_block}"
        )
        reply = base_model.invoke(prompt)
        return {
            "draft_plan": reply.content.strip(),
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
    builder.add_node("clinical_synthesizer", clinical_synthesizer)
    builder.add_node("safety_reviewer", safety_reviewer)

    builder.add_edge(START, "triage_router")
    builder.add_conditional_edges(
        "triage_router",
        dispatch_specialists,
        ["differential_specialist", "diagnostics_specialist", "pharmacology_specialist"],
    )
    builder.add_edge("differential_specialist", "clinical_synthesizer")
    builder.add_edge("diagnostics_specialist", "clinical_synthesizer")
    builder.add_edge("pharmacology_specialist", "clinical_synthesizer")
    builder.add_edge("clinical_synthesizer", "safety_reviewer")
    builder.add_conditional_edges(
        "safety_reviewer",
        route_after_review,
        {"revise": "clinical_synthesizer", "done": END},
    )

    return builder.compile()
