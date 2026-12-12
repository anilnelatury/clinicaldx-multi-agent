"""Clinical knowledge and safety tools for the Disease Multi-Agent System."""

from langchain_core.tools import tool

DISEASE_CRITERIA_DB: dict[str, str] = {
    "sepsis": (
        "Sepsis / Septic Shock: Suspected or documented infection + acute organ dysfunction "
        "(SOFA >= 2; bedside qSOFA >= 2: RR >= 22, altered mentation GCS < 15, SBP <= 100 mmHg). "
        "Red flags: lactate >= 2 mmol/L (shock if >= 4 or vasopressor need), mottling, oliguria."
    ),
    "dka": (
        "Diabetic Ketoacidosis (DKA): Triad of hyperglycemia (glucose > 250 mg/dL, or euglycemic DKA on SGLT2i), "
        "ketonemia/ketonuria, and high-anion-gap metabolic acidosis (pH < 7.30, HCO3 < 18 mEq/L). "
        "Red flags: Kussmaul respirations, severe hypokalemia (< 3.3 mEq/L before insulin), cerebral edema."
    ),
    "pulmonary embolism": (
        "Pulmonary Embolism (PE): Acute dyspnea, pleuritic chest pain, tachycardia, hypoxemia. "
        "Evaluate Wells score (DVT signs, HR > 100, immobilization/surgery <= 4 wks, prior VTE, hemoptysis, malignancy). "
        "Red flags: hemodynamic instability (massive PE), RV strain on echo/CTPA, elevated troponin/BNP."
    ),
    "acute coronary syndrome": (
        "Acute Coronary Syndrome (ACS): Substernal chest pressure radiating to arm/jaw, diaphoresis, dyspnea; "
        "atypical in elderly, women, and diabetics (epigastric pain, fatigue, syncope). "
        "Red flags: ST-elevation/depression, dynamic T-wave inversion, rising hs-troponin, cardiogenic shock."
    ),
    "meningitis": (
        "Bacterial Meningitis: Classic triad (fever, nuchal rigidity, altered mental status) + headache/photophobia. "
        "Red flags: petechial/purpuric rash (meningococcemia), papilledema/focal deficits (CT head before LP), seizures."
    ),
    "acute pancreatitis": (
        "Acute Pancreatitis: Diagnosed by >= 2 of 3: (1) epigastric pain radiating to the back, "
        "(2) serum lipase/amylase >= 3x upper limit of normal, (3) characteristic imaging findings. "
        "Common triggers: gallstones, alcohol, hypertriglyceridemia (> 1000 mg/dL), drugs. Red flags: SIRS, BISAP >= 3."
    ),
    "cholangitis": (
        "Acute Cholangitis: Charcot triad (fever, RUQ pain, jaundice); Reynolds pentad adds hypotension and altered mentation. "
        "Red flags: septic shock, biliary obstruction requiring urgent ERCP decompression."
    ),
    "dengue": (
        "Dengue Fever / Severe Dengue: High fever, retro-orbital pain, myalgia/arthralgia, maculopapular rash, "
        "thrombocytopenia, leukopenia. Warning signs: severe abdominal pain, persistent vomiting, mucosal bleed, "
        "rising hematocrit with falling platelets (plasma leakage)."
    ),
    "pneumonia": (
        "Community-Acquired Pneumonia (CAP): Fever, productive cough, dyspnea, pleuritic pain, focal crackles/consolidation. "
        "Assess CURB-65 (Confusion, Urea > 7 mmol/L, RR >= 30, BP < 90/60, Age >= 65). "
        "Red flags: SpO2 < 90%, multilobar infiltrates, septic shock."
    ),
    "heart failure": (
        "Acute Decompensated Heart Failure (ADHF): Orthopnea, PND, peripheral edema, bibasilar rales, elevated JVP, S3. "
        "Triggers: ischemia, arrhythmia (AFib), dietary/med non-adherence, infection, renal dysfunction."
    ),
    "lupus": (
        "Systemic Lupus Erythematosus (SLE) Flare: Fever, malar/discoid rash, inflammatory arthralgia, serositis, "
        "cytopenias, proteinuria/active urine sediment (lupus nephritis). Red flags: rapidly rising creatinine, CNS lupus."
    ),
}

DIAGNOSTIC_PANELS_DB: dict[str, str] = {
    "sepsis": "STAT: 2 sets blood cultures (before antibiotics), serum lactate, CBC, CMP, procalcitonin, UA/urine culture, CXR.",
    "dka": "STAT: VBG/ABG, BMP (anion gap & K+), serum beta-hydroxybutyrate, UA, plasma glucose, HbA1c, ECG (hyperkalemia check).",
    "pulmonary embolism": "STAT: ECG, CXR, troponin, BNP; D-dimer if low/intermediate pretest probability; CTPA (or V/Q if severe renal failure/contrast allergy); lower-extremity venous Doppler.",
    "acute coronary syndrome": "STAT: 12-lead ECG within 10 min (serial q15-30m), serial hs-troponin I/T, BMP, CBC, lipid panel, CXR, bedside echo.",
    "meningitis": "STAT: Blood cultures x2, CBC, CMP, coagulation panel; CT head before LP if focal deficit/papilledema/immunocompromised/seizure; LP for CSF cell count, protein, glucose, Gram stain, culture, PCR.",
    "acute pancreatitis": "STAT: Serum lipase, CMP (LFTs/bilirubin for biliary etiology), CBC, triglycerides, calcium, RUQ ultrasound (gallstones/CBD dilation), CT abdomen with contrast if unclear or worsening at 48-72h.",
    "cholangitis": "STAT: CMP (cholestatic LFTs, direct bilirubin), CBC, blood cultures, lipase, coagulation panel, RUQ ultrasound (biliary dilation) -> MRCP/ERCP.",
    "dengue": "STAT: CBC with hematocrit & platelets (serial), NS1 antigen (days 1-5) or IgM/IgG serology, LFTs, renal panel; rule out malaria (thick/thin smear or RDT) and enteric fever.",
    "pneumonia": "STAT: CXR (PA/lateral), pulse oximetry/ABG if hypoxic, CBC, BMP, blood cultures (if severe/hospitalized), sputum Gram stain/culture, respiratory viral PCR, urinary Legionella/pneumococcal Ag if severe.",
    "heart failure": "STAT: BNP or NT-proBNP, ECG, hs-troponin, CXR, BMP (renal function & electrolytes), CBC, TSH, transthoracic echocardiogram.",
    "lupus": "STAT: CBC, CMP, urinalysis with microscopy + urine protein/creatinine ratio, ESR/CRP, ANA, anti-dsDNA, C3/C4 complement levels, blood cultures to exclude infection.",
}

DRUG_SAFETY_DB: dict[str, str] = {
    "metformin": (
        "Metformin: CONTRAINDICATED if eGFR < 30 mL/min/1.73m2, acute metabolic acidosis (including DKA), "
        "severe hypoxia, or acute sepsis/shock due to lactic acidosis risk. Hold during acute illness & iodinated contrast if eGFR < 60."
    ),
    "nsaid": (
        "NSAIDs (ibuprofen, naproxen, ketorolac, diclofenac): AVOID in CKD/AKI, active GI bleed/peptic ulcer, "
        "decompensated heart failure, cirrhosis, or thrombocytopenia (e.g., dengue). Increases bleeding risk with anticoagulants."
    ),
    "warfarin": (
        "Warfarin: Narrow therapeutic index (check INR). Major bleeding risk with NSAIDs, antiplatelets, and CYP2C9/3A4 inhibitors "
        "(e.g.,TMP-SMX, fluconazole, metronidazole, amiodarone). Reverse acute major bleed with 4-factor PCC + IV vitamin K."
    ),
    "fluoroquinolone": (
        "Fluoroquinolones (levofloxacin, ciprofloxacin, moxifloxacin): QT prolongation risk (avoid with other QT-prolonging drugs "
        "or hypokalemia/hypomagnesemia), tendonitis/rupture risk (elderly, steroids), CNS effects, aortic aneurysm caution."
    ),
    "ace inhibitor": (
        "ACE Inhibitors / ARBs (lisinopril, enalapril, losartan): AVOID in pregnancy, angioedema history, bilateral renal artery stenosis, "
        "or hyperkalemia (K+ > 5.5). Hold temporarily in acute volume depletion/sepsis/AKI ('sick day' rule)."
    ),
    "beta blocker": (
        "Beta-blockers (metoprolol, propranolol, carvedilol): Avoid non-selective agents in severe asthma/COPD bronchospasm; "
        "avoid in decompensated cardiogenic shock, severe bradycardia, or 2nd/3rd-degree AV block."
    ),
    "insulin": (
        "IV Regular Insulin (DKA): Check serum K+ BEFORE starting. If K+ < 3.3 mEq/L, hold insulin and replete potassium first "
        "to prevent fatal arrhythmia. Monitor glucose q1h and electrolytes q2-4h."
    ),
    "piperacillin": (
        "Piperacillin-tazobactam: Broad-spectrum beta-lactam; check penicillin/beta-lactam allergy history. "
        "Adjust dose for CrCl < 40 mL/min. Caution when combined with vancomycin (increased AKI risk)."
    ),
    "vancomycin": (
        "Vancomycin: Nephrotoxic—monitor trough/AUC levels and serum creatinine, especially with piperacillin-tazobactam or aminoglycosides. "
        "Infuse slowly (>= 60 min) to prevent infusion reaction."
    ),
    "steroid": (
        "Systemic Corticosteroids (prednisone, dexamethasone, methylprednisolone): Worsen hyperglycemia (can precipitate DKA/HHS), "
        "increase GI bleed risk with NSAIDs, mask infection signs, and risk adrenal crisis if stopped abruptly."
    ),
    "penicillin": (
        "Penicillins / Beta-lactams: Verify allergy phenotype (anaphylaxis/urticaria vs mild delayed rash). "
        "In severe IgE-mediated penicillin allergy, use aztreonam or fluoroquinolone/vancomycin depending on site."
    ),
}


@tool
def lookup_disease_criteria(symptom_or_condition: str) -> str:
    """Look up diagnostic criteria, differentiating features, and red flags for a disease or clinical syndrome."""
    query = symptom_or_condition.lower()
    matches = [val for key, val in DISEASE_CRITERIA_DB.items() if key in query or any(w in val.lower() for w in query.split() if len(w) > 3)]
    if not matches:
        return (
            "No exact local guideline match for '" + symptom_or_condition + "'. "
            "Available indexed syndromes: " + ", ".join(DISEASE_CRITERIA_DB.keys()) + ". "
            "Apply standard clinical pathophysiology and red-flag screening."
        )
    return "\n\n".join(matches[:4])


@tool
def lookup_diagnostic_panel(suspected_condition: str) -> str:
    """Look up recommended first-line STAT labs, imaging, and diagnostic tests for a suspected condition."""
    query = suspected_condition.lower()
    matches = [val for key, val in DIAGNOSTIC_PANELS_DB.items() if key in query or any(w in val.lower() for w in query.split() if len(w) > 3)]
    if not matches:
        return (
            "No exact panel indexed for '" + suspected_condition + "'. "
            "Standard baseline acute workup: CBC, CMP (electrolytes/renal/LFTs), lactate if toxic, ECG, and targeted imaging."
        )
    return "\n\n".join(matches[:4])


@tool
def check_drug_safety(medication_or_context: str) -> str:
    """Check drug contraindications, organ-dysfunction cautions, and major drug-drug or drug-disease interactions."""
    query = medication_or_context.lower()
    matches = [val for key, val in DRUG_SAFETY_DB.items() if key in query or any(w in query for w in key.split())]
    if not matches:
        return (
            "No specific alert indexed for '" + medication_or_context + "'. "
            "Verify renal/hepatic dosing, allergies, QT interval, and bleeding risk."
        )
    return "\n\n".join(matches[:5])


@tool
def calculate_clinical_score(score_name: str) -> str:
    """Retrieve scoring criteria for validated clinical risk scores: qSOFA, Wells PE, CURB-65, or HEART."""
    scores = {
        "qsofa": "qSOFA (Sepsis screen): RR >= 22 (+1), Altered mentation GCS < 15 (+1), SBP <= 100 mmHg (+1). Score >= 2 = high risk of poor outcome.",
        "wells": "Wells Score for PE: Clinical DVT (+3), PE #1 diagnosis (+3), HR > 100 (+1.5), Immobilization/surgery <= 4w (+1.5), Prior DVT/PE (+1.5), Hemoptysis (+1), Malignancy (+1). > 4 = PE likely (CTPA); <= 4 = D-dimer.",
        "curb": "CURB-65 (Pneumonia): Confusion (+1), BUN > 19 mg/dL (+1), RR >= 30 (+1), SBP < 90 or DBP <= 60 (+1), Age >= 65 (+1). 0-1 outpatient, 2 admit, >= 3 ICU consideration.",
        "heart": "HEART Score (Chest pain): History, ECG, Age, Risk factors, Troponin (0-2 pts each). 0-3 low risk, 4-6 moderate (observe/workup), 7-10 high risk (early invasive).",
    }
    q = score_name.lower()
    for key, val in scores.items():
        if key in q:
            return val
    return "Available scores: qSOFA, Wells PE, CURB-65, HEART."
