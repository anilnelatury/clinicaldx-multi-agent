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
    "typhoid": (
        "Typhoid / Enteric Fever: Stepwise persistent fever, headache, abdominal pain, relative bradycardia (Faget sign), "
        "rose spots, constipation or pea-soup diarrhea. Red flags: intestinal perforation, GI hemorrhage, encephalopathy."
    ),
    "malaria": (
        "Malaria: Cyclical fever with chills/rigors, headache, myalgia, anemia, splenomegaly, thrombocytopenia. "
        "Red flags (severe P. falciparum): cerebral malaria, ARDS, hypoglycemia, severe anemia, AKI, parasitemia > 5%."
    ),
    "ckd": (
        "CKD Flare / Acute-on-Chronic Kidney Injury: Rising creatinine/BUN, oliguria, hyperkalemia, metabolic acidosis, "
        "fluid overload/pulmonary edema. Red flags: K+ >= 6.5 or ECG changes, uremic pericarditis/encephalopathy, refractory overload."
    ),
    "asthma": (
        "Asthma / COPD Exacerbation: Acute wheezing, dyspnea, chest tightness, prolonged expiration, tachypnea. "
        "Red flags: silent chest, inability to speak in full sentences, SpO2 < 90%, hypercapnia/fatigue."
    ),
    "stroke": (
        "Acute Ischemic Stroke / TIA: Sudden focal neurologic deficit (FAST: facial droop, arm weakness, speech difficulty), "
        "ataxia, vision loss. Red flags: last-known-well <= 4.5h (thrombolysis window), brainstem signs, hemorrhage on CT."
    ),
    "appendicitis": (
        "Acute Appendicitis: Periumbilical pain migrating to RLQ (McBurney point), anorexia, nausea, low-grade fever, "
        "rebound tenderness. Red flags: diffuse peritonitis (perforation), high fever, sepsis."
    ),
    "hepatitis": (
        "Acute Hepatitis: Malaise, anorexia, RUQ tenderness, jaundice, dark urine, markedly elevated AST/ALT (> 10x ULN). "
        "Red flags (acute liver failure): coagulopathy (INR >= 1.5) + hepatic encephalopathy."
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
    "typhoid": "STAT: Blood cultures (highest yield week 1), CBC, CMP/LFTs, stool/urine cultures, abdominal X-ray/CT if perforation suspected.",
    "malaria": "STAT: Thick and thin peripheral blood smears (gold standard) + malaria rapid diagnostic test (RDT), CBC, CMP, blood glucose, lactate, G6PD screen before primaquine.",
    "ckd": "STAT: BMP (K+, HCO3, Cr/BUN), 12-lead ECG (hyperkalemia), VBG, urinalysis + urine Na/Cr, renal ultrasound (rule out obstruction), CXR.",
    "asthma": "STAT: Pulse oximetry, peak expiratory flow (PEF), VBG/ABG if severe, CXR (rule out pneumothorax/pneumonia), CBC, BMP.",
    "stroke": "STAT: Non-contrast CT head IMMEDIATELY (rule out hemorrhage), fingerstick glucose, coagulation panel (PT/INR, aPTT), CBC, BMP, ECG, CT angiography head/neck.",
    "appendicitis": "STAT: CBC, CMP, urinalysis + urine hCG (if female of childbearing potential), RLQ ultrasound (preferred in children/pregnancy) or CT abdomen/pelvis with contrast.",
    "hepatitis": "STAT: CMP (AST, ALT, ALP, total/direct bilirubin), PT/INR, CBC, acetaminophen level, viral hepatitis panel (HAV IgM, HBsAg, anti-HBc IgM, HCV Ab), RUQ ultrasound.",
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


DISEASE_TREATMENT_DB: dict[str, str] = {
    "sepsis": (
        "Sepsis / Septic Shock First-Line Medicines:\n"
        "- Fluid resuscitation: Balanced crystalloids (Lactated Ringer's or Plasma-Lyte) 30 mL/kg IV within 3h.\n"
        "- Broad-spectrum IV antibiotics within 1h: Piperacillin-tazobactam 4.5 g IV q6h (OR Cefepime 2 g IV q8h) + Vancomycin 15-20 mg/kg IV q8-12h. "
        "If severe penicillin anaphylaxis: Aztreonam 2 g IV q8h + Vancomycin (or Levofloxacin 750 mg IV q24h if uro-sepsis).\n"
        "- Vasopressor (if MAP < 65 mmHg after fluids): Norepinephrine IV infusion titrated to MAP >= 65 mmHg.\n"
        "- Antipyretic: Acetaminophen 650-1000 mg PO/IV q6h PRN (avoid NSAIDs in AKI/sepsis)."
    ),
    "dka": (
        "Diabetic Ketoacidosis (DKA) First-Line Medicines:\n"
        "- IV Fluids: 0.9% NaCl 1 L/hr initially, then 0.45% NaCl or balanced crystalloid; add D5W when glucose < 200 mg/dL.\n"
        "- Insulin (ONLY if K+ >= 3.3 mEq/L): Regular Insulin 0.1 units/kg IV bolus, then 0.1 units/kg/hr IV infusion.\n"
        "- Potassium replacement: KCl 20-40 mEq/L in IV fluids if K+ 3.3-5.2 mEq/L (hold insulin & give KCl first if K+ < 3.3).\n"
        "- Hold SGLT2 inhibitors (empagliflozin) and Metformin immediately."
    ),
    "pulmonary embolism": (
        "Pulmonary Embolism (PE) First-Line Medicines:\n"
        "- Anticoagulation (start immediately if high suspicion & no active bleed): Unfractionated Heparin (UFH) IV bolus 80 units/kg + 18 units/kg/hr "
        "(preferred if renal impairment, high bleed risk, or possible thrombolysis) OR LMWH (Enoxaparin 1 mg/kg SC q12h if CrCl > 30) OR Apixaban 10 mg PO BID x7d.\n"
        "- Massive PE (hypotension): Systemic thrombolysis (Alteplase 100 mg IV over 2h) if no contraindications.\n"
        "- Supplemental O2 to keep SpO2 >= 94%."
    ),
    "acute coronary syndrome": (
        "Acute Coronary Syndrome (ACS) First-Line Medicines:\n"
        "- Antiplatelets: Aspirin 325 mg chewed STAT + P2Y12 inhibitor (Ticagrelor 180 mg load or Clopidogrel 300-600 mg load).\n"
        "- Anticoagulation: UFH IV or Enoxaparin 1 mg/kg SC q12h.\n"
        "- Anti-ischemic: Nitroglycerin 0.4 mg SL q5min x3 PRN (avoid if SBP < 90 or RV infarct); Morphine only for refractory pain.\n"
        "- High-intensity statin: Atorvastatin 80 mg PO daily; Beta-blocker (Metoprolol) once hemodynamically stable."
    ),
    "meningitis": (
        "Bacterial Meningitis First-Line Medicines (give STAT after blood cultures):\n"
        "- Empiric IV antibiotics: Ceftriaxone 2 g IV q12h + Vancomycin 15-20 mg/kg IV q8-12h; add Ampicillin 2 g IV q4h if age >= 50 or immunocompromised (Listeria). "
        "If severe beta-lactam allergy: Moxifloxacin 400 mg IV q24h + Vancomycin (+ TMP-SMX for Listeria).\n"
        "- Adjunctive steroid: Dexamethasone 0.15 mg/kg IV q6h x4 days (give before or with first antibiotic dose)."
    ),
    "acute pancreatitis": (
        "Acute Pancreatitis First-Line Medicines:\n"
        "- IV Fluids: Lactated Ringer's 5-10 mL/kg/hr initially (goal-directed, avoid over-resuscitation).\n"
        "- Analgesia: Acetaminophen 1 g IV/PO q6h + cautious IV opioids (Hydromorphone 0.5-1 mg IV q4h PRN) if severe pain.\n"
        "- Antiemetic: Ondansetron 4 mg IV q6-8h PRN.\n"
        "- Note: No prophylactic antibiotics unless documented infected necrosis or concurrent cholangitis."
    ),
    "cholangitis": (
        "Acute Cholangitis First-Line Medicines:\n"
        "- IV Fluids: Balanced crystalloids for hemodynamic stabilization.\n"
        "- Empiric biliary-penetrating IV antibiotics: Piperacillin-tazobactam 4.5 g IV q6h (OR Cefepime 2 g IV q8h + Metronidazole 500 mg IV q8h). "
        "If severe penicillin allergy: Ciprofloxacin 400 mg IV q12h + Metronidazole 500 mg IV q8h (or Aztreonam + Metronidazole + Vancomycin).\n"
        "- Urgent biliary decompression (ERCP) alongside medical therapy."
    ),
    "dengue": (
        "Dengue Fever / Severe Dengue First-Line Medicines:\n"
        "- Antipyretic/Analgesic: Acetaminophen (Paracetamol) 500-650 mg PO q6h PRN (max 3-4 g/day).\n"
        "- STRICTLY AVOID NSAIDs (ibuprofen, diclofenac, ketorolac) and Aspirin due to thrombocytopenia & severe bleeding risk.\n"
        "- Hydration: Oral rehydration solution (ORS) or cautious isotonic IV crystalloids (0.9% NaCl / LR) if warning signs or plasma leakage."
    ),
    "pneumonia": (
        "Community-Acquired Pneumonia (CAP) First-Line Medicines:\n"
        "- Inpatient non-ICU: Ceftriaxone 1-2 g IV q24h + Azithromycin 500 mg IV/PO q24h (OR respiratory fluoroquinolone: Levofloxacin 750 mg IV/PO q24h).\n"
        "- Outpatient healthy: Amoxicillin 1 g PO TID or Doxycycline 100 mg PO BID.\n"
        "- Supplemental O2 if SpO2 < 92%; antipyretic Acetaminophen PRN."
    ),
    "heart failure": (
        "Acute Decompensated Heart Failure (ADHF) First-Line Medicines:\n"
        "- IV Loop Diuretic: Furosemide 40 mg IV (or 1-2.5x home oral daily dose) to relieve congestion.\n"
        "- Vasodilator (if hypertensive/normotensive): IV Nitroglycerin or oral/SL nitrates.\n"
        "- Oxygen / NIV (BiPAP) if hypoxic or respiratory distress; hold beta-blocker only if cardiogenic shock."
    ),
    "lupus": (
        "Systemic Lupus Erythematosus (SLE) Flare First-Line Medicines:\n"
        "- Mild-moderate flare: Prednisone 0.5 mg/kg/day PO taper + continue/start Hydroxychloroquine 200-400 mg PO daily.\n"
        "- Severe organ-threatening flare (e.g., lupus nephritis/CNS): Methylprednisolone 500-1000 mg IV daily x3 days + immunosuppression (Mycophenolate mofetil or Cyclophosphamide) after ruling out infection."
    ),
    "typhoid": (
        "Typhoid / Enteric Fever First-Line Medicines:\n"
        "- Moderate-severe / hospitalized: Ceftriaxone 2 g IV q24h (pediatric: 50-75 mg/kg/day, max 2 g) for 10-14 days.\n"
        "- Uncomplicated oral: Azithromycin 1 g PO day 1 then 500 mg PO daily x6 days (pediatric: 20 mg/kg/day).\n"
        "- Supportive: Oral/IV rehydration and Acetaminophen PRN."
    ),
    "malaria": (
        "Malaria First-Line Medicines:\n"
        "- Uncomplicated P. falciparum: Artemether-lumefantrine (weight-based PO x3 days) or Atovaquone-proguanil.\n"
        "- Severe malaria: IV Artesunate 2.4 mg/kg at 0, 12, 24h (3.0 mg/kg if child < 20 kg), then switch to oral ACT.\n"
        "- Note: Check G6PD before Primaquine/Tafenoquine for P. vivax/ovale."
    ),
    "ckd": (
        "CKD Flare / Hyperkalemia First-Line Medicines:\n"
        "- Cardiac membrane stabilization (if ECG changes or K+ >= 6.5): Calcium gluconate 10% 1 g IV over 2-5 min.\n"
        "- Intracellular K+ shift: Regular insulin 5-10 units IV + Dextrose 50% 25 g IV + nebulized Albuterol 10-20 mg.\n"
        "- K+ elimination: Loop diuretic (Furosemide IV if urine output present) or Sodium zirconium cyclosilicate 10 g PO.\n"
        "- STRICTLY AVOID NSAIDs, K+-sparing diuretics, and nephrotoxins; hold ACEi/ARB/Metformin."
    ),
    "asthma": (
        "Asthma / COPD Exacerbation First-Line Medicines:\n"
        "- Short-acting bronchodilator: Albuterol 2.5-5 mg nebulized q20min x3 + Ipratropium 0.5 mg neb.\n"
        "- Systemic corticosteroid: Prednisone 40-50 mg PO (pediatric: 1-2 mg/kg, max 60 mg) or Methylprednisolone IV.\n"
        "- Severe/refractory: Magnesium sulfate 2 g IV over 20 min (pediatric: 25-50 mg/kg, max 2 g); O2 target 92-95% (88-92% in COPD)."
    ),
    "stroke": (
        "Acute Ischemic Stroke First-Line Medicines:\n"
        "- If CT excludes hemorrhage & within 4.5h without contraindications: Alteplase 0.9 mg/kg IV (max 90 mg) or Tenecteplase 0.25 mg/kg IV.\n"
        "- Antiplatelet (if NOT receiving thrombolysis, or 24h post-tPA): Aspirin 160-325 mg PO/PR.\n"
        "- BP management: Labetalol or Nicardipine IV only if BP > 185/110 (pre-tPA) or > 220/120 (non-tPA)."
    ),
    "appendicitis": (
        "Acute Appendicitis First-Line Medicines:\n"
        "- Pre-op IV antibiotics: Cefoxitin 2 g IV q6h OR Ceftriaxone 2 g IV + Metronidazole 500 mg IV (pediatric weight-based). "
        "If severe penicillin allergy: Ciprofloxacin + Metronidazole.\n"
        "- IV Fluids + Acetaminophen/careful analgesia + surgical consultation (appendectomy)."
    ),
    "hepatitis": (
        "Acute Hepatitis First-Line Medicines:\n"
        "- Acetaminophen toxicity suspected: N-acetylcysteine (NAC) IV/PO immediately.\n"
        "- Supportive care: IV hydration, Ondansetron 4 mg IV/PO PRN.\n"
        "- STRICTLY AVOID hepatotoxins (acetaminophen, alcohol, NSAIDs, unnecessary herbal supplements)."
    ),
}


@tool
def lookup_disease_treatment(disease_or_syndrome: str) -> str:
    """Look up evidence-based first-line medicines, dosing, routes, and alternatives for a suspected disease."""
    query = disease_or_syndrome.lower()
    matches = [
        val for key, val in DISEASE_TREATMENT_DB.items()
        if key in query or any(w in val.lower() for w in query.split() if len(w) > 3)
    ]
    if not matches:
        return (
            "No exact local regimen indexed for '" + disease_or_syndrome + "'. "
            "Available indexed regimens: " + ", ".join(DISEASE_TREATMENT_DB.keys()) + ". "
            "Recommend guideline-directed therapy adjusted for allergies and renal/hepatic function."
        )
    return "\n\n".join(matches[:3])


DISEASE_DIET_DB: dict[str, str] = {
    "ckd": (
        "CKD / Renal Diet Precautions: Restrict sodium (< 2 g/day), potassium (limit bananas, oranges, potatoes, tomatoes, coconut water), "
        "phosphorus (limit dark colas, processed cheese/meats), and excessive protein load. "
        "Veg: bottle gourd, apples, berries, rice, moong dal in controlled portions. "
        "Non-Veg: small portions of egg whites or poached white fish. Vegan: low-K+ veggies, rice/oats, measured tofu."
    ),
    "dka": (
        "Diabetes / Post-DKA Diet Precautions: Zero simple sugars, juices, or sodas. Low-glycemic complex carbs + high fiber + adequate hydration. "
        "Veg: oats, paneer/Greek yogurt, non-starchy veggies. Non-Veg: grilled chicken/fish, boiled eggs with salad. "
        "Vegan: chia-oats, sprouted legumes, tofu stir-fry, unsweetened almond milk."
    ),
    "sepsis": (
        "Sepsis Recovery / Acute Infection Diet: High-protein, easily digestible, nutrient-dense meals + aggressive hydration once oral intake is safe. "
        "Avoid raw/unpasteurized foods and street/uncooked salads during acute immunosuppression/illness. "
        "Veg: khichdi/lentil soup, paneer/curd. Non-Veg: chicken bone broth, soft-boiled eggs, steamed fish. "
        "Vegan: warm lentil/quinoa soup, blended pea-protein smoothie, steamed tofu."
    ),
    "pancreatitis": (
        "Acute Pancreatitis / Biliary Diet Precautions: NPO initially until pain/nausea resolve, then STRICTLY low-fat, bland, small frequent meals. "
        "Avoid fried foods, butter/ghee, full-fat dairy, fatty red meats, alcohol, and caffeine. "
        "Veg: clear broths, rice gruel, steamed veggies, skim curd. Non-Veg: egg whites, skinless poached chicken breast. "
        "Vegan: clear vegetable broth, soft rice, mashed sweet potato, steamed lentils."
    ),
    "dengue": (
        "Dengue / Thrombocytopenia Diet Precautions: Aggressive oral hydration (ORS, coconut water, soups), soft easily digestible foods. "
        "Avoid spicy, oily, acidic foods (gastritis/bleed risk) and dark-colored drinks that mimic melena/hematemesis. "
        "Veg: papaya leaf/kiwi/pomegranate (if tolerated), khichdi, curd. Non-Veg: clear chicken soup, soft eggs. "
        "Vegan: ORS, vegetable broth, soft oats, steamed mashed veggies."
    ),
    "typhoid": (
        "Typhoid / Enteric Fever Diet Precautions: Low-residue, soft, well-cooked bland diet + high fluids. "
        "STRICTLY avoid raw salads, high-fiber skins/seeds, spicy/fried foods, and unboiled water. "
        "Veg: boiled rice, curd, mashed potato, banana. Non-Veg: clear chicken broth, poached egg. "
        "Vegan: well-cooked white rice/congee, banana, boiled peeled apples, clear veg soup."
    ),
    "warfarin": (
        "Anticoagulation / PE / ACS Diet Precautions: Keep Vitamin K intake CONSISTENT daily (don't suddenly binge spinach/kale/broccoli on Warfarin). "
        "Limit sodium, trans fats, and excess alcohol; avoid cranberry juice/grapefruit interactions. "
        "Heart-healthy: oats, berries, olive oil, walnuts (Veg/Vegan) or fatty fish/skinless poultry (Non-Veg)."
    ),
    "hepatitis": (
        "Acute Hepatitis Diet Precautions: Zero alcohol, zero raw shellfish, low saturated fat, small frequent carbohydrate-rich meals for energy. "
        "Avoid herbal supplements/liver-toxic teas. "
        "Veg: steamed rice, dal, fruit, low-fat curd. Non-Veg: egg whites, steamed lean fish. Vegan: oats, steamed veggies, lentil soup."
    ),
    "asthma": (
        "Asthma / COPD Diet Precautions: Avoid sulfite-rich processed foods (dried fruits, wine, pickled items) and cold carbonated triggers if sensitive; "
        "anti-inflammatory omega-3s and vitamin D/antioxidants help airway inflammation. "
        "Veg: turmeric-ginger soup, walnuts, flaxseed. Non-Veg: salmon/mackerel, warm chicken soup. Vegan: chia/flax, warm lentil stew, berries."
    ),
}


@tool
def lookup_disease_diet(disease_and_diet: str) -> str:
    """Look up disease-specific food precautions and Vegetarian, Non-Vegetarian, and Vegan meal guidance."""
    query = disease_and_diet.lower()
    matches = [
        val for key, val in DISEASE_DIET_DB.items()
        if key in query or any(w in val.lower() for w in query.split() if len(w) > 3)
    ]
    if not matches:
        return (
            "No exact diet protocol indexed for '" + disease_and_diet + "'. "
            "Apply balanced disease-appropriate nutrition: adequate hydration, minimal ultra-processed sugar/sodium, "
            "and strict allergen/drug-food interaction avoidance."
        )
    return "\n\n".join(matches[:3])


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
