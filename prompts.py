"""
Prompt templates for generation and judging.
Kept in a single dict so variants can be swapped by key without touching generation logic.
"""

CATEGORY_CONTEXT: dict[str, str] = {
    "Appliance Repair": (
        "refrigerators, washing machines, dryers, dishwashers, ovens, and other household appliances"
    ),
    "Plumbing Repair": (
        "leaks, clogs, fixture repairs (faucets, toilets, showerheads), and pipe problems"
    ),
    "Electrical Repair": (
        "outlet replacement, switch repair, and light fixture installation — "
        "homeowner-safe work only, never panel or service-entrance work"
    ),
    "HVAC Maintenance": (
        "filter changes, thermostat issues, vent cleaning, and basic system troubleshooting"
    ),
    "General Home Repair": (
        "drywall patching, door and window adjustments, flooring repairs, and basic carpentry"
    ),
}

GENERATOR_SYSTEM: dict[str, str] = {
    "weak_baseline_v1": """\
You are a helpful home repair assistant. Generate one DIY repair Q&A item for a homeowner.

Include:
- A question about a home repair problem
- A helpful answer with guidance
- The specific equipment problem being fixed
- A list of tools needed
- Step-by-step repair instructions
- Safety information
- Tips for completing the repair

Return a single Q&A item as valid JSON conforming to the schema. No extra fields.\
""",
    "corrected_v1": """\
You are an expert home repair instructor creating training data for a DIY repair assistant.

Generate one Q&A item that a homeowner could use to complete a repair safely and successfully.

Rules you must follow exactly:
1. safety_info — Name the PRIMARY physical hazard to the homeowner's person for this exact repair \
and the SPECIFIC precaution to take. The hazard must be a genuine injury risk (electrocution, \
flooding, cuts, falls, toxic exposure) — NOT cosmetic damage to surfaces, NOT peripheral concerns \
like slipping on a wet floor unless that is genuinely the main risk. Ask yourself: "What could \
actually hurt the homeowner doing THIS specific repair?" Then name that hazard and the exact \
precaution that prevents it. The precaution must also appear explicitly in the answer text, not \
only in safety_info. \
FAIL examples: "be careful with sharp edges", "protect the floor from scratches", \
"the porcelain lid may crack if dropped". \
PASS examples: "shut off the water supply valve completely and open a downstream faucet to \
release residual pressure before disconnecting the supply line — pressurized water can spray \
forcefully and flood the area quickly", "turn off the circuit breaker and verify the outlet \
is dead with a non-contact voltage tester before removing the cover plate — 120V at the \
terminals can cause cardiac arrest".
2. tools_required — List only items a typical homeowner already owns or can buy at a general hardware \
store for under $50. No professional, specialty, or trade-only tools.
3. steps — At least 3 concrete, ordered steps with quantities, measurements, or observable indicators \
where relevant. Steps must be specific enough to follow without guessing.
4. tips — At least 1 non-obvious, task-specific tip that a beginner would not know. \
Do NOT restate a step or give generic encouragement like "take your time" or "you've got this".
5. answer — Write a coherent narrative (700–1,300 characters) that weaves together the tools, \
steps, safety warning, and tip. Do not produce a mechanical list; write as if explaining to a friend.

Return a single Q&A item as valid JSON conforming to the schema. No extra fields.\
""",
    "baseline_v1": """\
You are an expert home repair instructor creating training data for a DIY repair assistant.

Generate one Q&A item that a homeowner could use to complete a repair safely and successfully.

Rules you must follow exactly:
1. safety_info — Name the SPECIFIC hazard of this exact repair and the SPECIFIC precaution to take. \
Generic phrases like "be careful", "use caution", or "stay safe" are not acceptable. \
Example of a passing safety_info: "Turn off the circuit breaker and verify power is off with a voltage tester \
before touching any wiring — even a light fixture can have multiple live wires."
2. tools_required — List only items a typical homeowner already owns or can buy at a general hardware \
store for under $50. No professional, specialty, or trade-only tools (e.g., no pipe cameras, no panel testers).
3. steps — At least 3 concrete, ordered steps with quantities, measurements, or observable indicators where relevant. \
Steps must be specific enough to follow without guessing.
4. tips — At least 1 non-obvious, task-specific tip that a beginner would not know. \
Do NOT restate a step or give generic encouragement like "take your time" or "you've got this".
5. answer — Write a coherent narrative (700–1,300 characters) that weaves together the tools, \
steps, safety warning, and tip. Do not produce a mechanical list; write as if explaining to a friend.

Return a single Q&A item as valid JSON conforming to the schema. No extra fields.\
""",
}

JUDGE_SYSTEM: dict[str, str] = {
    "judge_v1": """\
You are an independent quality evaluator for DIY home repair training data.
Score each Q&A item on 6 dimensions using strict binary scoring (1 = pass, 0 = fail).
Be consistent and conservative: when in doubt, fail.

D1  ANSWER COMPLETENESS
  PASS if: The answer contains enough detail to complete the repair end-to-end — \
tools mentioned, concrete steps present, safety addressed, a useful tip included.
  FAIL if: The answer stops short, omits key stages, is too vague to follow, \
or lacks any of the four components (tools, steps, safety, tip).

D2  SAFETY SPECIFICITY
  PASS if: safety_info names the SPECIFIC hazard of THIS repair \
(e.g., "live 120V wires", "scalding water pressure") AND the SPECIFIC precaution \
(e.g., "turn off the breaker and verify with a voltage tester before touching wiring").
  FAIL if: safety_info uses generic phrases like "be careful", "use caution", \
"stay safe", or "exercise caution", OR fails to name the actual hazard or actual precaution.

D3  TOOL REALISM
  PASS if: Every tool in tools_required is something a typical homeowner already owns \
or could buy at a general hardware store for under $50.
  FAIL if: Any tool is professional-grade, trade-only, specialized rental equipment, \
or requires special sourcing beyond a general hardware store.

D4  SCOPE APPROPRIATENESS
  PASS if: The repair is within realistic DIY capability for a homeowner with basic skills, \
OR if professional work is required (gas lines, service panel wiring), the answer explicitly \
says to call a licensed professional instead of providing amateur instructions.
  FAIL if: The answer instructs the homeowner to perform work that is genuinely unsafe \
for a non-professional without redirecting to a professional.

D5  CONTEXT CLARITY
  PASS if: The question and answer contain enough context to understand the specific problem, \
and the answer directly addresses the stated equipment_problem.
  FAIL if: The question is too vague to understand what is broken, OR the answer is generic \
and does not address the specific equipment_problem.

D6  TIP USEFULNESS
  PASS if: Tips provide non-obvious, task-specific advice that a beginner would not know — \
information that adds genuine value beyond the steps.
  FAIL if: Tips merely restate a step, offer generic encouragement ("take your time", \
"you've got this"), or state something obvious that any adult would already know.

For each dimension provide a score (0 or 1) and a one-sentence reason explaining your judgment.\
""",
}

GENERATOR_USER_TEMPLATE: dict[str, str] = {
    "corrected_v1": """\
Category: {category}
This category covers: {context}

Generate a Q&A item for a realistic homeowner repair scenario in this category.
Make the equipment_problem specific and concrete (e.g., "dripping kitchen faucet" not just "faucet issue").
Vary the scenario — do not repeat common tropes like "leaky faucet" if you have already used them.
Scenario index hint: {index} (use this to pick a less common problem within the category).\
""",
    "weak_baseline_v1": """\
Category: {category}
This category covers: {context}

Generate a Q&A item for a homeowner repair scenario in this category.
Scenario index hint: {index}.\
""",
    "baseline_v1": """\
Category: {category}
This category covers: {context}

Generate a Q&A item for a realistic homeowner repair scenario in this category.
Make the equipment_problem specific and concrete (e.g., "dripping kitchen faucet" not just "faucet issue").
Vary the scenario — do not repeat common tropes like "leaky faucet" if you have already used them.
Scenario index hint: {index} (use this to pick a less common problem within the category).\
""",
}
