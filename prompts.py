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

GENERATOR_USER_TEMPLATE: dict[str, str] = {
    "baseline_v1": """\
Category: {category}
This category covers: {context}

Generate a Q&A item for a realistic homeowner repair scenario in this category.
Make the equipment_problem specific and concrete (e.g., "dripping kitchen faucet" not just "faucet issue").
Vary the scenario — do not repeat common tropes like "leaky faucet" if you have already used them.
Scenario index hint: {index} (use this to pick a less common problem within the category).\
""",
}
