"""Bridge domain knowledge injected into prompts (ontology-guided prompting,
cf. Cardiff ontology-guided LLM extraction, F1 91%; PolyU hybrid IE).

Relation chain every finding follows:
    component -> element -> defect -> location -> quantity -> action
Rating definitions are verbatim from the FHWA Recording and Coding Guide
(1995), General Condition Ratings, included in the hackathon rules/ folder.
"""

COMPONENTS = ["deck", "superstructure", "substructure", "channel", "culvert",
              "approach", "railing", "signs", "other"]

ELEMENTS = {
    "deck": ["deck", "wearing surface", "joint", "scupper/drain", "curb", "sidewalk", "parapet"],
    "superstructure": ["beam/girder", "stringer", "diaphragm", "bearing", "floor beam",
                       "truss member", "paint system"],
    "substructure": ["abutment", "pier", "pier cap", "wingwall", "footing", "pile", "bridge seat",
                     "backwall"],
    "channel": ["channel bank", "riprap", "streambed", "scour"],
    "culvert": ["barrel", "invert", "headwall", "end section"],
    "approach": ["approach slab", "approach pavement", "guardrail", "transition"],
    "railing": ["bridge railing", "posts"],
    "signs": ["weight posting sign", "clearance sign", "object marker"],
}

DEFECTS = ["crack", "map cracking", "spall", "delamination", "efflorescence", "exposed rebar",
           "section loss", "corrosion", "rust", "perforation", "paint failure", "pothole",
           "scour", "undermining", "settlement", "rotation", "misalignment", "frozen bearing",
           "debris", "erosion", "collision damage", "loose/missing", "leaking joint",
           "vegetation", "honeycombing", "missing sign", "incorrect sign"]

ACTIONS = ["monitor", "clean", "seal", "patch", "repair", "replace", "paint", "install signs",
           "post load limit", "re-rate", "special inspection", "scour countermeasure",
           "close/restrict"]

FHWA_RATINGS = {
    9: "EXCELLENT CONDITION",
    8: "VERY GOOD CONDITION - no problems noted.",
    7: "GOOD CONDITION - some minor problems.",
    6: "SATISFACTORY CONDITION - structural elements show some minor deterioration.",
    5: "FAIR CONDITION - all primary structural elements are sound but may have minor section "
       "loss, cracking, spalling or scour.",
    4: "POOR CONDITION - advanced section loss, deterioration, spalling or scour.",
    3: "SERIOUS CONDITION - loss of section, deterioration, spalling or scour have seriously "
       "affected primary structural components. Local failures are possible. Fatigue cracks in "
       "steel or shear cracks in concrete may be present.",
    2: "CRITICAL CONDITION - advanced deterioration of primary structural elements. Fatigue "
       "cracks in steel or shear cracks in concrete may be present or scour may have removed "
       "substructure support. Unless closely monitored it may be necessary to close the bridge "
       "until corrective action is taken.",
    1: "\"IMMINENT\" FAILURE CONDITION - major deterioration or section loss present in critical "
       "structural components or obvious vertical or horizontal movement affecting structure "
       "stability.",
    0: "FAILED CONDITION - out of service - beyond corrective action.",
}

# FHWA coding guide: what each NBI item covers (bearings/joints/paint are NOT
# part of the superstructure rating "except in extreme situations").
ITEM_SCOPE = {
    "58": "deck (not wearing surface, joints, curbs, railing)",
    "59": "superstructure: primary structural members (bearings/joints/paint only in extreme cases)",
    "60": "substructure: piers, abutments, piles, footings; scour may lower it",
    "61": "channel and channel protection",
    "62": "culvert",
}


def ontology_text() -> str:
    lines = ["Bridge vocabulary (use these words when they fit; otherwise the report's words):"]
    for c, els in ELEMENTS.items():
        lines.append(f"- {c}: {', '.join(els)}")
    lines.append(f"- defects: {', '.join(DEFECTS)}")
    lines.append(f"- actions: {', '.join(ACTIONS)}")
    return "\n".join(lines)


def ratings_text() -> str:
    return "\n".join(f"{k}: {v}" for k, v in sorted(FHWA_RATINGS.items(), reverse=True))
