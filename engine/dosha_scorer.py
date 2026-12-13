"""
Dosha scoring engine.

Framework-agnostic core logic for computing an Ayurvedic constitutional
phenotype (prakriti) from questionnaire answers. This module has NO
dependency on RASA, so it can be unit tested in isolation and reused by
the RASA custom action server, the CLI demo, or a REST API.
"""

from dataclasses import dataclass, field

DOSHAS = ("vata", "pitta", "kapha")

# Margin (in percentage points) within which two doshas are considered
# co-dominant, producing a dual constitution such as "Vata-Pitta".
DUAL_MARGIN = 10.0
# Margin within which all three doshas are considered tridoshic.
TRIDOSHIC_MARGIN = 8.0


# Each question maps every answer option to a weight vector over the three
# doshas. Weighted options (not one-hot) let a single answer contribute to
# multiple doshas, which mirrors how classical prakriti questionnaires are
# scored by practitioners.
QUESTIONS = [
    {
        "id": "frame",
        "text": "How would you describe your body frame?",
        "options": {
            "a": ("Thin and light, I find it hard to gain weight", {"vata": 2.0}),
            "b": ("Medium and athletic, muscles develop easily", {"pitta": 2.0}),
            "c": ("Solid and sturdy, I gain weight easily", {"kapha": 2.0}),
        },
    },
    {
        "id": "skin",
        "text": "What best describes your skin?",
        "options": {
            "a": ("Dry, rough, or thin; cool to the touch", {"vata": 2.0}),
            "b": ("Warm, oily in the T-zone, prone to redness or acne", {"pitta": 2.0}),
            "c": ("Smooth, thick, moist, and cool", {"kapha": 2.0}),
        },
    },
    {
        "id": "appetite",
        "text": "How is your appetite and digestion?",
        "options": {
            "a": ("Irregular; sometimes hungry, sometimes not; gas or bloating", {"vata": 2.0}),
            "b": ("Strong and sharp; I get irritable when meals are late", {"pitta": 2.0}),
            "c": ("Slow but steady; I can comfortably skip meals", {"kapha": 2.0}),
        },
    },
    {
        "id": "sleep",
        "text": "How do you sleep?",
        "options": {
            "a": ("Light and interrupted; my mind races at night", {"vata": 2.0}),
            "b": ("Moderate and sound; I wake up if too warm", {"pitta": 1.5, "vata": 0.5}),
            "c": ("Deep and long; hard to wake up", {"kapha": 2.0}),
        },
    },
    {
        "id": "energy",
        "text": "What is your energy pattern like?",
        "options": {
            "a": ("Comes in bursts; enthusiastic then quickly tired", {"vata": 2.0}),
            "b": ("Strong and purposeful; I push hard toward goals", {"pitta": 2.0}),
            "c": ("Steady endurance; slow to start but long lasting", {"kapha": 2.0}),
        },
    },
    {
        "id": "stress",
        "text": "Under stress, you most often become:",
        "options": {
            "a": ("Anxious, worried, or overwhelmed", {"vata": 2.0}),
            "b": ("Irritable, impatient, or critical", {"pitta": 2.0}),
            "c": ("Withdrawn, stubborn, or sluggish", {"kapha": 2.0}),
        },
    },
    {
        "id": "weather",
        "text": "Which weather bothers you the most?",
        "options": {
            "a": ("Cold, dry, and windy weather", {"vata": 2.0}),
            "b": ("Hot and humid weather", {"pitta": 2.0}),
            "c": ("Cold, damp, and cloudy weather", {"kapha": 2.0}),
        },
    },
    {
        "id": "memory",
        "text": "How would you describe your memory and learning style?",
        "options": {
            "a": ("I learn fast and forget fast", {"vata": 2.0}),
            "b": ("Sharp and precise; good working memory", {"pitta": 2.0}),
            "c": ("I learn slowly but rarely forget", {"kapha": 2.0}),
        },
    },
    {
        "id": "speech",
        "text": "How do you usually speak?",
        "options": {
            "a": ("Fast, talkative, topics jump around", {"vata": 2.0}),
            "b": ("Clear, direct, sometimes sharp or argumentative", {"pitta": 2.0}),
            "c": ("Calm, slow, measured; I speak when needed", {"kapha": 2.0}),
        },
    },
    {
        "id": "hair",
        "text": "What best describes your hair?",
        "options": {
            "a": ("Dry, frizzy, or brittle", {"vata": 2.0}),
            "b": ("Fine, oily, early graying or thinning", {"pitta": 2.0}),
            "c": ("Thick, wavy, lustrous", {"kapha": 2.0}),
        },
    },
]


@dataclass
class DoshaResult:
    scores: dict
    percentages: dict
    dominant: list
    phenotype_label: str
    confidence: str
    answered: int = 0
    total_questions: int = len(QUESTIONS)
    per_question: list = field(default_factory=list)


def score_answers(answers: dict) -> DoshaResult:
    """
    Compute the dosha phenotype from a mapping of question_id -> option key.

    Unanswered questions are simply skipped; confidence is downgraded when
    fewer than 70 percent of questions were answered.
    """
    scores = {d: 0.0 for d in DOSHAS}
    per_question = []
    answered = 0

    q_index = {q["id"]: q for q in QUESTIONS}
    for qid, choice in answers.items():
        q = q_index.get(qid)
        if q is None:
            continue
        opt = q["options"].get(str(choice).strip().lower())
        if opt is None:
            continue
        answered += 1
        _, weights = opt
        for dosha, w in weights.items():
            scores[dosha] += w
        per_question.append({"question": qid, "choice": choice, "weights": weights})

    total = sum(scores.values())
    if total == 0:
        percentages = {d: 0.0 for d in DOSHAS}
    else:
        percentages = {d: round(100.0 * s / total, 1) for d, s in scores.items()}

    ranked = sorted(percentages.items(), key=lambda kv: kv[1], reverse=True)
    label, dominant = _classify(ranked)

    coverage = answered / len(QUESTIONS)
    if answered == 0:
        confidence = "none"
    elif coverage >= 0.7 and (ranked[0][1] - ranked[1][1] >= DUAL_MARGIN):
        confidence = "high"
    elif coverage >= 0.7:
        confidence = "moderate"
    else:
        confidence = "low"

    return DoshaResult(
        scores=scores,
        percentages=percentages,
        dominant=dominant,
        phenotype_label=label,
        confidence=confidence,
        answered=answered,
        per_question=per_question,
    )


def _classify(ranked):
    """Turn ranked (dosha, pct) pairs into a phenotype label."""
    (d1, p1), (d2, p2), (d3, p3) = ranked
    if p1 == 0:
        return "Unknown", []
    if (p1 - p3) <= TRIDOSHIC_MARGIN:
        return "Tridoshic (Vata-Pitta-Kapha)", list(DOSHAS)
    if (p1 - p2) <= DUAL_MARGIN:
        return f"{d1.title()}-{d2.title()}", [d1, d2]
    return d1.title(), [d1]


def format_result(result: DoshaResult) -> str:
    """Human-readable summary used by both the CLI and the RASA action."""
    if result.answered == 0:
        return "I do not have any answers yet, so I cannot assess your phenotype."
    lines = [
        f"Your Ayurvedic phenotype (prakriti): {result.phenotype_label}",
        "",
        "Dosha distribution:",
    ]
    for d in DOSHAS:
        bar = "#" * int(result.percentages[d] / 5)
        lines.append(f"  {d.title():<6} {result.percentages[d]:>5.1f}%  {bar}")
    lines.append("")
    lines.append(
        f"Based on {result.answered}/{result.total_questions} answers "
        f"(confidence: {result.confidence})."
    )
    return "\n".join(lines)
