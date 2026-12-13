"""
Dosha Phenotype Chatbot: standalone CLI demo.

Runs the full pipeline without RASA:
  user text -> preprocessing -> intent classification -> dialogue policy
            -> (assessment slot filling | RAG answer | scoring) -> reply

Run interactively:      python app.py
Run scripted demo:      python app.py --demo
"""

import sys

from engine.dosha_scorer import QUESTIONS, format_result, score_answers
from engine.intent_classifier import IntentClassifier
from engine.rag_retriever import Retriever

LETTER_WORDS = {
    "a": "a", "b": "b", "c": "c",
    "first": "a", "second": "b", "third": "c",
    "1": "a", "2": "b", "3": "c", "one": "a", "two": "b", "three": "c",
}


class DialogueManager:
    """Minimal state machine mirroring the RASA form + rules design."""

    def __init__(self):
        self.clf = IntentClassifier()
        self.rag = Retriever()
        self.answers = {}
        self.q_pointer = None  # index into QUESTIONS while assessing
        self.last_result = None

    # ---------- helpers ----------

    def _ask_current_question(self) -> str:
        q = QUESTIONS[self.q_pointer]
        lines = [f"Question {self.q_pointer + 1} of {len(QUESTIONS)}: {q['text']}"]
        for key, (label, _) in q["options"].items():
            lines.append(f"  ({key}) {label}")
        return "\n".join(lines)

    def _extract_choice(self, text: str):
        for tok in text.lower().replace(",", " ").split():
            tok = tok.strip(".!?")
            if tok in LETTER_WORDS:
                return LETTER_WORDS[tok]
        return None

    def _dominant_dosha(self):
        if self.last_result and self.last_result.dominant:
            return self.last_result.dominant[0]
        return None

    # ---------- main entry ----------

    def respond(self, text: str) -> str:
        intent, conf = self.clf.predict(text)

        # Mid-assessment: prioritize answer extraction over intent, but let
        # the user break out with info questions or "show result".
        if self.q_pointer is not None:
            choice = self._extract_choice(text)
            if choice and intent not in ("ask_dosha_info", "ask_recommendation"):
                q = QUESTIONS[self.q_pointer]
                self.answers[q["id"]] = choice
                self.q_pointer += 1
                if self.q_pointer >= len(QUESTIONS):
                    self.q_pointer = None
                    return self._finish_assessment()
                return self._ask_current_question()
            if intent in ("ask_dosha_info", "ask_recommendation"):
                info = self.rag.answer(text, dosha_filter=self._dominant_dosha(), intent=intent)
                return info + "\n\nBack to the assessment.\n" + self._ask_current_question()
            if intent == "show_result":
                self.q_pointer = None
                return self._finish_assessment()
            return ("Please answer with (a), (b), or (c).\n"
                    + self._ask_current_question())

        # Normal routing
        if intent == "greet":
            return ("Namaste! I am the Dosha Phenotype Assistant. I can assess "
                    "your Ayurvedic constitution (Vata, Pitta, Kapha) with a short "
                    "quiz, explain the doshas, and give diet and lifestyle tips. "
                    "Say 'start the assessment' to begin.")
        if intent == "goodbye":
            return "Goodbye! Stay balanced."
        if intent == "bot_challenge":
            return ("I am an NLP chatbot: intent classification routes your "
                    "message, a scoring engine computes your dosha phenotype, and "
                    "a retrieval module grounds answers in an Ayurveda knowledge base.")
        if intent == "start_assessment":
            self.answers = {}
            self.q_pointer = 0
            return ("Great, let us determine your prakriti. Answer each question "
                    "with a, b, or c.\n\n" + self._ask_current_question())
        if intent in ("ask_dosha_info", "ask_recommendation"):
            return self.rag.answer(text, dosha_filter=self._dominant_dosha(), intent=intent)
        if intent == "show_result":
            if self.last_result:
                return format_result(self.last_result)
            return "We have not completed an assessment yet. Say 'start the assessment'."
        if intent == "provide_answer":
            return "We are not in an assessment right now. Say 'start the assessment' to begin."
        return ("Sorry, I did not quite get that (low confidence). You can say "
                "'start the assessment', ask 'what is pitta', or ask for "
                "'diet tips for kapha'.")

    def _finish_assessment(self) -> str:
        self.last_result = score_answers(self.answers)
        summary = format_result(self.last_result)
        dosha = self._dominant_dosha()
        tips = ""
        if dosha:
            tips = "\n\n" + self.rag.answer(
                f"how to balance {dosha} diet lifestyle", dosha_filter=dosha,
                intent="ask_recommendation",
            )
        return summary + tips


def scripted_demo():
    dm = DialogueManager()
    script = [
        "hey there",
        "what is a dosha?",
        "ok find my phenotype",
        "a", "the second one", "b", "a", "option a",
        "what should i eat for vata",   # mid-assessment RAG detour
        "a", "b", "a", "a", "a",
        "thanks, bye",
    ]
    for msg in script:
        print(f"\nYOU > {msg}")
        print(f"BOT > {dm.respond(msg)}")


def interactive():
    dm = DialogueManager()
    print("Dosha Phenotype Assistant (type 'quit' to exit)")
    while True:
        try:
            msg = input("\nYOU > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if msg.lower() in ("quit", "exit"):
            break
        print(f"BOT > {dm.respond(msg)}")


if __name__ == "__main__":
    if "--demo" in sys.argv:
        scripted_demo()
    else:
        interactive()
