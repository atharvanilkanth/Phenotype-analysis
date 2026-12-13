"""
RASA custom actions.

Thin adapters only: all domain logic (scoring, retrieval, preprocessing)
lives in the shared `engine` package so it is unit-testable without a
running action server and identical to the standalone demo. Run with:

    rasa run actions
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Text

from rasa_sdk import Action, Tracker
from rasa_sdk.events import SlotSet
from rasa_sdk.executor import CollectingDispatcher

# Make the shared engine importable when the action server starts from
# the rasa_bot/ directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from engine.dosha_scorer import format_result, score_answers  # noqa: E402
from engine.rag_retriever import Retriever  # noqa: E402

SLOT_TO_QUESTION = {
    "q_frame": "frame", "q_skin": "skin", "q_appetite": "appetite",
    "q_sleep": "sleep", "q_energy": "energy", "q_stress": "stress",
    "q_weather": "weather", "q_memory": "memory", "q_speech": "speech",
    "q_hair": "hair",
}

_retriever = Retriever()  # loaded once per action-server process


class ActionComputePhenotype(Action):
    def name(self) -> Text:
        return "action_compute_phenotype"

    def run(self, dispatcher: CollectingDispatcher, tracker: Tracker,
            domain: Dict[Text, Any]) -> List[Dict[Text, Any]]:
        answers = {}
        for slot, qid in SLOT_TO_QUESTION.items():
            value = tracker.get_slot(slot)
            if value:
                answers[qid] = str(value).strip().lower()[:1]

        result = score_answers(answers)
        dispatcher.utter_message(text=format_result(result))

        if result.dominant:
            dosha = result.dominant[0]
            tips = _retriever.answer(
                f"how to balance {dosha} diet lifestyle", dosha_filter=dosha
            )
            dispatcher.utter_message(text=tips)
            return [SlotSet("phenotype", result.phenotype_label)]
        return []


class ActionAnswerFromKB(Action):
    def name(self) -> Text:
        return "action_answer_from_kb"

    def run(self, dispatcher: CollectingDispatcher, tracker: Tracker,
            domain: Dict[Text, Any]) -> List[Dict[Text, Any]]:
        query = tracker.latest_message.get("text", "")
        # Condition retrieval on the known phenotype, if any.
        phenotype = tracker.get_slot("phenotype") or ""
        dosha_filter = None
        for d in ("vata", "pitta", "kapha"):
            if d in phenotype.lower():
                dosha_filter = d
                break
        intent = (tracker.latest_message.get("intent") or {}).get("name")
        dispatcher.utter_message(
            text=_retriever.answer(query, dosha_filter=dosha_filter, intent=intent)
        )
        return []
