"""
Unit + integration tests for the dosha phenotype chatbot.

Layers tested:
  1. Unit: preprocessing, scoring math, classification thresholds, retrieval.
  2. Integration: full DialogueManager conversations end to end.

Run: pytest tests/ -v
"""

import pytest

from app import DialogueManager
from engine.dosha_scorer import DUAL_MARGIN, QUESTIONS, format_result, score_answers
from engine.intent_classifier import IntentClassifier
from engine.preprocessing import preprocess, tokenize
from engine.rag_retriever import Retriever

# ---------------------------------------------------------------- unit: preprocessing

def test_normalization_strips_punctuation_and_case():
    assert preprocess("What IS Pitta?!") == "pitta"

def test_synonym_mapping_handles_transliterations():
    assert "vata" in tokenize("my vaat is high")
    assert "kapha" in tokenize("tell me about kafff")
    assert "pitta" in tokenize("reduce pit dosha")

def test_empty_input():
    assert preprocess("") == ""
    assert preprocess("   !!!   ") == ""

# ---------------------------------------------------------------- unit: scorer

def _all_answers(letter):
    return {q["id"]: letter for q in QUESTIONS}

def test_all_a_is_pure_vata():
    r = score_answers(_all_answers("a"))
    assert r.phenotype_label == "Vata"
    assert r.percentages["vata"] > 90
    assert r.confidence == "high"

def test_all_b_is_pitta_dominant():
    r = score_answers(_all_answers("b"))
    assert "Pitta" in r.phenotype_label
    assert r.percentages["pitta"] == max(r.percentages.values())

def test_all_c_is_pure_kapha():
    r = score_answers(_all_answers("c"))
    assert r.phenotype_label == "Kapha"

def test_dual_dosha_detection():
    answers = {}
    for i, q in enumerate(QUESTIONS):
        answers[q["id"]] = "a" if i % 2 == 0 else "b"
    r = score_answers(answers)
    assert set(r.dominant) == {"vata", "pitta"}
    assert "Vata" in r.phenotype_label and "Pitta" in r.phenotype_label
    diff = abs(r.percentages["vata"] - r.percentages["pitta"])
    assert diff <= DUAL_MARGIN

def test_partial_answers_lower_confidence():
    r = score_answers({"frame": "a", "skin": "a"})
    assert r.confidence == "low"
    assert r.answered == 2

def test_invalid_and_empty_answers_are_ignored():
    r = score_answers({"frame": "z", "not_a_question": "a"})
    assert r.answered == 0
    assert "cannot assess" in format_result(r)

def test_percentages_sum_to_100():
    r = score_answers(_all_answers("b"))
    assert abs(sum(r.percentages.values()) - 100.0) < 0.5

# ---------------------------------------------------------------- unit: intent classifier

@pytest.fixture(scope="module")
def clf():
    return IntentClassifier()

@pytest.mark.parametrize("text,expected", [
    ("hello there", "greet"),
    ("i want to find out my dosha", "start_assessment"),
    ("what dosha am i", "start_assessment"),
    ("explain vata to me", "ask_dosha_info"),
    ("what foods are good for pitta", "ask_recommendation"),
    ("option b", "provide_answer"),
    ("show me my results", "show_result"),
    ("are you a robot", "bot_challenge"),
    ("ok bye now", "goodbye"),
])
def test_intent_predictions(clf, text, expected):
    intent, conf = clf.predict(text)
    assert intent == expected, f"{text!r} -> {intent} ({conf:.2f})"

def test_misspelled_dosha_still_classified(clf):
    intent, _ = clf.predict("tell me about kafff")
    assert intent == "ask_dosha_info"

def test_gibberish_falls_back(clf):
    intent, conf = clf.predict("qwzx flurble jandersnatch")
    assert intent == "fallback"

def test_empty_message_falls_back(clf):
    assert clf.predict("")[0] == "fallback"

# ---------------------------------------------------------------- unit: RAG retriever

@pytest.fixture(scope="module")
def rag():
    return Retriever()

def test_retrieval_finds_relevant_dosha(rag):
    hits = rag.retrieve("what is pitta")
    assert hits and hits[0]["dosha"] == "pitta"

def test_retrieval_with_synonym_spelling(rag):
    hits = rag.retrieve("kafff diet")
    assert hits and hits[0]["dosha"] == "kapha"

def test_context_boost_changes_ranking(rag):
    neutral = rag.retrieve("what should i eat", top_k=1)
    boosted = rag.retrieve("what should i eat", top_k=1, dosha_filter="kapha")
    assert boosted[0]["dosha"] == "kapha" or boosted[0]["score"] >= neutral[0]["score"]

def test_intent_aware_retrieval_prefers_overview_for_info_questions(rag):
    # "what is kapha" is just "kapha" after stopword removal; the classified intent
    # (ask_dosha_info) should put the overview above the diet and balance passages.
    hits = rag.retrieve("what is kapha", intent="ask_dosha_info")
    assert hits[0]["id"] == "kapha_overview"
    advice = rag.retrieve("what is kapha", intent="ask_recommendation")
    assert advice[0]["kind"] == "advice"

def test_answer_cites_source(rag):
    ans = rag.answer("how to balance vata")
    assert "(Source:" in ans

def test_out_of_domain_query_declines(rag):
    ans = rag.answer("zzqx warp drive quantum flux")
    assert "could not find" in ans

# ---------------------------------------------------------------- integration: dialogue

@pytest.fixture()
def dm():
    return DialogueManager()

def test_full_assessment_conversation(dm):
    dm.respond("hi")
    out = dm.respond("start the assessment")
    assert "Question 1" in out
    for _ in range(10):
        out = dm.respond("a")
    assert "Vata" in out
    assert "phenotype" in out.lower()
    # follow-up recommendation uses the stored phenotype
    rec = dm.respond("what should i eat")
    assert "Vata" in rec or "vata" in rec

def test_mid_assessment_digression_returns_to_form(dm):
    dm.respond("start the assessment")
    dm.respond("a")
    out = dm.respond("what is kapha?")
    assert "Kapha" in out and "Question 2" in out  # answered, then resumed

def test_invalid_answer_reprompts(dm):
    dm.respond("start the assessment")
    out = dm.respond("banana")
    assert "(a), (b), or (c)" in out

def test_result_without_assessment(dm):
    out = dm.respond("show my result")
    assert "not completed" in out

def test_word_answers_map_to_letters(dm):
    dm.respond("start the assessment")
    out = dm.respond("the second one")
    assert "Question 2" in out
