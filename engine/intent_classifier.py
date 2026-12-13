"""
Intent classifier (standalone mirror of the RASA NLU pipeline).

In production the bot uses RASA's DIETClassifier. This module provides a
lightweight, dependency-free equivalent (TF-IDF character + word n-grams
feeding logistic regression) so that:
  1. The whole system can run and be demoed without installing RASA.
  2. Intent behavior can be unit tested quickly in CI.
  3. The training data below is the SAME data exported to rasa_bot/data/nlu.yml,
     so both classifiers learn from one source of truth.

A confidence threshold routes low-confidence messages to a fallback intent,
mirroring RASA's FallbackClassifier.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from .preprocessing import preprocess_light

FALLBACK_THRESHOLD = 0.35

TRAINING_DATA = {
    "greet": [
        "hi", "hello", "hey there", "namaste", "good morning",
        "hello bot", "hey", "hi there", "good evening", "yo",
    ],
    "goodbye": [
        "bye", "goodbye", "see you later", "thanks bye", "that is all",
        "talk later", "catch you later", "im done", "exit", "quit",
    ],
    "start_assessment": [
        "i want to know my dosha", "start the assessment", "what is my body type",
        "find my phenotype", "determine my prakriti", "take the quiz",
        "assess my dosha", "check my constitution", "begin the test",
        "can you tell me my dosha", "what dosha am i", "am i vata pitta or kapha",
        "i want to find out my ayurvedic type", "start dosha quiz",
        "help me figure out my dosha", "analyze my phenotype",
    ],
    "ask_dosha_info": [
        "what is vata", "tell me about pitta", "explain kapha",
        "what is a dosha", "what does vata mean", "describe pitta dosha",
        "what are the three doshas", "explain vata pitta kapha",
        "what is prakriti", "difference between vata and pitta",
        "characteristics of kapha", "signs of pitta imbalance",
        "what is my prakriti based on", "how is prakriti assessed",
    ],
    "ask_recommendation": [
        "what should i eat for vata", "diet for pitta", "how to balance kapha",
        "food recommendations for my dosha", "how do i reduce pitta",
        "lifestyle tips for vata", "what exercise suits kapha",
        "how to calm vata", "remedies for kapha imbalance",
        "what foods pacify pitta", "give me diet advice",
        "recommendations for my body type",
    ],
    "provide_answer": [
        "option a", "option b", "option c", "a", "b", "c",
        "the first one", "the second one", "the third option",
        "i pick a", "i choose b", "c i think", "definitely a",
        "probably the second", "first", "second", "third",
    ],
    "show_result": [
        "show my result", "what is my dosha then", "give me my phenotype",
        "my results please", "so what am i", "final result",
        "what did you find", "show the analysis", "my score",
    ],
    "bot_challenge": [
        "are you a bot", "are you human", "who made you", "what are you",
        "are you real", "who are you",
    ],
}


def _identity(x):
    return x


def build_pipeline() -> Pipeline:
    """Word-level + character-level TF-IDF, mirroring RASA's dual
    CountVectorsFeaturizer configuration in config.yml."""
    word_vec = TfidfVectorizer(
        preprocessor=preprocess_light, ngram_range=(1, 2), sublinear_tf=True
    )
    char_vec = TfidfVectorizer(
        preprocessor=preprocess_light, analyzer="char_wb", ngram_range=(2, 4),
        sublinear_tf=True,
    )
    return Pipeline([
        ("features", FeatureUnion([("word", word_vec), ("char", char_vec)])),
        ("clf", LogisticRegression(max_iter=2000, C=8.0, class_weight="balanced")),
    ])


class IntentClassifier:
    def __init__(self):
        self.pipeline = build_pipeline()
        texts, labels = [], []
        for intent, examples in TRAINING_DATA.items():
            texts.extend(examples)
            labels.extend([intent] * len(examples))
        self.pipeline.fit(texts, labels)

    def predict(self, text: str) -> tuple:
        """Return (intent, confidence). Falls back below threshold."""
        if not text or not text.strip():
            return "fallback", 0.0
        proba = self.pipeline.predict_proba([text])[0]
        classes = self.pipeline.named_steps["clf"].classes_
        best = proba.argmax()
        intent, conf = classes[best], float(proba[best])
        if conf < FALLBACK_THRESHOLD:
            return "fallback", conf
        return intent, conf

    def rank(self, text: str, top_k: int = 3) -> list:
        proba = self.pipeline.predict_proba([text])[0]
        classes = self.pipeline.named_steps["clf"].classes_
        ranked = sorted(zip(classes, proba), key=lambda t: t[1], reverse=True)
        return [(c, float(p)) for c, p in ranked[:top_k]]
