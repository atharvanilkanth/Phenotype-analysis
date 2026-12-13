"""
Retrieval-Augmented Generation (RAG) retriever.

Design decision: a local TF-IDF retriever over a curated JSON knowledge
base instead of an embedding vector database. Rationale:
  * The corpus is small (about a dozen curated passages), so lexical
    retrieval with domain synonym normalization performs on par with
    dense embeddings while adding zero infrastructure (no vector DB,
    no embedding model, no GPU, no network calls, no API cost).
  * Answers become fully traceable: every response cites the knowledge
    base passage it came from, which prevents hallucinated health advice.
  * The retriever is swappable: `Retriever.retrieve()` returns scored
    passages, so plugging in sentence-transformer embeddings or an LLM
    generator later only requires replacing this one class.

The "generation" step here is extractive-plus-template rather than an
LLM: for a wellness domain, grounding every sentence in vetted text is
safer than free-form generation. An optional `llm_answer()` hook shows
where an LLM (e.g. the Anthropic API) would slot in.
"""

import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .preprocessing import preprocess

KB_PATH = Path(__file__).resolve().parent.parent / "knowledge" / "ayurveda_kb.json"
MIN_SIMILARITY = 0.08

# Intent-aware retrieval: once the classifier knows whether the user asked what
# something IS (ask_dosha_info) or what to DO (ask_recommendation), passages of the
# matching kind get a boost. Without it, "what is kapha" reduces to the single token
# "kapha" after stopword removal and the overview ties with the diet passages.
INTENT_KIND = {"ask_dosha_info": "info", "ask_recommendation": "advice"}
INTENT_BOOST = 1.3


class Retriever:
    def __init__(self, kb_path: Path = KB_PATH):
        with open(kb_path, "r", encoding="utf-8") as f:
            kb = json.load(f)
        self.docs = kb["documents"]
        # Title repeated to up-weight title terms, so a query like
        # "what is a dosha" ranks the "What is a Dosha" passage first.
        corpus = [(d["title"] + ". ") * 3 + d["text"] for d in self.docs]
        self.vectorizer = TfidfVectorizer(
            preprocessor=preprocess, ngram_range=(1, 2), sublinear_tf=True
        )
        self.doc_matrix = self.vectorizer.fit_transform(corpus)

    def retrieve(self, query: str, top_k: int = 2, dosha_filter: str = None,
                 intent: str = None) -> list:
        """Return up to top_k passages as dicts with a similarity score.

        dosha_filter lets the dialogue layer inject state: once the user's
        phenotype is known, recommendation queries are boosted toward that
        dosha's passages (retrieval conditioned on conversation context).
        intent (optional) is the classified intent; passages of the matching
        kind (info vs advice) are boosted.
        """
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.doc_matrix)[0]

        # If the user explicitly names a dosha (after synonym normalization),
        # boost passages dedicated to that dosha over general passages that
        # merely mention it often.
        q_tokens = set(preprocess(query).split())
        named = {d for d in ("vata", "pitta", "kapha") if d in q_tokens}

        results = []
        for doc, sim in zip(self.docs, sims):
            score = float(sim)
            if doc["dosha"] in named:
                score *= 1.6  # explicit-mention boost
            if dosha_filter and doc["dosha"] == dosha_filter:
                score *= 1.5  # conversation-context boost
            if intent and doc.get("kind") == INTENT_KIND.get(intent):
                score *= INTENT_BOOST  # info vs advice, from the classified intent
            results.append({**doc, "score": round(score, 4)})

        results.sort(key=lambda d: d["score"], reverse=True)
        results = [r for r in results if r["score"] >= MIN_SIMILARITY]
        return results[:top_k]

    def answer(self, query: str, dosha_filter: str = None, intent: str = None) -> str:
        """Grounded answer: extract the best passages and cite them."""
        hits = self.retrieve(query, top_k=2, dosha_filter=dosha_filter, intent=intent)
        if not hits:
            return (
                "I could not find that in my Ayurveda knowledge base. "
                "You can ask me about Vata, Pitta, or Kapha, how prakriti "
                "is assessed, or diet and lifestyle recommendations."
            )
        parts = []
        for h in hits:
            parts.append(f"{h['text']}\n(Source: {h['title']})")
        return "\n\n".join(parts)


def llm_answer(query: str, passages: list) -> str:  # pragma: no cover
    """
    Optional generation hook. In a deployment with API access, the
    retrieved passages would be sent to an LLM as grounding context:

        system: "Answer ONLY from the provided Ayurveda passages."
        user:   f"Passages:\n{passages}\n\nQuestion: {query}"

    Kept out of the default path so the bot never produces health advice
    that is not present verbatim in the vetted knowledge base.
    """
    raise NotImplementedError
