"""
Text preprocessing pipeline.

Kept deliberately lightweight (regex + stopwords + normalization) so the
same function can run inside the RASA action server, the standalone demo,
and the test suite without heavyweight NLP dependencies. Domain synonyms
are normalized so that "vaat", "vat", "vata dosh" all map to "vata".
"""

import re
import unicodedata

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "am",
    "i", "me", "my", "we", "our", "you", "your", "it", "its", "this",
    "that", "these", "those", "and", "or", "but", "of", "to", "in",
    "on", "for", "with", "about", "as", "at", "by", "from", "do",
    "does", "did", "can", "could", "should", "would", "will", "what",
    "which", "who", "how", "when", "where", "why", "please", "tell",
}

# Domain-specific normalization: users type dosha names many different ways
# (Hindi transliterations, misspellings). Mapping them to canonical tokens
# before vectorization measurably improves both intent classification and
# retrieval for out-of-vocabulary spellings.
SYNONYMS = {
    "vat": "vata", "vaat": "vata", "vatta": "vata", "vayu": "vata",
    "pit": "pitta", "pitt": "pitta", "pita": "pitta",
    "kaf": "kapha", "kaff": "kapha", "kafff": "kapha", "kaph": "kapha",
    "cough": "kapha_maybe",  # ambiguous; kept distinct on purpose
    "dosh": "dosha", "doshas": "dosha", "prakruti": "prakriti",
    "body": "body", "type": "type",
}


def normalize(text: str) -> str:
    """Unicode-normalize, lowercase, strip punctuation."""
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str, remove_stopwords: bool = True) -> list:
    tokens = normalize(text).split()
    tokens = [SYNONYMS.get(t, t) for t in tokens]
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


def preprocess(text: str) -> str:
    """Full pipeline (stopwords removed): used for RETRIEVAL, where
    function words are noise and content words carry the signal."""
    return " ".join(tokenize(text))


def preprocess_light(text: str) -> str:
    """Normalization + synonym mapping, stopwords KEPT: used for INTENT
    CLASSIFICATION, where function words are discriminative ("what is X"
    vs "what should I eat for X" differ mostly in stopwords)."""
    return " ".join(tokenize(text, remove_stopwords=False))
