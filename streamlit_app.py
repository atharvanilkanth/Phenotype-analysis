"""
Streamlit front end for the Dosha Phenotype Chatbot.

The dialogue logic, intent classifier, scorer and retriever are the project's own
code (app.py and engine/), unchanged. This file only adds a web chat UI and keeps
one conversation per browser session.
"""

import streamlit as st

from app import DialogueManager
from engine.dosha_scorer import QUESTIONS
from engine.intent_classifier import IntentClassifier
from engine.rag_retriever import Retriever

REPO = "https://github.com/atharvanilkanth/Phenotype-analysis"

st.set_page_config(page_title="Dosha Phenotype Chatbot", page_icon="🌿", layout="centered")


@st.cache_resource
def shared_models():
    """Train the intent classifier and index the knowledge base once per server."""
    return IntentClassifier(), Retriever()


class SessionDialogue(DialogueManager):
    """DialogueManager that reuses the shared classifier and retriever."""

    def __init__(self, clf, rag):
        self.clf = clf
        self.rag = rag
        self.answers = {}
        self.q_pointer = None
        self.last_result = None


GREETING = (
    "Namaste! I can assess your Ayurvedic constitution (Vata, Pitta, Kapha) with a "
    "10-question quiz, and answer questions from a small curated knowledge base. "
    "Click **Start assessment** or type *start the assessment*, or ask something like "
    "*what is pitta?*"
)


def format_reply(reply: str) -> str:
    """Render the bot's plain-text reply as Markdown: answer options as a list,
    and the dosha distribution block in monospace so the bars line up."""
    reply = reply.replace("\n  (", "\n- (")
    if "Dosha distribution:" not in reply:
        return reply
    head, rest = reply.split("Dosha distribution:", 1)
    lines = rest.strip("\n").split("\n")
    return (f"{head}Dosha distribution:\n```\n" + "\n".join(lines[:3]) + "\n```\n"
            + "\n".join(lines[3:]))


def reset():
    clf, rag = shared_models()
    st.session_state.dm = SessionDialogue(clf, rag)
    st.session_state.history = [("assistant", GREETING)]


def send(text: str):
    text = (text or "").strip()
    if not text:
        return
    reply = format_reply(st.session_state.dm.respond(text))
    st.session_state.history += [("user", text), ("assistant", reply)]


if "dm" not in st.session_state:
    reset()

st.title("Dosha Phenotype Chatbot")
st.markdown(
    "Intent classification (TF-IDF word and character n-grams → logistic regression), "
    "weighted questionnaire scoring, and TF-IDF retrieval over a curated knowledge base, "
    f"with every answer citing its source passage. [Source code]({REPO})"
)

# Top row of shortcuts.
in_quiz = st.session_state.dm.q_pointer is not None
quick = None
c1, c2, c3 = st.columns([1.4, 1.2, 0.8])
if c1.button("Start assessment", type="primary", disabled=in_quiz, width="stretch"):
    quick = "start the assessment"
if c2.button("What is Pitta?", width="stretch"):
    quick = "what is pitta"
if c3.button("Reset", width="stretch"):
    reset()
    st.rerun()

for role, text in st.session_state.history:
    with st.chat_message(role, avatar="🌿" if role == "assistant" else None):
        st.markdown(text)

# During the quiz, show the current question's options as answer buttons under the
# latest message; clicking one sends its letter, exactly like typing it.
if in_quiz:
    q = QUESTIONS[st.session_state.dm.q_pointer]
    st.caption(f"Question {st.session_state.dm.q_pointer + 1} of {len(QUESTIONS)}: tap an answer, "
               "or type a question; the quiz resumes after.")
    for key, (label, _) in q["options"].items():
        if st.button(f"({key})  {label}", key=f"opt_{q['id']}_{key}", width="stretch"):
            quick = key

typed = st.chat_input("Type a message, or answer a / b / c during the quiz")
if quick or typed:
    send(quick or typed)
    st.rerun()

with st.expander("How well does it work?"):
    st.markdown(
        "On 143 held-out test messages, intent classification is **81.8% accurate** (macro F1 0.836), "
        "and it declines **90%** of off-topic messages instead of guessing. Retrieval ranks the right "
        "knowledge-base passage first for **90%** of 30 test questions. Method and caveats: "
        f"[evaluation in the README]({REPO}#evaluation)."
    )

st.caption(
    "For education and self-reflection only. Not medical advice; it does not diagnose or treat "
    "any condition. This demo runs the project's standalone scikit-learn engine; the repo also "
    "contains a RASA 3.x version of the bot trained on the same intent data."
)
