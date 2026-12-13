# Dosha Phenotype Chatbot (Ayurveda: Vata, Pitta, Kapha)

An NLP chatbot that determines a person's Ayurvedic constitutional phenotype
(prakriti) through a guided 10-question assessment, and answers Ayurveda
questions with retrieval-grounded responses from a curated knowledge base.

**Live demo: [phenotype-analysis-at.streamlit.app](https://phenotype-analysis-at.streamlit.app)**

<img src="docs/demo.png" alt="The chatbot starting the 10-question assessment" width="600">

Two deployment layers share one core engine:

```
Phenotype-analysis/
├── engine/                  # Framework-agnostic core (runs anywhere)
│   ├── preprocessing.py     #   normalization, synonyms, stopwords
│   ├── intent_classifier.py #   TF-IDF (word+char) -> LogisticRegression
│   ├── dosha_scorer.py      #   weighted questionnaire scoring -> phenotype
│   └── rag_retriever.py     #   TF-IDF retrieval over the knowledge base
├── knowledge/ayurveda_kb.json  # Curated, citable Ayurveda passages
├── app.py                   # Standalone CLI demo (state machine dialogue)
├── streamlit_app.py         # Web chat demo on the same engine (Streamlit)
├── rasa_bot/                # Production RASA 3.x project
│   ├── config.yml           #   DIET classifier, char n-grams, fallback
│   ├── domain.yml           #   intents, slots, form, responses
│   ├── data/                #   nlu.yml, rules.yml, stories.yml
│   └── actions/actions.py   #   thin adapters importing engine/
├── tests/test_suite.py      # 33 unit + integration tests
└── eval/                    # held-out dev/test sets + evaluate.py
```

## Quick start (no RASA needed)

```bash
pip install -r requirements.txt
python app.py --demo      # scripted end-to-end conversation
python app.py             # interactive chat
pytest tests/ -v          # run the test suite (33 tests)
```

## Web demo (Streamlit)

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The web demo runs the standalone engine with clickable answer buttons; you can
type a question in the middle of the quiz and it picks up where you left off.

## Running the full RASA bot

```bash
pip install rasa rasa-sdk
cd rasa_bot
rasa train
rasa run actions &         # starts the custom action server (port 5055)
rasa shell                 # chat with the trained bot
```

## What it does

1. Classifies user intent (greet, start_assessment, ask_dosha_info,
   ask_recommendation, provide_answer, show_result, bot_challenge, fallback).
2. Runs a 10-question slot-filling assessment; answers accepted as
   "a", "option b", "the second one", etc. Users can digress mid-assessment
   ("what is kapha?") and the form resumes automatically.
3. Scores answers with per-question dosha weight vectors, computes
   percentages, and classifies the phenotype as single (Vata), dual
   (Vata-Pitta), or Tridoshic, with a confidence level.
4. Answers knowledge questions via RAG: TF-IDF retrieval over a vetted
   knowledge base, with every answer citing its source passage. Once the
   phenotype is known, retrieval is biased toward the user's dosha.

See REPORT.pdf for the full architecture and design-decision writeup.

## Evaluation

The repo includes a held-out evaluation (`eval/`) so the bot's accuracy is measured rather than assumed.

```bash
python eval/evaluate.py            # frozen test set
python eval/evaluate.py --split dev --sweep   # threshold sweep on the dev set
```

**Intent classification**, on 143 held-out test messages (typos, slang, transliterations, mid-quiz
answers, and 21 off-topic messages the bot should decline):

| | Before | After |
|---|---|---|
| Accuracy | 73.4% | 81.8% |
| Macro F1 | 0.744 | 0.836 |
| Off-topic messages correctly declined | 52% | 90% |
| Wrong intents acted on with confidence | 18 | 6 |
| In-scope messages sent to the fallback reply | 16.4% | 16.4% |

What changed: 65 new training examples, including a new `out_of_scope` intent so questions like
"what is bitcoin" are declined instead of being answered as dosha questions. The 0.35 fallback
threshold was re-checked with a sweep on the dev set and kept. Trade-off: start_assessment (94% → 82%)
and ask_recommendation (94% → 89%) dipped, because some borderline messages now get the fallback reply.
Greetings and goodbyes in slang ("sup", "cya", "gotta go") are the weakest area.

**Retrieval**, on 30 test questions with known answer passages plus 5 the knowledge base cannot answer:

| | Before | After |
|---|---|---|
| Right passage ranked first | 86.7% | 90.0% |
| Right passage among the two shown | 96.7% | 96.7% |
| Unanswerable questions declined | 3 of 5 | 3 of 5 |

What changed: retrieval is now intent-aware. "What is kapha" becomes just "kapha" after stopword
removal, so the overview tied with the diet passages and often lost. Each passage is now labeled
`info` or `advice`, and the classified intent (asking what something is vs. what to do) boosts the
matching kind. The demo exposed this; it was added to the dev set, and the boost (1.3) was picked
there: any value from 1.1 to 2.0 fixed the dev misses. Still weak: two questions outside the
knowledge base ("can ayurveda cure diabetes") get an answer instead of a polite decline.

**How the numbers were kept honest:**
- Two separate hand-written sets: `dev` (77 messages, used for tuning) and `test` (143 messages,
  used only to report). The test files are frozen; `evaluate.py` checks their SHA-256 before running.
- New training examples came from dev-set errors. Each was checked against the test set, and two
  that were near-copies of test messages were dropped.
- The baseline test errors were printed once before tuning, which is a mild source of bias.
  The test set was scored twice after that: once after the classifier changes and once after
  the retrieval change, with no tuning in between.
- All messages were written by the developer, not collected from real users, and the sets are
  small, so treat the numbers as indicative. 5 test messages (e.g. "Hello!", "A") match training
  examples after normalization.

## Disclaimer

This tool is for education and self-reflection. It is not medical advice
and does not diagnose or treat any condition.
