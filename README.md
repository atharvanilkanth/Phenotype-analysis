# Dosha Phenotype Chatbot (Ayurveda: Vata, Pitta, Kapha)

An NLP chatbot that determines a person's Ayurvedic constitutional phenotype
(prakriti) through a guided 10-question assessment, and answers Ayurveda
questions with retrieval-grounded responses from a curated knowledge base.

**Live demo:** _add your Streamlit link here after deploying_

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
└── tests/test_suite.py      # 32 unit + integration tests
```

## Quick start (no RASA needed)

```bash
pip install -r requirements.txt
python app.py --demo      # scripted end-to-end conversation
python app.py             # interactive chat
pytest tests/ -v          # run the test suite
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

## Disclaimer

This tool is for education and self-reflection. It is not medical advice
and does not diagnose or treat any condition.
