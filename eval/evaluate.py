"""
Evaluate the intent classifier and the retriever on held-out messages.

    python eval/evaluate.py                  # report on the frozen TEST set
    python eval/evaluate.py --split dev      # report on the DEV set (used for tuning)
    python eval/evaluate.py --split dev --sweep   # fallback-threshold sweep on DEV

Sets (eval/*.jsonl), all written by hand and never used for training:
  intent_dev.jsonl / intent_test.jsonl        {"text", "intent"}; intent "fallback" means the
                                              message is out of scope and the bot should not guess
  retrieval_dev.jsonl / retrieval_test.jsonl  {"query", "relevant": [passage ids]}; an empty list
                                              means the knowledge base has no answer

The TEST files are frozen (checksums in TEST_SET_SHA256.txt); tune only on DEV.
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine import intent_classifier as ic  # noqa: E402
from engine.preprocessing import normalize  # noqa: E402
from engine.rag_retriever import Retriever  # noqa: E402

EVAL = Path(__file__).resolve().parent


def load(name):
    return [json.loads(l) for l in open(EVAL / name, encoding="utf-8") if l.strip()]


def check_frozen():
    expected = {}
    for line in open(EVAL / "TEST_SET_SHA256.txt"):
        digest, fname = line.split()
        expected[fname] = digest
    for fname, digest in expected.items():
        actual = hashlib.sha256(open(EVAL / fname, "rb").read()).hexdigest()
        if actual != digest:
            sys.exit(f"{fname} has changed since it was frozen; the test set must not be edited.")


def predict_all(clf, texts, threshold):
    """Same decision rule as IntentClassifier.predict, with a configurable threshold."""
    proba = clf.pipeline.predict_proba(texts)
    classes = clf.pipeline.named_steps["clf"].classes_
    preds = []
    for p in proba:
        best = int(p.argmax())
        label = classes[best]
        if p[best] < threshold or label == "out_of_scope":
            label = "fallback"
        preds.append(label)
    return preds, proba.max(axis=1)


def intent_report(rows, clf, threshold):
    texts = [r["text"] for r in rows]
    gold = [r["intent"] for r in rows]
    preds, conf = predict_all(clf, texts, threshold)
    labels = sorted(set(gold))
    acc = float(np.mean([g == p for g, p in zip(gold, preds)]))
    macro_f1 = float(f1_score(gold, preds, labels=labels, average="macro", zero_division=0))
    in_scope = [i for i, g in enumerate(gold) if g != "fallback"]
    oos = [i for i, g in enumerate(gold) if g == "fallback"]
    res = dict(
        n=len(rows), accuracy=round(acc, 4), macro_f1=round(macro_f1, 4),
        in_scope_accuracy=round(float(np.mean([gold[i] == preds[i] for i in in_scope])), 4),
        # in-scope messages the bot refused to answer (said "I did not get that")
        false_fallback_rate=round(float(np.mean([preds[i] == "fallback" for i in in_scope])), 4),
        # out-of-scope messages correctly sent to the fallback reply
        out_of_scope_caught=round(float(np.mean([preds[i] == "fallback" for i in oos])), 4) if oos else None,
        # wrong answers given with enough confidence to act on them
        confident_errors=int(sum(1 for g, p in zip(gold, preds) if g != p and p != "fallback")),
        per_intent={l: round(float(np.mean([p == l for g, p in zip(gold, preds) if g == l])), 3) for l in labels},
        errors=[dict(text=t, gold=g, pred=p, conf=round(float(c), 2))
                for t, g, p, c in zip(texts, gold, preds, conf) if g != p],
    )
    return res


def retrieval_report(rows, rag, clf=None):
    """Retrieval as the bot runs it: the query's classified intent is passed along."""
    def run(q):
        intent = clf.predict(q)[0] if clf else None
        return rag.retrieve(q, top_k=2, intent=intent)
    in_kb = [r for r in rows if r["relevant"]]
    out_kb = [r for r in rows if not r["relevant"]]
    top1, at2, misses = [], [], []
    for r in in_kb:
        hits = [h["id"] for h in run(r["query"])]
        top1.append(bool(hits) and hits[0] in r["relevant"])
        at2.append(any(h in r["relevant"] for h in hits))
        if not top1[-1]:
            misses.append(dict(query=r["query"], expected=r["relevant"], got=hits))
    refused = []
    for r in out_kb:
        hits = run(r["query"])
        refused.append(not hits)
        if hits:
            misses.append(dict(query=r["query"], expected="no answer", got=[h["id"] for h in hits]))
    return dict(
        n_in_kb=len(in_kb), top1=round(float(np.mean(top1)), 4), recall_at_2=round(float(np.mean(at2)), 4),
        n_out_of_kb=len(out_kb), out_of_kb_refused=round(float(np.mean(refused)), 4) if out_kb else None,
        misses=misses,
    )


def overlap_warning(rows):
    train = {normalize(t) for ex in ic.TRAINING_DATA.values() for t in ex}
    dup = [r["text"] for r in rows if normalize(r["text"]) in train]
    if dup:
        print(f"WARNING: {len(dup)} eval messages also appear in the training data: {dup}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--sweep", action="store_true", help="fallback-threshold sweep (dev only)")
    ap.add_argument("--json", help="write the full report to this file")
    a = ap.parse_args()
    if a.split == "test":
        check_frozen()
        if a.sweep:
            sys.exit("Sweep on dev, not test.")

    rows = load(f"intent_{a.split}.jsonl")
    overlap_warning(rows)
    clf = ic.IntentClassifier()

    if a.sweep:
        print("threshold  accuracy  macro_f1  false_fallback  oos_caught  confident_errors")
        for t in np.arange(0.20, 0.71, 0.05):
            r = intent_report(rows, clf, t)
            print(f"  {t:.2f}     {r['accuracy']:.3f}     {r['macro_f1']:.3f}      {r['false_fallback_rate']:.3f}"
                  f"        {r['out_of_scope_caught']:.3f}        {r['confident_errors']}")
        return

    intents = intent_report(rows, clf, ic.FALLBACK_THRESHOLD)
    retrieval = retrieval_report(load(f"retrieval_{a.split}.jsonl"), Retriever(), clf)
    print(f"== Intent classification ({a.split}, {intents['n']} messages, threshold {ic.FALLBACK_THRESHOLD})")
    for k in ("accuracy", "macro_f1", "in_scope_accuracy", "false_fallback_rate", "out_of_scope_caught",
              "confident_errors"):
        print(f"  {k:22s} {intents[k]}")
    print("  per intent:", ", ".join(f"{k} {v:.2f}" for k, v in intents["per_intent"].items()))
    print(f"  errors ({len(intents['errors'])}):")
    for e in intents["errors"]:
        print(f"    {e['text']!r:55s} gold={e['gold']:18s} pred={e['pred']:18s} conf={e['conf']}")
    print(f"\n== Retrieval ({a.split}, {retrieval['n_in_kb']} in-KB + {retrieval['n_out_of_kb']} out-of-KB questions)")
    for k in ("top1", "recall_at_2", "out_of_kb_refused"):
        print(f"  {k:22s} {retrieval[k]}")
    for m in retrieval["misses"]:
        print(f"    miss: {m['query']!r:55s} expected={m['expected']} got={m['got']}")
    if a.json:
        json.dump(dict(split=a.split, threshold=ic.FALLBACK_THRESHOLD, intents=intents, retrieval=retrieval),
                  open(a.json, "w"), indent=2)


if __name__ == "__main__":
    main()
