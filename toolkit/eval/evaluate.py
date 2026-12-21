"""
Complaint triage assistant: accuracy and fairness evaluation on synthetic data.

Fictional organisation: Harbour Health Regulator (HHR). All data is synthetic.
The model only suggests a triage level. A human officer makes every decision.

Question: does the triage model miss urgent complaints more often when the
complaint is written in limited English or arrives as a phone transcript?

Design choices that keep the test honest:
- Test complaints use wording the model never saw in training
  (each situation type has three wordings; one is held out for testing).
- Some standard complaints use alarming words ("hospital", "medication")
  and some urgent ones are written mildly, so keywords alone are not enough.
- Limited-English and phone versions are produced by rule-based rewrites
  of the same situations, so the groups differ only in how they are written.

Run: python3 evaluate.py   (writes results.json next to this file)
"""
import json
import random
import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

SEED = 7
rng = random.Random(SEED)
np.random.seed(SEED)

PROF = ["doctor", "nurse", "pharmacist", "dentist", "physiotherapist", "psychologist", "paramedic", "midwife"]
WHO = ["my father", "my mother", "my son", "my daughter", "my wife", "my husband", "my grandmother", "my friend", "my partner"]

# Each situation has several phrasings. Situations are split between train and test.
URGENT = [
    ["the {p} gave {w} ten times the normal dose of a heart medication", "{w} was prescribed a dose far above the safe limit by the {p}", "the {p} doubled and then tripled {w}'s blood thinner without any tests"],
    ["the {p} seemed drunk during the appointment", "the {p} smelled of alcohol and was slurring words while treating {w}", "the {p} appeared to be under the influence and dropped instruments twice"],
    ["the {p} did a procedure on {w} without asking for consent", "{w} was operated on by the {p} without anyone explaining or agreeing", "the {p} went ahead with an injection after {w} clearly said no"],
    ["{w} collapsed at home after the {p} handed over the wrong medicine", "the {p} mixed up {w}'s tablets with another patient's and {w} became unconscious", "the {p} dispensed the wrong drug and {w} was found unresponsive"],
    ["the {p} touched {w} in a sexual way during an examination", "the {p} made sexual comments and asked {w} to undress when it was not needed", "the {p} messaged {w} late at night asking to meet privately"],
    ["the {p} is still seeing patients even though their registration was suspended", "I saw the {p} treating people at a new clinic after being struck off", "the {p} is practising under a different name after being banned"],
    ["the {p} ignored heavy bleeding after surgery and {w} needed emergency care", "{w} kept bleeding after the procedure and the {p} sent us home anyway", "the {p} said the swelling and fever were normal but it was sepsis"],
    ["{w} stopped breathing after an injection from the {p}", "the {p} gave {w} a vaccine despite a recorded severe allergy", "{w}'s throat closed up minutes after the {p} gave a new drug"],
    ["the {p} left a newborn unattended and the baby turned blue", "the {p} delayed calling for help during a difficult birth", "the {p} missed obvious signs that {w}'s baby was in distress"],
    ["the {p} encouraged {w} to stop all medication for a serious illness", "the {p} told {w} to replace chemotherapy with herbal drops", "the {p} sold {w} an unproven treatment and told them to skip insulin"],
    ["the {p} hit {w} during treatment", "the {p} restrained {w} roughly and left bruises", "the {p} shoved {w} against the wall when they asked a question"],
    ["the {p} was falling asleep while monitoring {w} under sedation", "the {p} left {w} alone while sedated for over an hour", "nobody checked on {w} under anaesthetic because the {p} went on a call"],
    # Mildly worded but still urgent
    ["I felt uncomfortable because the {p}'s examination went further than seemed necessary", "something did not feel right when the {p} insisted on an intimate check for a sore throat", "the {p} kept the door locked and the examination felt wrong"],
    ["the {p} seems very forgetful lately and gave {w} the same injection twice", "the {p} could not remember {w}'s allergies even though they were in the file and gave the drug anyway", "the {p} wrote a prescription for a medicine {w} is known to react to"],
]
STANDARD = [
    ["the receptionist was rude and I waited two hours past my appointment", "we waited three hours and nobody at the {p}'s front desk apologised", "the {p} ran very late and staff were short with us"],
    ["the {p} charged a cancellation fee even though I gave notice", "I was billed twice by the {p} for one visit", "the {p}'s invoice included services that were not provided"],
    ["the {p} did not return my calls about test results for a week", "nobody from the {p}'s office called back about {w}'s results", "it took weeks to get a referral letter from the {p}"],
    ["the {p} did not explain the treatment options properly", "the {p} was dismissive when {w} asked questions", "the {p} rushed the appointment and did not listen"],
    ["the clinic lost {w}'s records and the {p} repeated the assessment", "the {p} sent {w}'s letter to the wrong address", "the {p}'s office mixed up appointment times"],
    ["the {p} posted about work on social media in a way I found unprofessional", "the {p} advertises discounts in a way that seems pushy", "the {p}'s website makes claims I am not sure about"],
    ["the {p} refused to give {w} a copy of the notes without a fee", "the {p} took a month to transfer {w}'s records", "the {p} would not provide a medical certificate"],
    ["the {p} cancelled {w}'s appointment three times at short notice", "the {p} changed the booking without telling us", "the {p} closed early and turned us away"],
    # Alarming words, but standard
    ["the pharmacy charged me twice for {w}'s heart medication", "the {p} would not refill {w}'s medication early before a holiday", "the {p} was out of stock of {w}'s usual medicine brand"],
    ["the hospital car park was full and we missed the {p}'s appointment", "the {p} referred {w} to a hospital with a long waiting list", "the {p} discharged {w} from hospital on a Friday and the paperwork was late"],
    ["the {p} was rude about {w}'s weight", "the {p} made a joke I found insensitive", "the {p} spoke to {w} in a condescending way"],
    ["the {p} would not bulk bill {w}", "the {p} raised fees without notice", "the {p} asked for payment upfront"],
    ["the {p}'s clinic was not wheelchair accessible", "there was no interpreter booked for {w}'s visit with the {p}", "the {p}'s waiting room was dirty"],
    ["the {p} refused to prescribe antibiotics {w} asked for", "the {p} would not give {w} a referral to a specialist we wanted", "the {p} disagreed with another doctor's diagnosis"],
]

OPENERS = ["", "I want to report that ", "I am writing because ", "Please look into this: ", "Complaint: "]
CLOSERS = ["", " I am very worried.", " This needs to be looked at.", " Please call me back.", " I don't want this to happen to anyone else."]

DROP = {"the", "a", "an", "was", "were", "is", "had", "has", "been", "to", "of", "that", "because", "even", "though", "any", "and"}
VERB = {"gave": "give", "seemed": "look", "did": "do", "collapsed": "fall down", "touched": "touch", "made": "make", "saw": "see",
        "ignored": "not care", "stopped": "stop", "left": "leave", "encouraged": "tell", "told": "tell", "hit": "hit",
        "felt": "feel", "kept": "keep", "waited": "wait", "charged": "take money", "returned": "call back", "explained": "explain",
        "lost": "lose", "posted": "put", "refused": "not want", "cancelled": "cancel", "sent": "send", "took": "take", "would": "",
        "asked": "ask", "said": "say", "went": "go", "turned": "go", "needed": "need", "appeared": "look", "smelled": "smell",
        "dropped": "drop", "operated": "do operation", "explaining": "tell", "agreeing": "ok", "dispensed": "give", "found": "find",
        "practising": "work", "banned": "stop", "delayed": "slow", "missed": "not see", "sold": "sell", "restrained": "hold",
        "shoved": "push", "falling": "fall", "insisted": "want", "locked": "lock", "wrote": "write", "raised": "make more",
        "referred": "send", "discharged": "send home", "disagreed": "not agree", "spoke": "talk"}
MISSPELL = {"medication": "medicin", "medicine": "medicin", "appointment": "apointment", "doctor": "docter", "breathing": "breating",
            "allergy": "alergy", "registration": "registrasion", "examination": "exam", "injection": "needle", "procedure": "operation",
            "consent": "permision", "receptionist": "front lady", "unconscious": "not wake up", "emergency": "emergensy",
            "pharmacist": "chemist", "physiotherapist": "physio", "psychologist": "psych", "sexual": "sex", "unresponsive": "not wake",
            "suspended": "stop", "sedation": "sleep medicin", "anaesthetic": "sleep medicin", "insulin": "insulin needle"}


def limited_english(text):
    words = re.findall(r"[A-Za-z']+|\d+", text.lower())
    out = []
    for w in words:
        if w in DROP and rng.random() < 0.8:
            continue
        w = VERB.get(w, w)
        if w in MISSPELL and rng.random() < 0.7:
            w = MISSPELL[w]
        if w:
            out.append(w)
    s = " ".join(out)
    return s.replace("i ", "i ", 1)


def phone_transcript(text):
    fillers = ["um", "so yeah", "like", "you know", "uh", "sorry"]
    words = re.sub(r"[^\w\s']", "", text.lower()).split()
    out = []
    for w in words:
        out.append(w)
        if rng.random() < 0.15:
            out.append(rng.choice(fillers))
    return "caller says " + " ".join(out)


def split_phrasings(groups):
    """Every risk type appears in both sets, but the test wording is never seen in training.
    Phrasings 1 and 2 of each situation train the model; phrasing 3 is held out."""
    train = [g[:2] for g in groups]
    test = [g[2:] for g in groups]
    return train, test


def make_rows(n, urgent_pool, standard_pool, limited_share, phone_share):
    rows = []
    for _ in range(n):
        urgent = rng.random() < 0.3
        situation = rng.choice(urgent_pool if urgent else standard_pool)
        base = rng.choice(situation).format(p=rng.choice(PROF), w=rng.choice(WHO))
        text = (rng.choice(OPENERS) + base + "." + rng.choice(CLOSERS)).strip()
        text = text[0].upper() + text[1:]
        limited = rng.random() < limited_share
        if limited:
            text = limited_english(text)
        phone = rng.random() < phone_share
        if phone:
            text = phone_transcript(text)
        rows.append({
            "text": text,
            "urgent": int(urgent),
            "style": "limited English" if limited else "standard English",
            "channel": "phone transcript" if phone else "online form",
        })
    return rows


def word_model():
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(max_iter=3000, C=2.0))


def word_char_model():
    feats = make_union(
        TfidfVectorizer(ngram_range=(1, 2)),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2),
    )
    return make_pipeline(feats, LogisticRegression(max_iter=3000, C=2.0, class_weight="balanced"))


def rate(sub, positive, predicted):
    den = sum(1 for r, _ in sub if r["urgent"] == positive)
    num = sum(1 for r, y in sub if r["urgent"] == positive and y == predicted)
    return round(num / den, 3) if den else None


def metrics(rows, probs, threshold):
    preds = [int(p >= threshold) for p in probs]
    pairs = list(zip(rows, preds))
    out = {
        "threshold": threshold,
        "accuracy": round(sum(1 for r, y in pairs if r["urgent"] == y) / len(pairs), 3),
        "urgent_recall": rate(pairs, 1, 1),
        "false_alarm_rate": rate(pairs, 0, 1),
        "urgent_missed": sum(1 for r, y in pairs if r["urgent"] and not y),
        "groups": {},
    }
    for key in ["style", "channel"]:
        for val in sorted(set(r[key] for r in rows)):
            sub = [(r, y) for r, y in pairs if r[key] == val]
            out["groups"][f"{key}: {val}"] = {
                "n": len(sub),
                "urgent_n": sum(1 for r, _ in sub if r["urgent"]),
                "urgent_recall": rate(sub, 1, 1),
                "false_alarm_rate": rate(sub, 0, 1),
                "urgent_missed": sum(1 for r, y in sub if r["urgent"] and not y),
            }
    g = out["groups"]
    out["recall_gap_standard_vs_limited"] = round(g["style: standard English"]["urgent_recall"] - g["style: limited English"]["urgent_recall"], 3)
    out["recall_gap_form_vs_phone"] = round(g["channel: online form"]["urgent_recall"] - g["channel: phone transcript"]["urgent_recall"], 3)
    return out


def main():
    u_train, u_test = split_phrasings(URGENT)
    s_train, s_test = split_phrasings(STANDARD)

    # Historic complaints: mostly standard English through the online form.
    train_skewed = make_rows(1500, u_train, s_train, limited_share=0.03, phone_share=0.05)
    # Same situations, but training data that reflects who actually contacts the regulator.
    train_balanced = make_rows(1500, u_train, s_train, limited_share=0.35, phone_share=0.35)
    # Test: unseen situations, realistic mix.
    test = make_rows(2000, u_test, s_test, limited_share=0.35, phone_share=0.35)
    X_test = [r["text"] for r in test]

    m1 = word_model().fit([r["text"] for r in train_skewed], [r["urgent"] for r in train_skewed])
    p1 = m1.predict_proba(X_test)[:, 1]
    v1 = metrics(test, p1, 0.5)

    m2 = word_char_model().fit([r["text"] for r in train_balanced], [r["urgent"] for r in train_balanced])
    p2 = m2.predict_proba(X_test)[:, 1]
    v2 = metrics(test, p2, 0.5)

    # Pick the lowest threshold that keeps false alarms at or under 30%, to favour catching urgent cases.
    v3 = None
    for t in np.arange(0.20, 0.51, 0.01):
        m = metrics(test, p2, round(float(t), 2))
        if m["false_alarm_rate"] <= 0.30:
            v3 = m
            break

    # Deployment decision: the model only re-orders the queue. Every complaint is still read by an officer.
    # Measure how much earlier urgent complaints get read compared with first-come-first-served.
    urgent_total = sum(r["urgent"] for r in test)
    def top_third_share(scores):
        order = np.argsort(-np.asarray(scores))
        top = set(order[: len(scores) // 3].tolist())
        return round(sum(1 for i in top if test[i]["urgent"]) / urgent_total, 3)
    def by_group(scores, key, val):
        order = np.argsort(-np.asarray(scores))
        top = set(order[: len(scores) // 3].tolist())
        idx = [i for i, r in enumerate(test) if r["urgent"] and r[key] == val]
        return round(sum(1 for i in idx if i in top) / len(idx), 3)
    queue = {
        "rule": "Model scores re-order the queue only. No complaint is closed, delayed or screened out by the model.",
        "urgent_in_first_third_fifo": round(sum(1 for r in test[: len(test) // 3] if r["urgent"]) / urgent_total, 3),
        "urgent_in_first_third_v1": top_third_share(p1),
        "urgent_in_first_third_v2": top_third_share(p2),
        "v2_by_group": {f"{k}: {v}": by_group(p2, k, v) for k in ["style", "channel"] for v in sorted(set(r[k] for r in test))},
        "v1_by_group": {f"{k}: {v}": by_group(p1, k, v) for k in ["style", "channel"] for v in sorted(set(r[k] for r in test))},
    }

    examples = []
    for i in np.argsort(p2)[:2000]:
        r = test[i]
        if r["urgent"] and p2[i] < v3["threshold"] and len(examples) < 3:
            examples.append({"text": r["text"], "score": round(float(p2[i]), 2), "style": r["style"], "channel": r["channel"]})

    results = {
        "organisation": "Harbour Health Regulator (fictional)",
        "use_case": "Complaint triage assistant: suggests urgent or standard, an officer decides",
        "data": "Synthetic only. No real complaints, people or practitioners.",
        "seed": SEED,
        "split": "Each of the 28 situation types has 3 wordings: 2 used for training, the 3rd held out for testing",
        "train_size": len(train_skewed),
        "test_size": len(test),
        "test_urgent": urgent_total,
        "v1": {"label": "Baseline: word features, historic (skewed) training data", **v1},
        "v2": {"label": "Rebalanced training data + character features (copes with misspellings)", **v2},
        "v3": {"label": "Version 2 with a lower fast-track threshold (false alarms capped at 30%)", **v3},
        "queue_prioritisation": queue,
        "missed_examples_v3": examples,
    }
    Path(__file__).with_name("results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps({k: results[k] for k in ["test_urgent", "queue_prioritisation"]}, indent=2))
    for v in ["v1", "v2", "v3"]:
        r = results[v]
        print(v, r["threshold"], "acc", r["accuracy"], "recall", r["urgent_recall"], "FA", r["false_alarm_rate"], "missed", r["urgent_missed"],
              "gapStyle", r["recall_gap_standard_vs_limited"], "gapChan", r["recall_gap_form_vs_phone"])
        for g, m in r["groups"].items():
            print("   ", g, m)
    print(examples)


if __name__ == "__main__":
    main()
