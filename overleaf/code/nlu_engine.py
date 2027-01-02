import math
import re
from typing import Any, Dict, List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


INTENT_TEMPLATES: List[Dict[str, str]] = [
    {"intent": "Greeting", "text": "hello hi hey greetings good morning hello world", "reply": "Hello! Welcome to SignSense AI. How can I help you today?"},
    {"intent": "Social Check-in", "text": "hello how are you how are you doing how you", "reply": "I'm doing great, thank you for asking! How are you?"},
    {"intent": "Question", "text": "how are you what where when who why are you", "reply": "That sounds like a question — you can add more signs or run the LangGraph assistant for a detailed answer."},
    {"intent": "Statement", "text": "you are world hello world you hello", "reply": "Statement understood and logged cleanly."},
    {"intent": "Assistance", "text": "help please urgent emergency support assist need", "reply": "High-priority assistance detected. Ready to dispatch an n8n alert if enabled."},
]

POS_LEXICON: Dict[str, str] = {
    "hello": "INTJ (Greeting)",
    "how": "WH-ADV (Interrogative)",
    "are": "VERB (Copula)",
    "you": "PRON (2nd Person)",
    "world": "NOUN (Entity)",
    "thanks": "NOUN/INTJ (Gratitude)",
    "help": "VERB/NOUN (Action)",
    "please": "ADV (Politeness)",
    "yes": "INTJ (Affirmation)",
    "no": "INTJ (Negation)",
}

POSITIVE_WORDS = {"hello", "good", "great", "thanks", "world", "welcome", "happy", "love"}
URGENT_WORDS = {"help", "urgent", "emergency", "stop", "pain", "danger"}


class NLUEngine:
    """NLP & Natural Language Understanding engine using TF-IDF semantics, intent scoring, NER slots, and POS tagging."""

    def __init__(self):
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        corpus = [item["text"] for item in INTENT_TEMPLATES]
        self._corpus_matrix = self._vectorizer.fit_transform(corpus)

    def analyze(self, text_or_tokens: Any) -> Dict[str, Any]:
        if isinstance(text_or_tokens, list):
            tokens = [str(t).strip().lower() for t in text_or_tokens if str(t).strip()]
            raw_text = " ".join(tokens)
        else:
            raw_text = str(text_or_tokens or "").strip()
            tokens = re.findall(r"[a-zA-Z0-9_'-]+", raw_text.lower())

        if not tokens:
            return {
                "raw_text": "",
                "tokens": [],
                "pos_tags": [],
                "entities": [],
                "intent_scores": [{"intent": item["intent"], "score": 0.0} for item in INTENT_TEMPLATES],
                "top_intent": "None",
                "sentiment": {"label": "Neutral", "score": 0.5},
                "semantic_match": None,
                "readability": {"token_count": 0, "unique_tokens": 0, "lexical_diversity": 0.0},
            }

        # 1. TF-IDF semantic intent classification
        q_vec = self._vectorizer.transform([raw_text])
        sims = cosine_similarity(q_vec, self._corpus_matrix)[0]
        # Softmax calibration over TF-IDF cosine similarities
        scaled = np.exp(sims * 5.0)
        probs = scaled / (np.sum(scaled) + 1e-12)

        intent_scores = [
            {
                "intent": INTENT_TEMPLATES[i]["intent"],
                "score": float(probs[i]),
                "similarity": float(sims[i]),
                "suggested_reply": INTENT_TEMPLATES[i]["reply"],
            }
            for i in range(len(INTENT_TEMPLATES))
        ]
        intent_scores.sort(key=lambda x: x["score"], reverse=True)

        # 2. POS tagging & Named-Entity / Slot Extraction
        pos_tags = [{"token": tok, "pos": POS_LEXICON.get(tok, "WORD (Custom)")} for tok in tokens]
        entities = []
        for idx, tok in enumerate(tokens):
            if tok == "hello":
                entities.append({"text": tok, "slot": "GREETING", "index": idx})
            elif tok in {"you", "i", "we"}:
                entities.append({"text": tok, "slot": "PERSON_PRONOUN", "index": idx})
            elif tok in {"how", "what", "who", "where", "when"}:
                entities.append({"text": tok, "slot": "INTERROGATIVE", "index": idx})
            elif tok == "world":
                entities.append({"text": tok, "slot": "GLOBAL_OBJECT", "index": idx})
            elif tok in URGENT_WORDS:
                entities.append({"text": tok, "slot": "URGENCY_SIGNAL", "index": idx})
            elif tok not in POS_LEXICON:
                entities.append({"text": tok, "slot": "CUSTOM_SIGN", "index": idx})

        # 3. Sentiment / Valence scoring
        pos_hits = sum(1 for t in tokens if t in POSITIVE_WORDS)
        urg_hits = sum(1 for t in tokens if t in URGENT_WORDS)
        raw_val = 0.55 + 0.18 * pos_hits - 0.25 * urg_hits
        valence = max(0.05, min(0.98, raw_val))
        if urg_hits > 0:
            sent_label = "Urgent / Alert"
        elif valence >= 0.65:
            sent_label = "Positive"
        else:
            sent_label = "Neutral"

        # 4. Bigrams & lexical metrics
        bigrams = [f"{tokens[i]} → {tokens[i+1]}" for i in range(len(tokens) - 1)]
        unique_cnt = len(set(tokens))

        return {
            "raw_text": raw_text,
            "tokens": tokens,
            "bigrams": bigrams,
            "pos_tags": pos_tags,
            "entities": entities,
            "intent_scores": intent_scores,
            "top_intent": intent_scores[0]["intent"],
            "semantic_match": intent_scores[0],
            "sentiment": {"label": sent_label, "score": round(valence, 3)},
            "readability": {
                "token_count": len(tokens),
                "unique_tokens": unique_cnt,
                "lexical_diversity": round(unique_cnt / max(len(tokens), 1), 2),
                "entropy_bits": round(math.log2(max(unique_cnt, 1)), 2),
            },
        }

