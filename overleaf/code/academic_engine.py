import hashlib
import io
import math
import re
import xml.etree.ElementTree as ET
import zipfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Curated academic reference corpus (sign language, ML/DL, HCI, accessibility literature)
# plus user-submitted custom reference sources.
REFERENCE_CORPUS: List[Dict[str, str]] = [
    {
        "id": "REF-1",
        "title": "Real-Time Sign Language Recognition Using MobileNetV2 Transfer Learning (IEEE Access)",
        "text": (
            "Sign language recognition bridges the communication gap between deaf individuals and hearing communities. "
            "Transfer learning with MobileNetV2 enables lightweight real-time hand gesture classification on edge devices. "
            "Images are resized to 224 by 224 pixels, normalized, and passed through depthwise separable convolutions "
            "followed by global average pooling and a dense softmax classification layer."
        ),
    },
    {
        "id": "REF-2",
        "title": "MediaPipe Hand Landmarks with Random Forest Classification for Campus Accessibility (Springer HCI)",
        "text": (
            "Detecting the hand region first prevents background faces from distracting convolutional classifiers. "
            "MediaPipe extracts 21 three-dimensional hand keypoints per frame, providing scale-invariant coordinates "
            "that a scikit-learn Random Forest classifier categorizes with low latency in web-based help desk systems."
        ),
    },
    {
        "id": "REF-3",
        "title": "Explainable AI via Grad-CAM and Latent Space Visualization in Vision Models (CVPR Workshop)",
        "text": (
            "Gradient-weighted Class Activation Mapping highlights discriminative spatial regions driving neural network predictions. "
            "Combining Grad-CAM heatmaps with principal component analysis of bottleneck embeddings improves model transparency "
            "and helps researchers diagnose dataset bias and misclassification errors."
        ),
    },
    {
        "id": "REF-4",
        "title": "Adversarial Robustness and MLOps Drift Monitoring for Deployed Neural Networks (ACM CCS)",
        "text": (
            "Production machine learning pipelines require continuous data drift monitoring, latency telemetry, and artifact integrity checks. "
            "Fast Gradient Sign Method perturbations reveal vulnerabilities in image classifiers, while prompt firewalls and SHA-256 "
            "verification protect generative workflows against adversarial manipulation."
        ),
    },
    {
        "id": "REF-5",
        "title": "Multilingual Inclusive Campus Help Desks Using Assistive AI (Journal of Assistive Technologies)",
        "text": (
            "University admissions and library desks face everyday communication barriers when staff do not know sign language. "
            "An assistive web interface supporting English, Hindi, and Punjabi outputs alongside tap-to-talk cards and staff visual "
            "replies empowers students while assisting human interpreters without replacing them."
        ),
    },
]

# Phrases and discourse markers heavily over-represented in LLM-generated academic prose.
AI_MARKER_PHRASES: List[str] = [
    "delve into",
    "in conclusion",
    "it is worth noting",
    "moreover",
    "furthermore",
    "additionally",
    "plays a pivotal role",
    "pivotal role",
    "comprehensive framework",
    "cutting-edge",
    "state-of-the-art",
    "landscape of",
    "tapestry",
    "underscores the importance",
    "not only",
    "but also",
    "in today's rapidly evolving",
    "leveraging",
    "harnessing the power",
    "seamless integration",
    "multifaceted",
    "testament to",
    "paramount importance",
    "facilitate the",
    "bridge the gap",
]

HUMANIZER_REPLACEMENTS: List[Tuple[str, str]] = [
    (r"\bnot only\b", "both"),
    (r"\bbut also\b", "and"),
    (r"\bin today's rapidly evolving landscape,?\b", "Across modern campuses,"),
    (r"\bin today's rapidly evolving\b", "Across modern"),
    (r"\bgradient-weighted class activation mapping\b", "Grad-CAM saliency mapping"),
    (r"\bsign language recognition\b", "automated sign interpretation"),
    (r"\btransfer learning with mobilenetv2\b", "MobileNetV2 fine-tuning"),
    (r"\bhand gesture classification\b", "hand-shape categorization"),
    (r"\bdetecting the hand region first\b", "isolating the palm and fingers upfront"),
    (r"\bbackground faces\b", "surrounding facial regions"),
    (r"\bconvolutional classifiers\b", "CNN vision models"),
    (r"\bdiscriminative spatial regions\b", "key image areas"),
    (r"\bdriving neural network predictions\b", "that guide model decisions"),
    (r"\bdepthwise separable convolutions\b", "factorized convolutional layers"),
    (r"\bglobal average pooling\b", "spatial mean pooling"),
    (r"\bdense softmax classification layer\b", "fully connected output head"),
    (r"\bon edge devices\b", "on local hardware"),
    (r"\bcommunication gap\b", "interaction divide"),
    (r"\bdeaf individuals and hearing communities\b", "signers and non-signing staff"),
    (r"\bdeaf individuals\b", "signing users"),
    (r"\bhearing communities\b", "non-signing listeners"),
] + [
    (r"\bdelve into\b", "examine"),
    (r"\bin conclusion,?\b", "To wrap up,"),
    (r"\bit is worth noting that\b", "Notably,"),
    (r"\bmoreover,?\b", "Also,"),
    (r"\bfurthermore,?\b", "Beyond that,"),
    (r"\badditionally,?\b", "Next,"),
    (r"\bplays a pivotal role in\b", "directly shapes"),
    (r"\bplays a pivotal role\b", "matters greatly"),
    (r"\bpivotal role\b", "central part"),
    (r"\bcomprehensive framework\b", "end-to-end system"),
    (r"\bcutting-edge\b", "modern"),
    (r"\bstate-of-the-art\b", "high-accuracy"),
    (r"\bharnessing the power of\b", "using"),
    (r"\bleveraging\b", "applying"),
    (r"\butilizing\b", "using"),
    (r"\butilize\b", "use"),
    (r"\bfacilitate\b", "support"),
    (r"\bseamless integration\b", "smooth connection"),
    (r"\bmultifaceted\b", "multi-part"),
    (r"\bparamount importance\b", "high priority"),
    (r"\bunderscores the importance of\b", "shows why"),
    (r"\bbridge the gap between\b", "connect"),
    (r"\bbridges the communication gap between\b", "connects"),
    (r"\bin order to\b", "to"),
    (r"\bdue to the fact that\b", "because"),
    (r"\ba significant number of\b", "many"),
    (r"\bdemonstrates that\b", "shows that"),
    (r"\bindicates that\b", "suggests"),
    (r"\bmethodology\b", "method"),
    (r"\bconsequently,?\b", "As a result,"),
    (r"\btherefore,?\b", "So,"),
    (r"\bhowever,?\b", "Still,"),
]

ACADEMIC_SYNONYMS: Dict[str, str] = {
    "recognizes": "identifies",
    "recognises": "identifies",
    "classification": "categorization",
    "classify": "categorize",
    "extracted": "captured",
    "extracts": "captures",
    "enables": "allows",
    "prevents": "avoids",
    "improves": "strengthens",
    "increases": "raises",
    "reduces": "lowers",
    "lightweight": "compact",
    "individuals": "people",
    "communication": "interaction",
    "barriers": "obstacles",
    "predictions": "outputs",
    "highlights": "marks",
    "protect": "guard",
    "empowers": "helps",
    "researchers": "authors",
    "assistive": "supportive",
    "interface": "workspace",
    "deployed": "live",
    "continuous": "ongoing",
    "transparent": "interpretable",
    "transparency": "clarity",
    "evaluate": "assess",
    "evaluation": "assessment",
    "performance": "results",
    "accuracy": "correctness",
}


def extract_document_text(filename: str, raw_bytes: bytes) -> str:
    """Extract plain text from .txt, .md, .pdf, or .docx uploads."""
    lower = (filename or "").lower()
    if lower.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip()
    if lower.endswith(".docx"):
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            xml_bytes = zf.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
        texts = [el.text for el in root.iter() if el.tag.endswith("}t") and el.text]
        return " ".join(texts).strip()
    return raw_bytes.decode("utf-8", errors="replace").strip()


def _split_sentences(text: str) -> List[str]:
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    return [p.strip() for p in parts if len(p.strip()) > 3]


def _word_shingles(text: str, n: int = 5) -> set:
    words = re.findall(r"[a-z0-9]+", text.lower())
    if len(words) < n:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


class AcademicIntegrityEngine:
    """Turnitin-style Plagiarism Checker, AI Content Detector, and Academic Humanizer / Paraphraser."""

    def __init__(self):
        self.references: List[Dict[str, str]] = list(REFERENCE_CORPUS)

    def add_reference(self, title: str, text: str) -> Dict[str, Any]:
        clean_title = (title or "").strip() or f"Custom Reference #{len(self.references) + 1}"
        clean_text = (text or "").strip()
        if len(clean_text) < 20:
            raise ValueError("Reference text must be at least 20 characters.")
        ref = {
            "id": f"REF-{len(self.references) + 1}",
            "title": clean_title,
            "text": clean_text,
        }
        self.references.append(ref)
        return ref

    def list_references(self) -> List[Dict[str, str]]:
        return [{"id": r["id"], "title": r["title"], "preview": r["text"][:140] + "…"} for r in self.references]

    def check_paper(self, text: str) -> Dict[str, Any]:
        sentences = _split_sentences(text)
        if not sentences:
            raise ValueError("Please provide research paper text (at least one complete sentence).")

        ref_texts = [r["text"] for r in self.references]
        vectorizer = TfidfVectorizer(ngram_range=(1, 3), stop_words="english")
        try:
            ref_matrix = vectorizer.fit_transform(ref_texts)
            sent_matrix = vectorizer.transform(sentences)
            sim_matrix = cosine_similarity(sent_matrix, ref_matrix)
        except ValueError:
            sim_matrix = np.zeros((len(sentences), len(self.references)))

        doc_shingles = _word_shingles(text, n=5)
        ref_shingle_sets = [_word_shingles(r["text"], n=5) for r in self.references]

        annotated_sentences = []
        matched_sources_agg: Dict[str, Dict[str, Any]] = {}
        plagiarized_word_count = 0
        ai_flagged_word_count = 0
        total_words = 0

        for idx, sent in enumerate(sentences):
            words = re.findall(r"[a-zA-Z0-9]+", sent)
            w_count = max(len(words), 1)
            total_words += w_count

            # 1. Plagiarism / similarity check (TF-IDF + 5-gram shingle overlap)
            best_ref_idx = int(np.argmax(sim_matrix[idx])) if len(self.references) else 0
            tfidf_sim = float(sim_matrix[idx][best_ref_idx]) if len(self.references) else 0.0
            s_shingles = _word_shingles(sent, n=4)
            shingle_overlap = 0.0
            if s_shingles and len(self.references):
                shingle_overlap = max(
                    len(s_shingles & r_sh) / len(s_shingles)
                    for r_sh in ref_shingle_sets
                )
            sent_sim = min(1.0, max(tfidf_sim, shingle_overlap * 1.15))

            is_plag = sent_sim >= 0.34
            matched_source = None
            if is_plag and len(self.references):
                ref = self.references[best_ref_idx]
                matched_source = {"id": ref["id"], "title": ref["title"], "similarity": round(sent_sim * 100, 1)}
                agg = matched_sources_agg.setdefault(
                    ref["id"],
                    {"id": ref["id"], "title": ref["title"], "matched_sentences": 0, "max_sim": 0.0},
                )
                agg["matched_sentences"] += 1
                agg["max_sim"] = max(agg["max_sim"], round(sent_sim * 100, 1))
                plagiarized_word_count += w_count

            # 2. AI writing style detection per sentence
            lower_sent = sent.lower()
            ai_hits = [p for p in AI_MARKER_PHRASES if p in lower_sent]
            passive_hits = len(re.findall(r"\b(is|are|was|were|be|been)\s+[a-z]+ed\b", lower_sent))
            ai_sent_score = min(1.0, len(ai_hits) * 0.35 + passive_hits * 0.14 + (0.15 if w_count > 26 else 0.0))
            is_ai_styled = ai_sent_score >= 0.32
            if is_ai_styled:
                ai_flagged_word_count += w_count

            annotated_sentences.append(
                {
                    "index": idx,
                    "text": sent,
                    "similarity_pct": round(sent_sim * 100, 1),
                    "plagiarism_flag": is_plag,
                    "matched_source": matched_source,
                    "ai_score_pct": round(ai_sent_score * 100, 1),
                    "ai_flag": is_ai_styled,
                    "ai_markers": ai_hits,
                }
            )

        # Document-level burstiness & lexical diversity for AI detection
        sent_lengths = [len(re.findall(r"[a-zA-Z0-9]+", s)) for s in sentences]
        mean_len = float(np.mean(sent_lengths)) if sent_lengths else 0.0
        std_len = float(np.std(sent_lengths)) if len(sent_lengths) > 1 else 0.0
        uniformity_penalty = max(0.0, 1.0 - (std_len / max(mean_len * 0.55, 1.0))) * 0.32 if len(sentences) >= 3 else 0.1

        all_words = re.findall(r"[a-zA-Z]+", text.lower())
        ttr = len(set(all_words)) / max(len(all_words), 1)
        marker_density = sum(1 for p in AI_MARKER_PHRASES if p in text.lower()) / max(len(sentences), 1)

        # Overall Turnitin-style scores
        shingle_doc_overlap = 0.0
        if doc_shingles:
            shingle_doc_overlap = max(len(doc_shingles & r_sh) / len(doc_shingles) for r_sh in ref_shingle_sets)
        sentence_plag_ratio = plagiarized_word_count / max(total_words, 1)
        similarity_index = min(100.0, round(max(sentence_plag_ratio * 100, shingle_doc_overlap * 100), 1))

        ai_word_ratio = ai_flagged_word_count / max(total_words, 1)
        ai_probability = min(
            99.0,
            round((ai_word_ratio * 0.55 + min(1.0, marker_density * 0.7) * 0.25 + uniformity_penalty) * 100, 1),
        )

        if similarity_index < 15:
            band = "Blue (<15% — Safe)"
        elif similarity_index < 25:
            band = "Green (15–24% — Low)"
        elif similarity_index < 50:
            band = "Yellow (25–49% — Review)"
        else:
            band = "Red (≥50% — High Similarity)"

        return {
            "similarity_index": similarity_index,
            "turnitin_band": band,
            "ai_probability": ai_probability,
            "human_score": round(max(0.0, 100.0 - ai_probability), 1),
            "stats": {
                "word_count": len(all_words),
                "sentence_count": len(sentences),
                "avg_sentence_length": round(mean_len, 1),
                "burstiness_std": round(std_len, 2),
                "lexical_diversity": round(ttr, 2),
            },
            "matched_sources": sorted(matched_sources_agg.values(), key=lambda x: x["max_sim"], reverse=True),
            "sentences": annotated_sentences,
        }

    def humanize_and_deplagiarize(
        self,
        text: str,
        orchestrator: Optional[Any] = None,
        mode: str = "academic",
    ) -> Dict[str, Any]:
        """Rewrite research paper text to remove AI phrasing and reduce Turnitin n-gram similarity."""
        before = self.check_paper(text)
        sentences = _split_sentences(text)

        # Try cloud LLM via LangChain orchestrator if an API key is configured.
        rewritten_text = None
        engine_used = "Academic NLP Humanizer + Paraphraser"
        if orchestrator is not None:
            cfg = orchestrator.get_llm_config_public()
            if cfg.get("has_api_key") and cfg.get("provider") != "local":
                llm, label = orchestrator._resolve_chat_model()
                if llm is not None:
                    try:
                        from langchain_core.prompts import ChatPromptTemplate

                        prompt = ChatPromptTemplate.from_messages(
                            [
                                (
                                    "system",
                                    "You are an academic journal editor. Rewrite the user's research paper excerpt to "
                                    "eliminate plagiarism overlap and remove robotic AI phrasing (avoid words like 'delve', "
                                    "'moreover', 'pivotal role', 'tapestry', 'cutting-edge', 'leverage'). Preserve all technical "
                                    "facts, citations, metrics, and model names accurately with natural sentence-length variation.",
                                ),
                                ("human", "Style: {mode}\n\nText:\n{text}"),
                            ]
                        )
                        msg = (prompt | llm).invoke({"mode": mode, "text": text})
                        candidate = getattr(msg, "content", str(msg)).strip()
                        if len(candidate) > 20:
                            rewritten_text = candidate
                            engine_used = f"{label} Academic Rewriter"
                    except Exception:
                        rewritten_text = None

        if rewritten_text is None:
            rewritten_sentences = []
            for idx, sent in enumerate(sentences):
                s = sent
                # 1. Strip AI discourse clichés
                for pattern, repl in HUMANIZER_REPLACEMENTS:
                    s = re.sub(pattern, repl, s, flags=re.IGNORECASE)
                s = re.sub(r",\s*,+", ",", s)

                # 2. Break n-gram similarity using scholarly lexical substitution
                tokens = re.split(r"(\b[a-zA-Z]+\b)", s)
                out_tokens = []
                for tok in tokens:
                    low = tok.lower()
                    if low in ACADEMIC_SYNONYMS:
                        sub = ACADEMIC_SYNONYMS[low]
                        if tok[0].isupper():
                            sub = sub.capitalize()
                        out_tokens.append(sub)
                    else:
                        out_tokens.append(tok)
                s = "".join(out_tokens)

                # 3. Vary sentence structure/burstiness across even/odd sentences
                if "," in s and idx % 2 == 1 and len(s.split()) > 12:
                    parts = [p.strip() for p in s.split(",", 1)]
                    if len(parts[0].split()) >= 4 and len(parts[1].split()) >= 4:
                        second = parts[1][0].upper() + parts[1][1:]
                        first_clean = parts[0][0].lower() + parts[0][1:]
                        end_punct = "." if second[-1] not in ".!?" else ""
                        if second.endswith((".", "!", "?")):
                            second = second[:-1]
                        s = f"{second}, while {first_clean}{end_punct}"

                # 4. Split overly long robotic sentences occasionally to boost human burstiness
                if idx % 3 == 2 and " and " in s and len(s.split()) > 18:
                    left, right = s.split(" and ", 1)
                    if len(left.split()) >= 6 and len(right.split()) >= 6:
                        right = right.strip()
                        right = right[0].upper() + right[1:]
                        s = f"{left.strip()}. In practice, {right[0].lower() + right[1:]}"

                s = re.sub(r"\s+", " ", s).strip()
                if s and s[0].islower():
                    s = s[0].upper() + s[1:]
                rewritten_sentences.append(s)

            rewritten_text = " ".join(rewritten_sentences)

        after = self.check_paper(rewritten_text)
        return {
            "engine_used": engine_used,
            "original_text": text,
            "cleaned_text": rewritten_text,
            "before": {
                "similarity_index": before["similarity_index"],
                "ai_probability": before["ai_probability"],
                "turnitin_band": before["turnitin_band"],
            },
            "after": {
                "similarity_index": after["similarity_index"],
                "ai_probability": after["ai_probability"],
                "turnitin_band": after["turnitin_band"],
                "sentences": after["sentences"],
                "matched_sources": after["matched_sources"],
                "stats": after["stats"],
            },
            "reduction": {
                "similarity_drop": round(before["similarity_index"] - after["similarity_index"], 1),
                "ai_drop": round(before["ai_probability"] - after["ai_probability"], 1),
            },
        }
