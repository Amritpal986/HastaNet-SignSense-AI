import re
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


CU_DRIVE_PRESETS: List[Dict[str, Any]] = [
    {
        "id": "ai_ml_intern",
        "company": "AI / ML Product Engineering Drive",
        "role": "Machine Learning & Full-Stack AI Intern",
        "min_cgpa": 7.5,
        "package_lpa": "12–18 LPA",
        "skills": [
            "python", "tensorflow", "pytorch", "scikit-learn", "nlp", "opencv",
            "flask", "langchain", "langgraph", "docker", "git", "rest api", "sql",
        ],
        "jd": (
            "Seeking B.E./B.Tech CSE/AI candidates skilled in Python, TensorFlow, PyTorch, scikit-learn, "
            "NLP, computer vision, Flask REST APIs, LangChain/LangGraph agentic workflows, Docker, Git, and SQL. "
            "Experience deploying ML models and building accessible web interfaces is a strong plus."
        ),
    },
    {
        "id": "sde_product",
        "company": "Product Tech / SDE Campus Drive",
        "role": "Software Development Engineer (SDE-1)",
        "min_cgpa": 7.0,
        "package_lpa": "10–16 LPA",
        "skills": [
            "python", "java", "c++", "data structures", "algorithms", "sql",
            "javascript", "react", "node", "git", "docker", "system design", "oop",
        ],
        "jd": (
            "Looking for strong problem solvers with solid Data Structures, Algorithms, OOP, System Design, "
            "Python/Java/C++, JavaScript/React/Node, SQL databases, Docker, and Git collaboration."
        ),
    },
    {
        "id": "tcs_digital",
        "company": "Enterprise IT / Digital Services Drive",
        "role": "Digital Systems & Cloud Engineer",
        "min_cgpa": 6.5,
        "package_lpa": "7–9 LPA",
        "skills": [
            "python", "java", "sql", "cloud", "aws", "azure", "linux",
            "git", "html", "css", "javascript", "agile", "api",
        ],
        "jd": (
            "Hiring graduates with Python or Java fundamentals, SQL querying, Linux basics, Cloud (AWS/Azure), "
            "HTML/CSS/JavaScript web skills, REST APIs, Git, and strong communication in Agile teams."
        ),
    },
    {
        "id": "data_analyst",
        "company": "Analytics & Consulting Campus Drive",
        "role": "Associate Data & Business Analyst",
        "min_cgpa": 6.5,
        "package_lpa": "6.5–10 LPA",
        "skills": [
            "python", "sql", "excel", "power bi", "tableau", "pandas",
            "numpy", "statistics", "scikit-learn", "communication", "dashboard",
        ],
        "jd": (
            "Seeking analytical thinkers proficient in SQL, Python (Pandas, NumPy, scikit-learn), Excel, "
            "Power BI or Tableau dashboards, statistics, and clear stakeholder communication."
        ),
    },
]

PLACEMENT_DESK_CARDS: List[Dict[str, str]] = [
    {"id": "dcpd_desk", "icon": "🏢", "en": "DCPD Placement Cell", "hi": "प्लेसमेंट सेल (DCPD)", "pa": "ਪਲੇਸਮੈਂਟ ਸੈੱਲ (DCPD)"},
    {"id": "drive_venue", "icon": "📍", "en": "Where is today's drive venue?", "hi": "आज के प्लेसमेंट ड्राइव का स्थान कहाँ है?", "pa": "ਅੱਜ ਦੀ ਪਲੇਸਮੈਂਟ ਡਰਾਈਵ ਕਿੱਥੇ ਹੈ?"},
    {"id": "resume_check", "icon": "📄", "en": "Resume & ATS Verification", "hi": "रिज्यूमे और ATS सत्यापन", "pa": "ਰਿਜ਼ਿਊਮੇ ਅਤੇ ATS ਜਾਂਚ"},
    {"id": "interview_slot", "icon": "🎙️", "en": "My interview slot timing", "hi": "मेरा इंटरव्यू स्लॉट समय", "pa": "ਮੇਰਾ ਇੰਟਰਵਿਊ ਸਲਾਟ ਸਮਾਂ"},
    {"id": "noc_letter", "icon": "📑", "en": "Internship NOC / Bonafide", "hi": "इंटर्नशिप NOC / बोनाफाइड", "pa": "ਇੰਟਰਨਸ਼ਿਪ NOC / ਬੋਨਾਫਾਈਡ"},
    {"id": "offer_query", "icon": "🎉", "en": "Offer Letter / Joining Query", "hi": "ऑफर लेटर / जॉइनिंग पूछताछ", "pa": "ਆਫਰ ਲੈਟਰ / ਜੁਆਇਨਿੰਗ ਪੁੱਛਗਿੱਛ"},
]

MOCK_INTERVIEW_BANK: List[Dict[str, Any]] = [
    {
        "id": "intro_sign",
        "category": "HR / Icebreaker",
        "question": "Introduce yourself and tell us about your flagship AI project.",
        "keywords": ["project", "hastanet", "sign", "ai", "python", "team", "chandigarh"],
        "tip": "Mention problem, tech stack (MediaPipe/TensorFlow/PyTorch/Random Forest), and real campus impact.",
        "sample_answer": "I am a final-year engineering student at Chandigarh University, Mohali. I built HastaNet, an accessible AI help-desk and sign-language platform using MediaPipe, Random Forest, TensorFlow, and PyTorch to bridge campus communication barriers.",
    },
    {
        "id": "ml_tradeoff",
        "category": "Technical (AI/ML)",
        "question": "Why did you combine MediaPipe hand landmarks with Random Forest and CNNs?",
        "keywords": ["hand", "face", "mediapipe", "landmark", "random forest", "cnn", "accuracy", "crop"],
        "tip": "Explain that raw frame CNNs can overfit to faces/backgrounds; MediaPipe isolates 21 hand points first.",
        "sample_answer": "Full-frame CNNs often look at faces or backgrounds. By using MediaPipe to extract 21 hand landmarks first and pairing a fast Random Forest classifier with cropped MobileNetV2/PyTorch CNNs, we improve accuracy and explainability.",
    },
    {
        "id": "mlops_cyber",
        "category": "Engineering & MLOps",
        "question": "How do you monitor drift and secure AI models in production?",
        "keywords": ["drift", "latency", "sha", "hash", "firewall", "fgsm", "adversarial", "docker"],
        "tip": "Highlight p50/p95 latency, RGB input drift, SHA-256 artifact checks, and prompt/FGSM guards.",
        "sample_answer": "We track p50/p95 latency and RGB statistical drift against the training baseline, verify model artifacts via SHA-256 checksums, guard LLM endpoints with a prompt firewall, and stress-test vision models using PyTorch FGSM perturbations.",
    },
]

COMMON_TECH_SKILLS = [
    "python", "java", "c++", "javascript", "typescript", "react", "node", "flask", "django",
    "tensorflow", "pytorch", "keras", "scikit-learn", "opencv", "mediapipe", "nlp", "nlu",
    "langchain", "langgraph", "genai", "n8n", "sql", "mongodb", "docker", "kubernetes",
    "aws", "azure", "gcp", "git", "linux", "pandas", "numpy", "power bi", "tableau",
    "excel", "data structures", "algorithms", "system design", "oop", "rest api", "mlops",
]


class PlacementEngine:
    """Chandigarh University Mohali Placement & Inclusive Career Cell Engine."""

    def get_config(self) -> Dict[str, Any]:
        return {
            "drives": CU_DRIVE_PRESETS,
            "placement_cards": PLACEMENT_DESK_CARDS,
            "mock_questions": MOCK_INTERVIEW_BANK,
        }

    def analyze_resume(
        self,
        resume_text: str,
        jd_text: str,
        cgpa: float = 7.5,
        backlogs: int = 0,
        min_cgpa: float = 6.5,
        target_skills: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        clean_res = (resume_text or "").strip()
        clean_jd = (jd_text or "").strip()
        if len(clean_res) < 20 or len(clean_jd) < 20:
            raise ValueError("Provide both resume text and job description (at least 20 characters each).")

        # 1. TF-IDF semantic similarity
        vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        mat = vec.fit_transform([clean_res, clean_jd])
        tfidf_sim = float(cosine_similarity(mat[0:1], mat[1:2])[0][0])

        # 2. Skill extraction & gap check
        res_low = clean_res.lower()
        jd_low = clean_jd.lower()
        jd_skills = list(target_skills or [])
        if not jd_skills:
            jd_skills = [s for s in COMMON_TECH_SKILLS if re.search(r"\b" + re.escape(s) + r"\b", jd_low)]
        if not jd_skills:
            jd_skills = ["python", "sql", "git", "communication"]

        matched = [s for s in jd_skills if re.search(r"\b" + re.escape(s) + r"\b", res_low)]
        missing = [s for s in jd_skills if s not in matched]
        skill_ratio = len(matched) / max(len(jd_skills), 1)

        # Quantified achievements check (numbers, %, x, LPA, ms)
        metrics_hits = len(re.findall(r"\b\d+(?:\.\d+)?%|\b\d+\s*(?:ms|s|projects|users|k|m)\b", res_low))
        impact_bonus = min(0.12, metrics_hits * 0.03)

        ats_score = min(99.0, round((skill_ratio * 0.62 + tfidf_sim * 0.30 + impact_bonus) * 100, 1))
        eligible = (float(cgpa) >= float(min_cgpa)) and (int(backlogs) == 0)

        # Actionable bullet suggestions
        suggestions = []
        if missing:
            suggestions.append(f"Add verified projects or coursework covering: {', '.join(missing[:5])}.")
        if metrics_hits < 2:
            suggestions.append("Quantify resume bullets with measurable numbers (e.g., '99.4% accuracy', '2.3s latency', '133+ samples').")
        if ats_score >= 75 and eligible:
            suggestions.append("Strong fit for CU campus shortlisting! Practice 1–2 STAR project stories below.")
        elif not eligible:
            suggestions.append(f"Check CU drive criteria: requires CGPA ≥ {min_cgpa} and 0 active backlogs.")

        # Rewrite top weak lines into STAR-style impact bullets
        star_bullets = []
        for s in matched[:3]:
            star_bullets.append(
                f"Engineered production-ready {s.upper()} modules in HastaNet AI, improving campus accessibility and achieving >95% validation accuracy."
            )

        return {
            "ats_score": ats_score,
            "tfidf_similarity_pct": round(tfidf_sim * 100, 1),
            "eligible": eligible,
            "cgpa": float(cgpa),
            "min_cgpa": float(min_cgpa),
            "backlogs": int(backlogs),
            "matched_skills": matched,
            "missing_skills": missing,
            "suggestions": suggestions,
            "star_bullets": star_bullets,
        }

    def evaluate_mock_answer(self, question_id: str, answer_text: str) -> Dict[str, Any]:
        q = next((item for item in MOCK_INTERVIEW_BANK if item["id"] == question_id), MOCK_INTERVIEW_BANK[0])
        ans = (answer_text or "").strip()
        if not ans:
            raise ValueError("Please provide an answer (via typing, speech, or sign tokens).")

        ans_low = ans.lower()
        hits = [kw for kw in q["keywords"] if kw in ans_low]
        word_cnt = len(ans.split())
        kw_score = len(hits) / max(len(q["keywords"]), 1)
        depth_score = min(1.0, word_cnt / 25.0)
        total = round((kw_score * 0.6 + depth_score * 0.4) * 100, 1)

        if total >= 75:
            verdict = "Interview Ready"
        elif total >= 45:
            verdict = "Good Start — Expand Detail"
        else:
            verdict = "Needs Structure (Use STAR)"

        return {
            "question": q["question"],
            "score": total,
            "verdict": verdict,
            "matched_keywords": hits,
            "missing_keywords": [kw for kw in q["keywords"] if kw not in hits],
            "tip": q["tip"],
            "sample_answer": q["sample_answer"],
        }

    def batch_shortlist(self, candidates: List[Dict[str, Any]], jd_text: str, min_cgpa: float = 6.5) -> Dict[str, Any]:
        """Rank multiple student profiles for CU Placement Staff (DCPD coordinators)."""
        ranked = []
        for idx, cand in enumerate(candidates):
            name = str(cand.get("name") or f"Student #{idx + 1}")
            uid = str(cand.get("uid") or f"22BCS{1000 + idx}")
            cgpa = float(cand.get("cgpa", 7.0))
            backlogs = int(cand.get("backlogs", 0))
            res_text = str(cand.get("resume") or "")
            if len(res_text.strip()) < 20:
                continue
            res = self.analyze_resume(res_text, jd_text, cgpa=cgpa, backlogs=backlogs, min_cgpa=min_cgpa)
            ranked.append(
                {
                    "name": name,
                    "uid": uid,
                    "cgpa": cgpa,
                    "backlogs": backlogs,
                    "eligible": res["eligible"],
                    "ats_score": res["ats_score"],
                    "matched_count": len(res["matched_skills"]),
                    "missing_skills": res["missing_skills"][:4],
                    "status": "Shortlisted" if (res["eligible"] and res["ats_score"] >= 60) else "Review",
                }
            )
        ranked.sort(key=lambda r: (r["eligible"], r["ats_score"]), reverse=True)
        return {
            "total_evaluated": len(ranked),
            "shortlisted_count": sum(1 for r in ranked if r["status"] == "Shortlisted"),
            "candidates": ranked,
        }
