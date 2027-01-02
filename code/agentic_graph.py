import json
import os
import re
import threading
import time
from typing import Any, Dict, List, Optional, TypedDict

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from ml_engine import SignLanguageEngine, _format_sign_sequence
from n8n_bridge import N8NBridge


TRANSLATION_DICT: Dict[str, Dict[str, str]] = {
    "Spanish": {
        "hello": "hola",
        "world": "mundo",
        "how": "cómo",
        "are": "estás",
        "you": "tú",
        "hello! how are you?": "¡Hola! ¿Cómo estás?",
        "hello, world!": "¡Hola, mundo!",
        "how are you?": "¿Cómo estás?",
    },
    "French": {
        "hello": "bonjour",
        "world": "monde",
        "how": "comment",
        "are": "allez",
        "you": "vous",
        "hello! how are you?": "Bonjour ! Comment allez-vous ?",
        "hello, world!": "Bonjour le monde !",
        "how are you?": "Comment allez-vous ?",
    },
    "Hindi": {
        "hello": "नमस्ते",
        "world": "दुनिया",
        "how": "कैसे",
        "are": "हैं",
        "you": "आप",
        "hello! how are you?": "नमस्ते! आप कैसे हैं?",
        "hello, world!": "नमस्ते दुनिया!",
        "how are you?": "आप कैसे हैं?",
    },
    "Punjabi": {
        "hello": "ਸਤ ਸ੍ਰੀ ਅਕਾਲ",
        "world": "ਦੁਨੀਆ",
        "how": "ਕਿਵੇਂ",
        "are": "ਹੋ",
        "you": "ਤੁਸੀਂ",
        "hello! how are you?": "ਸਤ ਸ੍ਰੀ ਅਕਾਲ! ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ?",
        "hello, world!": "ਸਤ ਸ੍ਰੀ ਅਕਾਲ ਦੁਨੀਆ!",
        "how are you?": "ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ?",
    },
}


class AgentState(TypedDict):
    session_id: str
    tokens: List[str]
    latest_label: str
    confidence: float
    uncertainty: float
    margin: float
    threshold: float
    tone: str
    target_language: str
    auto_trigger_n8n: bool
    user_prompt: str
    needs_disambiguation: bool
    disambiguation_advice: str
    intent: str
    polished_text: str
    translation: str
    ai_reply: str
    next_suggestions: List[Dict[str, Any]]
    reverse_sign_plan: List[Dict[str, Any]]
    n8n_result: Optional[Dict[str, Any]]
    provider_used: str
    trace: List[Dict[str, Any]]


class SignSenseAgenticOrchestrator:
    """LangGraph + LangChain multi-agent orchestrator with Generative AI and n8n tool dispatch."""

    def __init__(self, engine: SignLanguageEngine, n8n_bridge: N8NBridge):
        self.engine = engine
        self.n8n = n8n_bridge
        self._lock = threading.RLock()
        self.llm_config: Dict[str, Any] = {
            "provider": "auto",  # auto | local | gemini | openai
            "model": "",
            "api_key": os.environ.get("GOOGLE_API_KEY") or os.environ.get("OPENAI_API_KEY") or "",
        }
        self._checkpointer = MemorySaver()
        self.tools = self._build_tools()
        self.graph = self._build_graph()

    def get_llm_config_public(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "provider": self.llm_config["provider"],
                "model": self.llm_config["model"],
                "has_api_key": bool(self.llm_config["api_key"]),
            }

    def update_llm_config(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            if provider in {"auto", "local", "gemini", "openai"}:
                self.llm_config["provider"] = provider
            if model is not None:
                self.llm_config["model"] = model.strip()
            if api_key is not None:
                self.llm_config["api_key"] = api_key.strip()
            return self.get_llm_config_public()

    def _build_tools(self) -> List[Any]:
        engine = self.engine
        n8n = self.n8n

        @tool
        def get_sign_vocabulary() -> str:
            """Return the active sign language vocabulary and MobileNetV2 model stats."""
            info = engine.get_model_info()
            return json.dumps(
                {
                    "classes": info["classes"],
                    "backbone": info["backbone"],
                    "img_size": info["img_size"],
                }
            )

        @tool
        def trigger_n8n_sign_workflow(polished_text: str, intent: str, confidence: float) -> str:
            """Dispatch a structured sign-language event to the configured n8n automation webhook."""
            res = n8n.dispatch(
                {
                    "polished_text": polished_text,
                    "intent": intent,
                    "confidence": confidence,
                }
            )
            return json.dumps({"status_code": res["status_code"], "mode": res["mode"]})

        return [get_sign_vocabulary, trigger_n8n_sign_workflow]

    def _resolve_chat_model(self):
        with self._lock:
            provider = self.llm_config["provider"]
            model_name = self.llm_config["model"]
            api_key = self.llm_config["api_key"]

        if provider == "local" or (provider == "auto" and not api_key):
            return None, "LangChain Local Smart Engine"

        if provider == "gemini" or (provider == "auto" and api_key.startswith("AIza")):
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI

                chosen = model_name or "gemini-2.0-flash"
                llm = ChatGoogleGenerativeAI(model=chosen, google_api_key=api_key, temperature=0.4)
                return llm, f"Gemini ({chosen})"
            except Exception:
                return None, "LangChain Local Smart Engine (Gemini fallback)"

        if provider == "openai" or (provider == "auto" and api_key):
            try:
                from langchain_openai import ChatOpenAI

                chosen = model_name or "gpt-4o-mini"
                llm = ChatOpenAI(model=chosen, api_key=api_key, temperature=0.4)
                return llm, f"OpenAI ({chosen})"
            except Exception:
                return None, "LangChain Local Smart Engine (OpenAI fallback)"

        return None, "LangChain Local Smart Engine"

    def _local_genai_generate(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Deterministic LangChain-compatible generative engine for zero-config operation."""
        tokens = [t.strip().lower() for t in payload.get("tokens", []) if t.strip()]
        tone = payload.get("tone", "Conversational")
        target_lang = payload.get("target_language", "None")
        user_prompt = (payload.get("user_prompt") or "").strip()
        classes = self.engine.get_classes()

        base_phrase = _format_sign_sequence(tokens) if tokens else ""
        if user_prompt and not tokens:
            base_phrase = user_prompt

        lower_phrase = base_phrase.lower()
        if any(w in tokens for w in ("how", "are")) and "?" in base_phrase:
            intent = "Question"
        elif "hello" in tokens:
            intent = "Greeting"
        elif any(w in lower_phrase for w in ("help", "urgent", "emergency")):
            intent = "Emergency/Help"
        elif user_prompt:
            intent = "Interactive Query"
        else:
            intent = "Statement"

        # Tone adaptation
        polished = base_phrase or "Ready to interpret your signs."
        if tokens:
            if tone == "Professional":
                if lower_phrase == "hello! how are you?":
                    polished = "Good day. How are you doing today?"
                elif lower_phrase == "hello, world!":
                    polished = "Greetings everyone."
                elif lower_phrase == "how are you?":
                    polished = "How are you doing today?"
                else:
                    polished = f"Message: {base_phrase}"
            elif tone == "Empathetic":
                if "how" in tokens and "are" in tokens:
                    polished = "Hi there — how are you feeling today?"
                else:
                    polished = f"Warmly sharing: {base_phrase}"
            elif tone == "Concise":
                polished = " ".join(dict.fromkeys(tokens)).capitalize()

        # Translation
        translation = ""
        if target_lang and target_lang != "None":
            lang_map = TRANSLATION_DICT.get(target_lang, {})
            if lower_phrase in lang_map:
                translation = lang_map[lower_phrase]
            elif tokens:
                mapped = [lang_map.get(tok, tok) for tok in tokens]
                translation = " ".join(mapped).capitalize()

        # Conversational AI reply
        if user_prompt:
            ai_reply = (
                f"I analyzed your request ('{user_prompt}') against the active vocabulary "
                f"({', '.join(classes)}). You can sign back using the guided sign breakdown below."
            )
        elif "hello" in tokens and "how" in tokens and "you" in tokens:
            ai_reply = "Hello! I'm doing great and ready to assist you. What would you like to communicate next?"
        elif "hello" in tokens and "world" in tokens:
            ai_reply = "Hello, world! Welcome to SignSense AI Studio — your signs are translated in real time."
        elif "hello" in tokens:
            ai_reply = "Hi there! Try signing 'how', 'are', 'you' next to form a full greeting."
        elif "how" in tokens and "are" in tokens:
            ai_reply = "I'm running smoothly! Sign 'you' to complete the question, or trigger an n8n workflow."
        elif tokens:
            ai_reply = f"Understood '{polished}'. You can continue signing, translate it, or send it to n8n."
        else:
            ai_reply = f"Waiting for sign input. Available vocabulary: {', '.join(classes)}."

        return {
            "intent": intent,
            "polished_text": polished,
            "translation": translation,
            "ai_reply": ai_reply,
        }

    def _run_langchain_genai(self, state: AgentState) -> Dict[str, Any]:
        llm, provider_label = self._resolve_chat_model()
        tokens = state.get("tokens", [])
        tone = state.get("tone", "Conversational")
        target_language = state.get("target_language", "None")
        user_prompt = state.get("user_prompt", "")
        classes = self.engine.get_classes()

        if llm is None:
            chain = RunnableLambda(self._local_genai_generate)
            result = chain.invoke(
                {
                    "tokens": tokens,
                    "tone": tone,
                    "target_language": target_language,
                    "user_prompt": user_prompt,
                }
            )
            return {**result, "provider_used": provider_label}

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are SignSense AI, an accessible sign-language interpreter and assistant. "
                    "Active sign vocabulary: {classes}. Respond ONLY as valid JSON with keys: "
                    "intent, polished_text, translation, ai_reply.",
                ),
                (
                    "human",
                    "Sign tokens: {tokens}\nUser prompt: {user_prompt}\nTone: {tone}\n"
                    "Target translation language (empty if None): {target_language}",
                ),
            ]
        )
        chain = prompt | llm | JsonOutputParser()
        try:
            result = chain.invoke(
                {
                    "classes": ", ".join(classes),
                    "tokens": " ".join(tokens) if tokens else "(none)",
                    "user_prompt": user_prompt or "(none)",
                    "tone": tone,
                    "target_language": "" if target_language == "None" else target_language,
                }
            )
            return {
                "intent": str(result.get("intent", "Statement")),
                "polished_text": str(result.get("polished_text", "")),
                "translation": str(result.get("translation", "")),
                "ai_reply": str(result.get("ai_reply", "")),
                "provider_used": provider_label,
            }
        except Exception:
            fallback = self._local_genai_generate(
                {
                    "tokens": tokens,
                    "tone": tone,
                    "target_language": target_language,
                    "user_prompt": user_prompt,
                }
            )
            return {**fallback, "provider_used": f"{provider_label} -> Local Fallback"}

    def reverse_text_to_signs(self, text: str) -> List[Dict[str, Any]]:
        """Map an English sentence onto known sign classes with dataset preview images."""
        words = re.findall(r"[a-zA-Z]+", text.lower())
        stats = self.engine.get_dataset_stats()
        preview_map = {c["label"]: c["preview_url"] for c in stats["classes"]}
        known = set(self.engine.get_classes())
        plan = []
        for w in words[:12]:
            plan.append(
                {
                    "word": w,
                    "supported": w in known,
                    "preview_url": preview_map.get(w),
                }
            )
        return plan

    def _build_graph(self):
        def perception_analyzer(state: AgentState) -> Dict[str, Any]:
            t0 = time.perf_counter()
            conf = float(state.get("confidence", 1.0))
            thresh = float(state.get("threshold", 0.6))
            uncertainty = float(state.get("uncertainty", 0.0))
            needs_disambig = bool(state.get("latest_label")) and (conf < thresh or uncertainty > 0.65)
            trace = list(state.get("trace", []))
            trace.append(
                {
                    "node": "perception_analyzer",
                    "status": "warning" if needs_disambig else "ok",
                    "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "summary": (
                        f"Confidence {conf*100:.1f}% < gate {thresh*100:.0f}% — routing to Disambiguation Agent"
                        if needs_disambig
                        else f"Verified {len(state.get('tokens', []))} token(s) above gate"
                    ),
                }
            )
            return {"needs_disambiguation": needs_disambig, "trace": trace}

        def route_by_confidence(state: AgentState) -> str:
            return "disambiguate" if state.get("needs_disambiguation") else "proceed"

        def disambiguation_agent(state: AgentState) -> Dict[str, Any]:
            t0 = time.perf_counter()
            lbl = state.get("latest_label", "")
            conf = float(state.get("confidence", 0.0))
            advice = (
                f"Low certainty on '{lbl}' ({conf*100:.1f}%). Center your hand inside the 224×224 ROI box "
                "or enable 4× Test-Time Augmentation for multi-view consensus."
            )
            trace = list(state.get("trace", []))
            trace.append(
                {
                    "node": "disambiguation_agent",
                    "status": "ok",
                    "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "summary": advice,
                }
            )
            return {"disambiguation_advice": advice, "trace": trace}

        def semantic_genai_agent(state: AgentState) -> Dict[str, Any]:
            t0 = time.perf_counter()
            nlp = self.engine.nlp_assist(state.get("tokens", []))
            gen = self._run_langchain_genai(state)
            reply_plan = self.reverse_text_to_signs(
                state.get("user_prompt") or gen["ai_reply"] or gen["polished_text"]
            )
            trace = list(state.get("trace", []))
            trace.append(
                {
                    "node": "semantic_genai_agent",
                    "status": "ok",
                    "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "summary": f"{gen['provider_used']} · Intent: {gen['intent']}",
                }
            )
            return {
                "intent": gen["intent"],
                "polished_text": gen["polished_text"],
                "translation": gen["translation"],
                "ai_reply": gen["ai_reply"],
                "provider_used": gen["provider_used"],
                "next_suggestions": nlp["next_suggestions"],
                "reverse_sign_plan": reply_plan,
                "trace": trace,
            }

        def route_n8n_action(state: AgentState) -> str:
            should_run = bool(state.get("auto_trigger_n8n")) or (
                state.get("intent") == "Emergency/Help" and self.n8n.get_config()["auto_dispatch"]
            )
            return "dispatch_n8n" if should_run else "done"

        def n8n_dispatcher_node(state: AgentState) -> Dict[str, Any]:
            t0 = time.perf_counter()
            result = self.n8n.dispatch(
                {
                    "tokens": state.get("tokens", []),
                    "polished_text": state.get("polished_text", ""),
                    "translation": state.get("translation", ""),
                    "intent": state.get("intent", "Statement"),
                    "tone": state.get("tone", "Conversational"),
                    "confidence": float(state.get("confidence", 1.0)),
                }
            )
            trace = list(state.get("trace", []))
            trace.append(
                {
                    "node": "n8n_dispatcher",
                    "status": "ok" if result["status_code"] in (200, 201, 202) else "warning",
                    "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "summary": f"n8n ({result['mode']}) HTTP {result['status_code']}",
                }
            )
            return {"n8n_result": result, "trace": trace}

        builder = StateGraph(AgentState)
        builder.add_node("perception_analyzer", perception_analyzer)
        builder.add_node("disambiguation_agent", disambiguation_agent)
        builder.add_node("semantic_genai_agent", semantic_genai_agent)
        builder.add_node("n8n_dispatcher", n8n_dispatcher_node)

        builder.add_edge(START, "perception_analyzer")
        builder.add_conditional_edges(
            "perception_analyzer",
            route_by_confidence,
            {
                "disambiguate": "disambiguation_agent",
                "proceed": "semantic_genai_agent",
            },
        )
        builder.add_edge("disambiguation_agent", "semantic_genai_agent")
        builder.add_conditional_edges(
            "semantic_genai_agent",
            route_n8n_action,
            {
                "dispatch_n8n": "n8n_dispatcher",
                "done": END,
            },
        )
        builder.add_edge("n8n_dispatcher", END)

        return builder.compile(checkpointer=self._checkpointer)

    def run(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        session_id = str(payload.get("session_id") or "default")
        initial_state: AgentState = {
            "session_id": session_id,
            "tokens": list(payload.get("tokens") or []),
            "latest_label": str(payload.get("latest_label") or ""),
            "confidence": float(payload.get("confidence", 1.0)),
            "uncertainty": float(payload.get("uncertainty", 0.0)),
            "margin": float(payload.get("margin", 1.0)),
            "threshold": float(payload.get("threshold", 0.6)),
            "tone": str(payload.get("tone") or "Conversational"),
            "target_language": str(payload.get("target_language") or "None"),
            "auto_trigger_n8n": bool(payload.get("auto_trigger_n8n", False)),
            "user_prompt": str(payload.get("user_prompt") or ""),
            "needs_disambiguation": False,
            "disambiguation_advice": "",
            "intent": "Statement",
            "polished_text": "",
            "translation": "",
            "ai_reply": "",
            "next_suggestions": [],
            "reverse_sign_plan": [],
            "n8n_result": None,
            "provider_used": "",
            "trace": [],
        }
        final_state = self.graph.invoke(
            initial_state,
            config={"configurable": {"thread_id": session_id}},
        )
        return {
            "intent": final_state["intent"],
            "polished_text": final_state["polished_text"],
            "translation": final_state["translation"],
            "ai_reply": final_state["ai_reply"],
            "provider_used": final_state["provider_used"],
            "needs_disambiguation": final_state["needs_disambiguation"],
            "disambiguation_advice": final_state["disambiguation_advice"],
            "next_suggestions": final_state["next_suggestions"],
            "reverse_sign_plan": final_state["reverse_sign_plan"],
            "n8n_result": final_state["n8n_result"],
            "trace": final_state["trace"],
            "graph_topology": {
                "nodes": [
                    "START",
                    "perception_analyzer",
                    "disambiguation_agent",
                    "semantic_genai_agent",
                    "n8n_dispatcher",
                    "END",
                ],
                "tools": [t.name for t in self.tools],
            },
        }

