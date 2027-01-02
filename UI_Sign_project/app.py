import base64
import io
import os
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request, send_from_directory
from PIL import Image

from academic_engine import AcademicIntegrityEngine, extract_document_text
from agentic_graph import SignSenseAgenticOrchestrator
from cyber_engine import CyberSecurityEngine
from hastanet_engine import HastaNetEngine
from ml_engine import SignLanguageEngine, VALID_IMAGE_EXTS
from mlops_engine import MLOpsEngine
from n8n_bridge import N8NBridge
from nlu_engine import NLUEngine
from overleaf_engine import OverleafEngine
from placement_engine import PlacementEngine
from pytorch_engine import PyTorchSignEngine

BASE_DIR = Path(__file__).resolve().parent
PRO1_DIR = BASE_DIR.parent / "pro1"
DATASET_DIR = PRO1_DIR / "dataset"
OVERLEAF_DIR = BASE_DIR.parent / "overleaf"
WORKFLOW_PATH = BASE_DIR / "n8n_workflows" / "signsense_n8n_workflow.json"

app = Flask(__name__)

# Core AI / ML / DL / Agentic / MLOps / Security / Academic / HastaNet engines
engine = SignLanguageEngine(base_dir=BASE_DIR, dataset_dir=DATASET_DIR)
pytorch_engine = PyTorchSignEngine(base_dir=BASE_DIR, dataset_dir=DATASET_DIR)
hastanet_engine = HastaNetEngine(base_dir=BASE_DIR, dataset_dir=DATASET_DIR)
nlu_engine = NLUEngine()
academic_engine = AcademicIntegrityEngine()
placement_engine = PlacementEngine()
overleaf_engine = OverleafEngine(overleaf_dir=OVERLEAF_DIR, project_code_dir=BASE_DIR)
mlops_engine = MLOpsEngine(base_dir=BASE_DIR, dataset_dir=DATASET_DIR)
cyber_engine = CyberSecurityEngine(base_dir=BASE_DIR)
n8n_bridge = N8NBridge(workflow_path=WORKFLOW_PATH)
orchestrator = SignSenseAgenticOrchestrator(engine=engine, n8n_bridge=n8n_bridge)


def decode_request_image() -> Image.Image:
    """Extract a PIL Image from multipart upload or JSON base64 payload."""
    if "image" in request.files:
        file_storage = request.files["image"]
        if not file_storage.filename:
            raise ValueError("Empty file upload.")
        return Image.open(file_storage.stream)

    payload = request.get_json(silent=True) or {}
    data_url = payload.get("image")
    if not data_url or not isinstance(data_url, str):
        raise ValueError("No image provided.")

    if "," in data_url:
        _, b64_data = data_url.split(",", 1)
    else:
        b64_data = data_url

    raw_bytes = base64.b64decode(b64_data)
    return Image.open(io.BytesIO(raw_bytes))


def _bool_flag(name: str, default: bool = False) -> bool:
    if name in request.form:
        return request.form[name].lower() in {"1", "true", "yes"}
    if name in request.args:
        return request.args[name].lower() in {"1", "true", "yes"}
    payload = request.get_json(silent=True) or {}
    if name in payload:
        return bool(payload[name])
    return default


@app.route("/")
def index():
    return render_template("index.html", classes=engine.get_classes())


@app.route("/health")
def health():
    return jsonify(
        {
            "status": "ok",
            "img_size": engine.img_size,
            "classes": engine.get_classes(),
            "frameworks": ["TensorFlow", "PyTorch", "LangGraph", "LangChain", "n8n", "scikit-learn"],
            "pytorch": pytorch_engine.get_info(),
        }
    )


@app.route("/model/info")
def model_info():
    tf_info = engine.get_model_info()
    pt_info = pytorch_engine.get_info()
    return jsonify({**tf_info, "pytorch": pt_info})


@app.route("/samples")
def list_samples():
    samples = []
    test_dir = PRO1_DIR / "test_dataset"
    if test_dir.is_dir():
        for entry in sorted(test_dir.iterdir()):
            if entry.suffix.lower() in VALID_IMAGE_EXTS:
                samples.append(
                    {
                        "name": entry.name,
                        "group": "test_dataset",
                        "url": f"/sample_image/test_dataset/{entry.name}",
                    }
                )

    if DATASET_DIR.is_dir():
        for cls_dir in sorted(DATASET_DIR.iterdir()):
            if not cls_dir.is_dir():
                continue
            first_img = next(
                (p for p in sorted(cls_dir.iterdir()) if p.suffix.lower() in VALID_IMAGE_EXTS),
                None,
            )
            if first_img:
                samples.append(
                    {
                        "name": f"{cls_dir.name} ({first_img.name})",
                        "group": "dataset",
                        "url": f"/sample_image/dataset/{cls_dir.name}/{first_img.name}",
                    }
                )

    return jsonify({"samples": samples})


@app.route("/sample_image/<path:subpath>")
def serve_sample_image(subpath: str):
    if not PRO1_DIR.is_dir():
        return jsonify({"error": "Sample directory not found"}), 404
    return send_from_directory(str(PRO1_DIR), subpath)


@app.route("/predict", methods=["POST"])
def predict():
    rate = cyber_engine.check_rate_limit()
    if not rate["allowed"]:
        return jsonify({"error": "Rate limit exceeded by AI Security Guard."}), 429

    try:
        pil_img = decode_request_image()
    except Exception as exc:
        return jsonify({"error": f"Invalid image input: {exc}"}), 400

    use_tta = _bool_flag("tta", False)
    include_gradcam = _bool_flag("gradcam", False)
    include_neighbors = _bool_flag("neighbors", False)
    use_ensemble = _bool_flag("ensemble", True)

    result = engine.predict(pil_img, use_tta=use_tta, include_gradcam=include_gradcam)
    result["security"] = cyber_engine.inspect_image_security(pil_img)
    result["drift"] = mlops_engine.compute_input_drift(pil_img)

    # Dual-Framework PyTorch + TensorFlow Ensemble comparison
    if use_ensemble:
        try:
            pt_res = pytorch_engine.predict(pil_img)
            pt_map = {s["label"]: s["confidence"] for s in pt_res["scores"]}
            tf_map = {s["label"]: s["confidence"] for s in result["scores"]}
            blended = []
            for lbl in tf_map:
                # Weight TF MobileNetV2 (0.72) + PyTorch SignTinyResCNN (0.28)
                score = 0.72 * tf_map[lbl] + 0.28 * pt_map.get(lbl, 0.0)
                blended.append({"label": lbl, "confidence": float(score)})
            blended.sort(key=lambda s: s["confidence"], reverse=True)
            rf_res = hastanet_engine.predict_image_rf(pil_img)
            result["dual_framework"] = {
                "tf_label": result["label"],
                "tf_confidence": result["confidence"],
                "pt_label": pt_res["label"],
                "pt_confidence": pt_res["confidence"],
                "pt_latency_ms": pt_res["latency_ms"],
                "rf_label": rf_res["label"] if rf_res else None,
                "rf_confidence": rf_res["confidence"] if rf_res else None,
                "agreement": result["label"] == pt_res["label"],
                "ensemble_label": blended[0]["label"],
                "ensemble_confidence": blended[0]["confidence"],
                "ensemble_scores": blended,
            }
        except Exception as exc:
            result["dual_framework"] = {"error": str(exc)}

    mlops_engine.record_inference(
        label=result["label"],
        confidence=result["confidence"],
        latency_ms=result["latency_ms"],
    )

    if include_neighbors:
        try:
            nn = engine.find_nearest_neighbors(pil_img, top_k=3)
            result["nearest_neighbors"] = nn["neighbors"]
            result["query_2d"] = nn["query_2d"]
        except Exception:
            result["nearest_neighbors"] = []

    return jsonify(result)


@app.route("/embeddings")
def embeddings():
    try:
        return jsonify(engine.get_embedding_projection())
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/nlp/assist", methods=["POST"])
def nlp_assist():
    payload = request.get_json(silent=True) or {}
    tokens = payload.get("tokens") or []
    if not isinstance(tokens, list):
        return jsonify({"error": "tokens must be a list"}), 400
    base = engine.nlp_assist(tokens)
    base["nlu"] = nlu_engine.analyze(tokens)
    return jsonify(base)


@app.route("/nlu/analyze", methods=["POST"])
def nlu_analyze():
    payload = request.get_json(silent=True) or {}
    text = payload.get("text") if "text" in payload else payload.get("tokens", [])
    return jsonify(nlu_engine.analyze(text))


@app.route("/agent/run", methods=["POST"])
def agent_run():
    payload = request.get_json(silent=True) or {}
    user_prompt = str(payload.get("user_prompt") or "")
    if user_prompt:
        scan = cyber_engine.scan_text_prompt(user_prompt)
        if not scan["safe"]:
            return jsonify({"error": f"Blocked by Prompt Firewall: {', '.join(scan['findings'])}", "security_scan": scan}), 400
    try:
        out = orchestrator.run(payload)
        out["nlu"] = nlu_engine.analyze(payload.get("tokens") or user_prompt)
        return jsonify(out)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/agent/config", methods=["GET", "POST"])
def agent_config():
    if request.method == "GET":
        return jsonify(orchestrator.get_llm_config_public())
    payload = request.get_json(silent=True) or {}
    return jsonify(
        orchestrator.update_llm_config(
            provider=payload.get("provider"),
            model=payload.get("model"),
            api_key=payload.get("api_key"),
        )
    )


@app.route("/genai/reverse-sign", methods=["POST"])
def genai_reverse_sign():
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text") or "")
    scan = cyber_engine.scan_text_prompt(text)
    if not scan["safe"]:
        return jsonify({"error": f"Blocked by Prompt Firewall: {', '.join(scan['findings'])}"}), 400
    return jsonify({"text": text, "plan": orchestrator.reverse_text_to_signs(text)})


@app.route("/n8n/config", methods=["GET", "POST"])
def n8n_config():
    if request.method == "GET":
        return jsonify(n8n_bridge.get_config())
    payload = request.get_json(silent=True) or {}
    return jsonify(
        n8n_bridge.update_config(
            webhook_url=payload.get("webhook_url"),
            auto_dispatch=payload.get("auto_dispatch"),
            fallback_to_mock=payload.get("fallback_to_mock"),
        )
    )


@app.route("/n8n/trigger", methods=["POST"])
def n8n_trigger():
    payload = request.get_json(silent=True) or {}
    force_mock = bool(payload.pop("force_mock", False))
    cyber_engine.log_event("Automation", "LOW", "Dispatched SignSense payload to n8n")
    return jsonify(n8n_bridge.dispatch(payload, force_mock=force_mock))


@app.route("/n8n/logs")
def n8n_logs():
    return jsonify({"logs": n8n_bridge.get_logs()})


@app.route("/n8n/workflow")
def n8n_workflow():
    try:
        return jsonify(n8n_bridge.get_workflow_template())
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/mlops/status")
def mlops_status():
    return jsonify(mlops_engine.get_status())


@app.route("/mlops/promote", methods=["POST"])
def mlops_promote():
    payload = request.get_json(silent=True) or {}
    model_id = str(payload.get("model_id") or "")
    stage = str(payload.get("stage") or "Production")
    return jsonify(mlops_engine.promote_model(model_id, stage))


@app.route("/cyber/status")
def cyber_status():
    return jsonify(cyber_engine.get_status())


@app.route("/cyber/scan-prompt", methods=["POST"])
def cyber_scan_prompt():
    payload = request.get_json(silent=True) or {}
    return jsonify(cyber_engine.scan_text_prompt(str(payload.get("text") or "")))


@app.route("/cyber/verify-integrity", methods=["POST"])
def cyber_verify_integrity():
    return jsonify(cyber_engine.verify_integrity())


@app.route("/cyber/adversarial-test", methods=["POST"])
def cyber_adversarial_test():
    epsilon = float((request.get_json(silent=True) or {}).get("epsilon") or request.form.get("epsilon", 0.04))
    try:
        pil_img = decode_request_image()
        res = pytorch_engine.fgsm_adversarial_test(pil_img, epsilon=epsilon)
        cyber_engine.log_event(
            "FGSM-StressTest",
            "LOW" if res["robust"] else "MEDIUM",
            f"eps={res['epsilon']}: {res['clean_label']} -> {res['adv_label']} ({'Robust' if res['robust'] else 'Fooled'})",
        )
        return jsonify(res)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/evaluate", methods=["GET", "POST"])
def evaluate():
    try:
        return jsonify(engine.evaluate_dataset())
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/dataset/stats")
def dataset_stats():
    return jsonify(engine.get_dataset_stats())


@app.route("/dataset/add", methods=["POST"])
def dataset_add():
    label = request.form.get("label") or (request.get_json(silent=True) or {}).get("label", "")
    if not label:
        return jsonify({"error": "Class label is required"}), 400
    scan = cyber_engine.scan_text_prompt(label)
    if not scan["safe"]:
        return jsonify({"error": "Unsafe label rejected by security guard."}), 400
    try:
        pil_img = decode_request_image()
        res = engine.add_dataset_sample(label=label, pil_img=pil_img)
        return jsonify(res)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/train", methods=["POST"])
def train():
    payload = request.get_json(silent=True) or {}
    epochs = int(payload.get("epochs", 12))
    lr = float(payload.get("learning_rate", 0.001))
    framework = str(payload.get("framework", "tensorflow")).lower()
    try:
        if framework == "pytorch":
            res = pytorch_engine.train_model(epochs=epochs, lr=lr if lr != 0.001 else 0.003)
            mlops_engine.record_experiment(
                framework="PyTorch SignTinyResCNN",
                accuracy=res["final_accuracy"],
                val_accuracy=res["final_val_accuracy"],
                epochs=res["epochs"],
                num_samples=res["num_samples"],
                duration_ms=res["elapsed_ms"],
            )
            cyber_engine.refresh_baseline_hashes()
            return jsonify(res)

        res = engine.retrain_head(epochs=epochs, learning_rate=lr)
        mlops_engine.record_experiment(
            framework="TensorFlow MobileNetV2",
            accuracy=res["final_accuracy"],
            val_accuracy=res["final_val_accuracy"],
            epochs=res["epochs"],
            num_samples=res["num_samples"],
            duration_ms=res["elapsed_ms"],
        )
        cyber_engine.refresh_baseline_hashes()
        return jsonify(res)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/hastanet/config")
def hastanet_config():
    return jsonify(hastanet_engine.get_campus_config())


@app.route("/hastanet/landmarks/predict", methods=["POST"])
def hastanet_landmarks_predict():
    payload = request.get_json(silent=True) or {}
    landmarks = payload.get("landmarks") or []
    try:
        return jsonify(hastanet_engine.predict_landmarks(landmarks))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/hastanet/landmarks/add", methods=["POST"])
def hastanet_landmarks_add():
    payload = request.get_json(silent=True) or {}
    label = str(payload.get("label") or "")
    landmarks = payload.get("landmarks") or []
    if not label:
        return jsonify({"error": "Label is required"}), 400
    try:
        return jsonify(hastanet_engine.add_landmark_sample(label, landmarks))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/hastanet/feedback", methods=["POST"])
def hastanet_feedback():
    payload = request.get_json(silent=True) or {}
    predicted_label = str(payload.get("predicted_label") or "")
    true_label = str(payload.get("true_label") or "").strip().lower()
    consent = bool(payload.get("consent", True))
    if not true_label:
        return jsonify({"error": "Correct label is required"}), 400

    saved_file = None
    if consent and payload.get("image"):
        try:
            pil_img = decode_request_image()
            res = engine.add_dataset_sample(label=true_label, pil_img=pil_img)
            saved_file = res["filename"]
        except Exception:
            saved_file = None

    entry = hastanet_engine.record_wrong_sign_feedback(
        predicted_label=predicted_label,
        true_label=true_label,
        consent=consent,
        saved_filename=saved_file,
    )
    return jsonify(entry)


def _extract_academic_text() -> str:
    if "file" in request.files:
        fs = request.files["file"]
        if not fs.filename:
            raise ValueError("Empty document upload.")
        return extract_document_text(fs.filename, fs.read())
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text") or request.form.get("text") or "").strip()
    if not text:
        raise ValueError("Please paste text or upload a .txt / .md / .pdf / .docx paper.")
    return text


@app.route("/academic/check", methods=["POST"])
def academic_check():
    try:
        text = _extract_academic_text()
        return jsonify(academic_engine.check_paper(text))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/academic/remove", methods=["POST"])
def academic_remove():
    try:
        text = _extract_academic_text()
        mode = str((request.get_json(silent=True) or {}).get("mode") or request.form.get("mode", "academic"))
        return jsonify(academic_engine.humanize_and_deplagiarize(text, orchestrator=orchestrator, mode=mode))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/academic/references", methods=["GET", "POST"])
def academic_references():
    if request.method == "GET":
        return jsonify({"references": academic_engine.list_references()})
    payload = request.get_json(silent=True) or {}
    try:
        ref = academic_engine.add_reference(
            title=str(payload.get("title") or ""),
            text=str(payload.get("text") or ""),
        )
        return jsonify(ref)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/placement/config")
def placement_config():
    return jsonify(placement_engine.get_config())


@app.route("/placement/analyze", methods=["POST"])
def placement_analyze():
    try:
        if "file" in request.files:
            fs = request.files["file"]
            resume_text = extract_document_text(fs.filename, fs.read())
            jd_text = str(request.form.get("jd_text") or "")
            cgpa = float(request.form.get("cgpa", 7.5))
            backlogs = int(request.form.get("backlogs", 0))
            min_cgpa = float(request.form.get("min_cgpa", 6.5))
        else:
            payload = request.get_json(silent=True) or {}
            resume_text = str(payload.get("resume_text") or "")
            jd_text = str(payload.get("jd_text") or "")
            cgpa = float(payload.get("cgpa", 7.5))
            backlogs = int(payload.get("backlogs", 0))
            min_cgpa = float(payload.get("min_cgpa", 6.5))
        return jsonify(
            placement_engine.analyze_resume(
                resume_text=resume_text,
                jd_text=jd_text,
                cgpa=cgpa,
                backlogs=backlogs,
                min_cgpa=min_cgpa,
            )
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/placement/interview", methods=["POST"])
def placement_interview():
    payload = request.get_json(silent=True) or {}
    try:
        return jsonify(
            placement_engine.evaluate_mock_answer(
                question_id=str(payload.get("question_id") or "intro_sign"),
                answer_text=str(payload.get("answer_text") or ""),
            )
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/placement/shortlist", methods=["POST"])
def placement_shortlist():
    payload = request.get_json(silent=True) or {}
    try:
        return jsonify(
            placement_engine.batch_shortlist(
                candidates=payload.get("candidates") or [],
                jd_text=str(payload.get("jd_text") or ""),
                min_cgpa=float(payload.get("min_cgpa", 6.5)),
            )
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/overleaf/templates", methods=["GET", "POST"])
def overleaf_templates():
    meta = request.get_json(silent=True) or {}
    sync = bool(meta.pop("sync_disk", False)) if isinstance(meta, dict) else False
    docs = overleaf_engine.generate_all(meta)
    if sync:
        overleaf_engine.sync_static_files(meta)
    code_map = overleaf_engine.list_code_files()
    return jsonify(
        {
            "docs": docs,
            "code_files": sorted(code_map.keys()),
            "section_files": sorted(k for k in docs if k.startswith("sections/")),
            "github_repo": "https://github.com/Amritpal986/HastaNet-SignSense-AI",
            "overleaf_branch": "overleaf-research",
            "snip_uri": "https://raw.githubusercontent.com/Amritpal986/HastaNet-SignSense-AI/main/overleaf/HastaNet_Overleaf_Complete.zip",
            "overleaf_dir": "overleaf/",
        }
    )


@app.route("/overleaf/code-file", methods=["GET"])
def overleaf_code_file():
    rel = str(request.args.get("path") or "").strip()
    code_map = overleaf_engine.list_code_files()
    if rel not in code_map:
        return jsonify({"error": f"Unknown code file: {rel}"}), 404
    return jsonify({"path": rel, "content": code_map[rel]})


@app.route("/overleaf/download/<doc_type>", methods=["GET", "POST"])
def overleaf_download(doc_type: str):
    meta = request.get_json(silent=True) or {}
    try:
        zip_bytes = overleaf_engine.build_zip_bundle(doc_type=doc_type, meta=meta)
        filename = f"HastaNet_{doc_type}_Overleaf.zip"
        return Response(
            zip_bytes,
            mimetype="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/model/reset", methods=["POST"])
def model_reset():
    try:
        res = engine.restore_original_model()
        cyber_engine.refresh_baseline_hashes()
        return jsonify(res)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5050"))
    host = os.environ.get("HOST", "0.0.0.0" if "PORT" in os.environ else "127.0.0.1")
    app.run(host=host, port=port, debug=False)
