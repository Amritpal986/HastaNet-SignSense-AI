# HastaNet: SignSense AI Intelligence

**Giving every sign a voice: AI for an inclusive Chandigarh University, Mohali.**

Full-stack **Sign Language Recognition, MediaPipe Hand-First Tracking, Random Forest + Dual Deep Learning (TensorFlow + PyTorch), Explainable AI, LangGraph Agentic AI, NLP/NLU, Turnitin-Style Research Paper Plagiarism & AI Remover, MLOps, Cybersecurity & n8n Automation** platform.

## Core Capabilities

1. **Hand-First Vision & Tri-Model Ensemble (`MediaPipe` + `Random Forest` + `TensorFlow` + `PyTorch`)**
   - **Browser MediaPipe Hands (`21` keypoints)** detects the hand first and locks the ROI onto the hand instead of background faces.
   - **Tri-Model Consensus**: **TensorFlow/Keras `MobileNetV2`** (`224×224`), **PyTorch `SignTinyResCNN`** (`64×64` residual CNN), and **scikit-learn `RandomForestClassifier`** (image & 21-point landmark models).
   - **Touch-First & Auto-Run UX**: touch-draggable/tap-to-move ROI, Touch Sign Pad, horizontal swipe navigation, and automatic startup pipeline.

2. **HastaNet Campus Help Desk (4 Dedicated Screens)**
   - **Sign to Text**: Trilingual live output in **English**, **Hindi (हिंदी)**, and **Punjabi (ਪੰਜਾਬੀ)** with speech synthesis + **"Wrong Sign?"** consent-based feedback loop for model retraining.
   - **Tap to Talk**: 15 campus help-desk picture cards (`Help`, `Fee`, `Exam`, `ID Card`, `Library`, `Doctor`, `Hostel`, `Bus`, `Water`, `Thank You`, etc.).
   - **Staff Reply**: Large high-contrast response banner + visual sign playback guide.
   - **Learn Signs**: Interactive practice verifier for staff and students.

3. **Turnitin-Style Research Paper Checker & AI/Plagiarism Remover**
   - Upload `.pdf`, `.docx`, `.txt`, `.md` or paste manuscripts to compute **Similarity Index %**, **Turnitin Color Band**, **AI Probability %**, **Burstiness $\sigma$**, and sentence-by-sentence highlighted matches.
   - **Academic Humanizer & Paraphraser** reduces n-gram similarity and removes stereotypical AI phrasing while preserving technical facts.

4. **Explainable AI (XAI) & Latent Space Analytics**
   - **Grad-CAM** heatmaps (`tf.GradientTape`), **2D PCA Latent Map** (`1,280-D → 2D`), **Top-3 Cosine Nearest Neighbors**, and full dataset **Confusion Matrix** + Classification Report.

5. **Agentic AI, NLP/NLU, MLOps, Cybersecurity & n8n**
   - **LangGraph `StateGraph`** + **LangChain** LCEL chains + Tone/Translation + Reverse Text-to-Sign Guide.
   - **NLU Pipeline**: TF-IDF intent scoring, NER slots, POS tagging, sentiment polarity.
   - **MLOps**: Model registry, SHA-256 checksums, `p50`/`p95` latency, experiment tracking, RGB data drift detection.
   - **Cybersecurity**: Prompt Injection/XSS/SQLi firewall, SHA-256 artifact integrity verifier, PyTorch **FGSM Adversarial Robustness Stress-Tester**, audit log.
   - **n8n Automation**: Importable workflow JSON (`UI_Sign_project/n8n_workflows/signsense_n8n_workflow.json`), webhook dispatcher, and offline simulator.

---

## Quick Start

### macOS One-Click Auto-Launcher
Double-click **`Start_SignSense_AI.command`** to start the server and automatically open **http://127.0.0.1:5050**.

### Manual Run
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r UI_Sign_project/requirements.txt
python UI_Sign_project/app.py
```

### Production / Docker / Render Deployment
```bash
docker build -t hastanet-signsense-ai .
docker run -p 5050:5050 hastanet-signsense-ai
```
Push to GitHub and deploy directly via **`render.yaml`** (Blueprint) or **`Dockerfile`** with health check `/health`.
