import io
import zipfile
from pathlib import Path
from typing import Any, Dict


DEFAULT_META: Dict[str, str] = {
    "title": "HastaNet: A Hand-First Tri-Model Deep Learning and Agentic AI Platform for Inclusive Campus Sign Language Intelligence",
    "authors": "Amritpal Kaur Dhillon",
    "uid": "Chandigarh University, Mohali",
    "department": "Department of Computer Science and Engineering",
    "university": "Chandigarh University, Gharuan, Mohali, Punjab, India",
    "email": "amritpal@cumail.in",
    "supervisor": "Department Faculty Mentor",
    "github_url": "https://github.com/Amritpal986/HastaNet-SignSense-AI",
}


BIBTEX_REFERENCES = r"""@inproceedings{sandler2018mobilenetv2,
  author={Sandler, Mark and Howard, Andrew and Zhu, Menglong and Zhmoginov, Andrey and Chen, Liang-Chieh},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  title={MobileNetV2: Inverted Residuals and Linear Bottlenecks},
  year={2018},
  pages={4510--4520}
}

@article{zhang2020mediapipe,
  author={Zhang, Fan and Bazarevsky, Valentin and Vakunov, Andrey and Tkachenko, Andrei and Sung, George and Chang, Chuo-Ling and Grundmann, Matthias},
  title={MediaPipe Hands: On-device Real-time Hand Tracking},
  journal={arXiv preprint arXiv:2006.10214},
  year={2020}
}

@inproceedings{selvaraju2017gradcam,
  author={Selvaraju, Ramprasaath R. and Cogswell, Michael and Das, Abhishek and Vedantam, Ramakrishna and Parikh, Devi and Batra, Dhruv},
  booktitle={Proceedings of the IEEE International Conference on Computer Vision (ICCV)},
  title={Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization},
  year={2017},
  pages={618--626}
}

@article{breiman2001random,
  author={Breiman, Leo},
  title={Random Forests},
  journal={Machine Learning},
  volume={45},
  number={1},
  pages={5--32},
  year={2001},
  publisher={Springer}
}

@inproceedings{paszke2019pytorch,
  author={Paszke, Adam and Gross, Sam and Massa, Francisco and Lerer, Adam and Bradbury, James and Chanan, Gregory and Killeen, Trevor and Lin, Zeming and Gimelshein, Natalia and Antiga, Luca and others},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  title={PyTorch: An Imperative Style, High-Performance Deep Learning Library},
  volume={32},
  year={2019}
}

@inproceedings{abadi2016tensorflow,
  author={Abadi, Mart{\'\i}n and Barham, Paul and Chen, Jianmin and Chen, Zhifeng and Davis, Andy and Dean, Jeffrey and Devin, Matthieu and Ghemawat, Sanjay and Irving, Geoffrey and Isard, Michael and others},
  booktitle={USENIX Symposium on Operating Systems Design and Implementation (OSDI)},
  title={TensorFlow: A System for Large-Scale Machine Learning},
  year={2016},
  pages={265--283}
}

@inproceedings{goodfellow2015explaining,
  author={Goodfellow, Ian J. and Shlens, Jonathon and Szegedy, Christian},
  booktitle={International Conference on Learning Representations (ICLR)},
  title={Explaining and Harnessing Adversarial Examples},
  year={2015}
}

@article{pedregosa2011scikit,
  author={Pedregosa, Fabian and Varoquaux, Ga{\"e}l and Gramfort, Alexandre and Michel, Vincent and Thirion, Bertrand and Grisel, Olivier and Blondel, Mathieu and Prettenhofer, Peter and Weiss, Ron and Dubourg, Vincent and others},
  title={Scikit-learn: Machine Learning in Python},
  journal={Journal of Machine Learning Research},
  volume={12},
  pages={2825--2830},
  year={2011}
}
"""


def _merge_meta(meta: Dict[str, Any] = None) -> Dict[str, str]:
    merged = dict(DEFAULT_META)
    if meta:
        for k, v in meta.items():
            if isinstance(v, str) and v.strip():
                merged[k] = v.strip()
    return merged


def generate_ieee_paper(meta: Dict[str, Any] = None) -> str:
    m = _merge_meta(meta)
    return rf"""\documentclass[conference]{{IEEEtran}}
\IEEEoverridecommandlockouts
\usepackage{{cite}}
\usepackage{{amsmath,amssymb,amsfonts}}
\usepackage{{graphicx}}
\usepackage{{textcomp}}
\usepackage{{xcolor}}
\usepackage{{booktabs}}
\usepackage{{hyperref}}

\begin{{document}}

\title{{{m['title']}}}

\author{{\IEEEauthorblockN{{{m['authors']}}}
\IEEEauthorblockA{{\textit{{{m['department']}}} \\
\textit{{{m['university']}}}\\
{m['email']}}}
}}

\maketitle

\begin{{abstract}}
Campus service counters such as admissions, libraries, and placement cells frequently encounter communication delays when desk staff are unfamiliar with sign language. Full-frame vision classifiers also suffer when facial regions and background clutter distract convolutional filters from the signer's hand. This paper presents HastaNet (SignSense AI), a web-based assistive platform designed for inclusive communication at Chandigarh University, Mohali. The system combines hand-first 21-keypoint MediaPipe landmark localization with a tri-model ensemble consisting of TensorFlow MobileNetV2 (2,340,293 parameters), a lightweight PyTorch residual network SignTinyResCNN (154,909 parameters), and a scikit-learn Random Forest classifier. To ensure transparent and reliable deployment, HastaNet integrates Grad-CAM spatial attention, 2D PCA latent-space neighbor retrieval, a stateful LangGraph and LangChain agentic layer, trilingual English/Hindi/Punjabi campus workflows, MLOps drift monitoring, and adversarial security checks including FGSM stress-testing and prompt-injection filtering. On our 5-class campus prototype dataset (133 training images across are, hello, how, world, and you), the platform achieves 100.0\% batch evaluation accuracy and 96.7\%--100.0\% tri-model consensus on held-out test samples while running live in browser-accessible Flask and Gunicorn services.
\end{{abstract}}

\begin{{IEEEkeywords}}
Sign Language Recognition, Hand Localization, MobileNetV2, PyTorch, Random Forest, Explainable AI, Grad-CAM, LangGraph, Assistive Technology
\end{{IEEEkeywords}}

\section{{Introduction}}
Everyday university interactions at admissions desks, central libraries, medical dispensaries, and placement offices depend on rapid two-way dialogue. When deaf or hard-of-hearing students visit campus desks without an immediate interpreter, routine requests become slow and stressful. Rather than replacing human sign language interpreters, lightweight browser AI can bridge initial desk queries and empower independent student access.

Early prototypes trained directly on webcam crops revealed a common computer-vision pitfall: full-frame convolutional classifiers can attend to the speaker's face or clothing instead of the active hand gesture. HastaNet addresses this directly by pairing browser-side MediaPipe hand tracking~\cite{{zhang2020mediapipe}} with a dynamic hand-locked Region of Interest (ROI), plus touch-draggable ROI placement and an interactive Touch Sign Pad fallback.

Our core contributions are:
\begin{{enumerate}}
    \item A \textbf{{hand-first, tri-model recognition pipeline}} combining TensorFlow MobileNetV2~\cite{{sandler2018mobilenetv2,abadi2016tensorflow}}, PyTorch SignTinyResCNN~\cite{{paszke2019pytorch}}, and scikit-learn Random Forest~\cite{{breiman2001random,pedregosa2011scikit}} classifiers with 4$\times$ Test-Time Augmentation (TTA) and temporal smoothing.
    \item \textbf{{Multi-modal Explainable AI (XAI)}} uniting Grad-CAM~\cite{{selvaraju2017gradcam}} heatmaps, Shannon-entropy uncertainty gates, and 2D PCA cosine nearest-neighbor visualization.
    \item \textbf{{Four inclusive campus screens}} (Sign-to-Text in English/Hindi/Punjabi, Tap-to-Talk cards, Staff Reply with visual sign playback, and Learn Signs) plus a consent-based ``Wrong Sign?'' retraining loop and a Placement ATS \& Mock Interview module.
    \item \textbf{{Production MLOps, Cybersecurity, and Agentic Automation}} via LangGraph, LangChain, n8n webhooks, SHA-256 supply-chain verification, prompt firewalls, and FGSM~\cite{{goodfellow2015explaining}} robustness testing.
\end{{enumerate}}

\section{{Related Work}}
Convolutional neural networks such as MobileNetV2~\cite{{sandler2018mobilenetv2}} provide favorable accuracy-to-latency ratios through inverted residuals and depthwise separable convolutions. Skeleton-based pipelines such as MediaPipe Hands~\cite{{zhang2020mediapipe}} extract 21 3D landmarks per frame, enabling compact classical models like Random Forests~\cite{{breiman2001random}} to separate static hand postures cleanly. Explainability techniques including Grad-CAM~\cite{{selvaraju2017gradcam}} visualize spatial saliency in final convolutional layers, while Goodfellow et al.~\cite{{goodfellow2015explaining}} introduced the Fast Gradient Sign Method (FGSM) to evaluate neural resilience against bounded perturbations. HastaNet unifies these strands inside a single operational university help-desk web platform.

\section{{System Architecture and Methodology}}

\subsection{{Hand-First Detection and Tri-Model Vision}}
During live webcam inference, browser MediaPipe Hands locates 21 landmarks, computes the hand centroid, and snaps the $224\times224$ ROI onto the hand so facial features do not dominate predictions. The cropped RGB tensor is evaluated across three complementary models:
\begin{{itemize}}
    \item \textbf{{TensorFlow MobileNetV2}}: Transfer-learned backbone frozen up to \texttt{{out\_relu}} ($7\times7\times1280$), followed by Global Average Pooling, a 64-unit ReLU dense layer, and softmax output (2,340,293 total parameters; 82,309 trainable).
    \item \textbf{{PyTorch SignTinyResCNN}}: A compact residual CNN operating on $64\times64$ RGB inputs with two residual blocks, BatchNorm, adaptive average pooling, and dropout (154,909 parameters).
    \item \textbf{{scikit-learn Random Forest}}: Trained both on 144-D spatial RGB/edge-histogram image descriptors (120 trees) and normalized 63-D MediaPipe landmark vectors (100 trees).
\end{{itemize}}

\subsection{{Explainability, Uncertainty, and Agentic NLU}}
For any predicted class $c$, Grad-CAM computes channel weights $\alpha_k^c = \frac{{1}}{{Z}}\sum_i\sum_j \frac{{\partial y^c}}{{\partial A_{{ij}}^k}}$ over the \texttt{{out\_relu}} activation map $A^k$. Normalized Shannon entropy quantifies uncertainty, while 1,280-D bottleneck embeddings are projected into 2D via PCA for nearest-neighbor inspection. Stabilized sign tokens pass to a LangGraph \texttt{{StateGraph}} that routes uncertain outputs to a Disambiguation Agent and verified sequences to a LangChain semantic agent for tone adaptation, trilingual translation, and optional n8n webhook dispatch.

\subsection{{MLOps, Cybersecurity, and Academic Integrity}}
An MLOps tracker logs $p_{{50}}$/$p_{{95}}$ inference latencies and monitors RGB statistical z-score drift against the training baseline. A security layer enforces SHA-256 artifact checks, scans text prompts for injection/XSS/SQLi payloads, and exposes interactive PyTorch FGSM stress-testing. Additionally, an Academic Integrity module computes Turnitin-style TF-IDF/n-gram similarity and AI-style burstiness metrics alongside an academic paraphraser.

\section{{Experimental Results}}
Table~\ref{{tab:models}} summarizes the deployed vision models evaluated on our 133-image prototype dataset (24 \textit{{are}}, 20 \textit{{hello}}, 26 \textit{{how}}, 37 \textit{{world}}, 26 \textit{{you}}) and held-out test inputs.

\begin{{table}}[htbp]
\caption{{Model Specifications and Observed Verification Results}}
\centering
\begin{{tabular}}{{@{{}}lccc@{{}}}}
\toprule
\textbf{{Model}} & \textbf{{Input}} & \textbf{{Params}} & \textbf{{Sample Acc.}} \\
\midrule
TF MobileNetV2 & $224\times224$ & 2,340,293 & 99.9\%--100.0\% \\
PyTorch SignTinyResCNN & $64\times64$ & 154,909 & 98.1\%--99.4\% \\
Random Forest (Image) & 144-D & 120 trees & 96.7\% \\
\bottomrule
\end{{tabular}}
\label{{tab:models}}
\end{{table}}

Batch evaluation across all 133 dataset images achieved 100.0\% classification accuracy across the $5\times5$ confusion matrix, with PCA components capturing 31.5\% and 11.2\% variance respectively. Under FGSM adversarial testing ($\epsilon = 0.04$), clean \textit{{hello}} confidence (99.4\%) shifted to \textit{{how}} (94.7\%), confirming the diagnostic value of the built-in robustness monitor.

\section{{Conclusion and Future Work}}
HastaNet demonstrates how hand-first localization, multi-framework deep learning, explainable AI, and LangGraph automation can transform a 5-sign prototype into an inclusive Chandigarh University campus help desk and placement companion. Future work expands the vocabulary to 15--20 continuous dynamic campus signs collected across diverse lighting and student cohorts, alongside multi-signer pilot testing at university service counters.

\bibliographystyle{{IEEEtran}}
\bibliography{{references}}

\end{{document}}
"""


def generate_springer_paper(meta: Dict[str, Any] = None) -> str:
    m = _merge_meta(meta)
    return rf"""\documentclass[runningheads]{{llncs}}
\usepackage{{graphicx}}
\usepackage{{amsmath,amssymb}}
\usepackage{{booktabs}}
\usepackage{{hyperref}}

\begin{{document}}

\title{{{m['title']}}}
\titlerunning{{HastaNet: Inclusive AI Sign Intelligence}}

\author{{{m['authors']}}}
\authorrunning{{A. K. Dhillon}}

\institute{{{m['department']}, {m['university']}\\
\email{{{m['email']}}}\\
\url{{{m['github_url']}}}}}

\maketitle

\begin{{abstract}}
We present HastaNet, an accessible machine-learning web system piloted for campus help-desk and career-cell communication at Chandigarh University, Mohali. Because naive convolutional classifiers trained on webcam frames often focus on faces rather than hand postures, HastaNet introduces a hand-first MediaPipe 21-keypoint pipeline that isolates the hand region before invoking a tri-model ensemble of TensorFlow MobileNetV2, PyTorch SignTinyResCNN, and scikit-learn Random Forest classifiers. Beyond recognition, the platform offers Grad-CAM visual saliency, 2D PCA latent-space inspection, trilingual (English, Hindi, Punjabi) output with speech synthesis, LangGraph multi-agent reasoning, MLOps drift tracking, and FGSM adversarial robustness verification. Experiments on the 5-class sign dataset yield 100.0\% evaluation accuracy and high cross-framework consensus, providing a practical foundation for expanding toward 15--20 campus signs.
\keywords{{Sign Language Recognition \and MediaPipe \and Random Forest \and Explainable AI \and LangGraph \and Assistive Computing.}}
\end{{abstract}}

\section{{Introduction}}
Effective communication at university admissions, library, and placement desks is vital for student independence. When staff lack sign-language fluency, deaf and hard-of-hearing students experience avoidable delays. HastaNet is designed to assist human interpreters rather than replace them, offering fast bi-directional translation, touch-friendly fallback cards, and a consent-driven retraining loop.

\section{{Proposed Architecture}}
HastaNet integrates five coordinated layers inside a modular Flask/Gunicorn architecture:
\begin{{enumerate}}
    \item \textbf{{Hand-First Perception Layer}}: Browser MediaPipe Hands~\cite{{zhang2020mediapipe}} locates 21 landmarks, anchors the capture ROI onto the hand, and passes normalized 63-D geometry to a scikit-learn Random Forest~\cite{{breiman2001random}} alongside cropped RGB frames to MobileNetV2~\cite{{sandler2018mobilenetv2}} and PyTorch SignTinyResCNN~\cite{{paszke2019pytorch}}.
    \item \textbf{{Explainability Layer}}: Grad-CAM~\cite{{selvaraju2017gradcam}} overlays highlight spatial attention, while 1,280-D bottleneck embeddings are projected into 2D via PCA for cosine nearest-neighbor comparison.
    \item \textbf{{Inclusive Campus & Placement Layer}}: Four desk screens (Sign-to-Text, Tap-to-Talk, Staff Reply, Learn Signs) plus a Placement ATS Matcher and Mock Interview Coach.
    \item \textbf{{Agentic & Automation Layer}}: A LangGraph \texttt{{StateGraph}} and LangChain pipeline performs disambiguation routing, tone adaptation, and n8n webhook dispatch.
    \item \textbf{{MLOps & Security Layer}}: Monitors $p_{{50}}$/$p_{{95}}$ latency, RGB drift, SHA-256 artifact integrity, prompt-injection filtering, and PyTorch FGSM~\cite{{goodfellow2015explaining}} stress tests.
\end{{enumerate}}

\section{{Evaluation and Discussion}}
Table~\ref{{tab:springer_eval}} reports observed specifications and accuracy across the active vocabulary (\textit{{are}}, \textit{{hello}}, \textit{{how}}, \textit{{world}}, \textit{{you}}).

\begin{{table}}[htbp]
\caption{{Tri-Model Architecture Comparison in HastaNet.}}
\label{{tab:springer_eval}}
\centering
\begin{{tabular}}{{llll}}
\hline
\textbf{{Framework}} & \textbf{{Architecture}} & \textbf{{Parameters}} & \textbf{{Observed Result}} \\
\hline
TensorFlow~\cite{{abadi2016tensorflow}} & MobileNetV2 Head & 2,340,293 & 100.0\% dataset eval \\
PyTorch~\cite{{paszke2019pytorch}} & SignTinyResCNN & 154,909 & 98.1\% val / 99.4\% test \\
scikit-learn~\cite{{pedregosa2011scikit}} & RandomForest & 120 trees & 96.7\% test confidence \\
\hline
\end{{tabular}}
\end{{table}}

\section{{Conclusion}}
HastaNet bridges campus accessibility gaps through hand-first tracking, multi-model consensus, trilingual interaction, and robust MLOps governance. Future stages will incorporate dynamic sequence signs and multi-department campus pilots.

\bibliographystyle{{splncs04}}
\bibliography{{references}}

\end{{document}}
"""


def generate_synopsis(meta: Dict[str, Any] = None) -> str:
    m = _merge_meta(meta)
    return rf"""\documentclass[12pt,a4paper]{{article}}
\usepackage[margin=1in]{{geometry}}
\usepackage{{booktabs}}
\usepackage{{hyperref}}

\begin{{document}}

\begin{{center}}
    \Large\textbf{{PROJECT SYNOPSIS}}\\[0.4cm]
    \LARGE\textbf{{{m['title']}}}\\[0.4cm]
    \normalsize Submitted in partial fulfillment of the requirements for the Degree of Bachelor of Engineering\\[0.3cm]
    \textbf{{Submitted by:}} {m['authors']} ({m['uid']}) \\
    \textbf{{Department:}} {m['department']} \\
    \textbf{{University:}} {m['university']} \\
    \textbf{{Repository:}} \url{{{m['github_url']}}}
\end{{center}}

\hrule
\vspace{{0.4cm}}

\section{{Problem Statement}}
Routine campus queries at university admissions, library, medical, and placement desks become slow and stressful when staff do not know sign language. Moreover, naive full-frame camera classifiers frequently attend to the signer's face or background instead of the hand gesture itself.

\section{{Objectives}}
\begin{{itemize}}
    \item Detect and lock onto the hand first using 21-point MediaPipe landmarks before sign classification.
    \item Combine TensorFlow MobileNetV2, PyTorch SignTinyResCNN, and scikit-learn Random Forest models for robust real-time recognition.
    \item Provide four accessible campus screens (Sign-to-Text in English/Hindi/Punjabi, Tap-to-Talk cards, Staff Reply with sign playback, and Learn Signs) plus a CU Placement ATS \& Mock Interview assistant.
    \item Ensure transparency, safety, and maintainability through Grad-CAM XAI, LangGraph/n8n automation, MLOps drift tracking, and cybersecurity guards.
\end{{itemize}}

\section{{Proposed Methodology}}
\begin{{enumerate}}
    \item \textbf{{Capture \& Hand Localization}}: Browser webcam (or Touch Sign Pad) captures frames; MediaPipe extracts 21 hand keypoints and crops around the hand ROI.
    \item \textbf{{Multi-Model Classification}}: Cropped images and landmark vectors are classified by TensorFlow MobileNetV2, PyTorch SignTinyResCNN, and scikit-learn Random Forest.
    \item \textbf{{Agentic & Trilingual Output}}: Stabilized signs pass through LangGraph/LangChain to form polished English, Hindi, and Punjabi responses with browser speech synthesis.
    \item \textbf{{Continuous Improvement}}: A consent-based ``Wrong Sign?'' button saves corrected samples for live transfer-learning retraining.
\end{{enumerate}}

\section{{6-Month Implementation Plan}}
\begin{{table}}[h]
\centering
\begin{{tabular}}{{cl}}
\toprule
\textbf{{Month}} & \textbf{{Planned Activity}} \\
\midrule
1 & Requirement study with campus users; select 15--20 campus signs and consent plan \\
2 & Collect multi-signer hand samples across varied lighting \\
3 & Train and benchmark MediaPipe + Random Forest, TensorFlow, and PyTorch models \\
4 & Build the four Campus Desk screens, Placement ATS, and XAI/MLOps dashboards \\
5 & Pilot deployment at a Chandigarh University help desk \\
6 & Refine from feedback, prepare IEEE/Springer documentation, and present \\
\bottomrule
\end{{tabular}}
\end{{table}}

\section{{Expected Outcomes}}
An inclusive, browser-accessible AI help desk that enables independent communication for students, helps staff learn common campus signs, assists sign language interpreters without replacing them, and provides a reproducible MLOps and academic research baseline.

\end{{document}}
"""


def generate_full_report(meta: Dict[str, Any] = None) -> str:
    m = _merge_meta(meta)
    return rf"""\documentclass[12pt,a4paper]{{report}}
\usepackage[margin=1in]{{geometry}}
\usepackage{{booktabs}}
\usepackage{{amsmath}}
\usepackage{{hyperref}}

\begin{{document}}

\begin{{titlepage}}
    \centering
    \vspace*{{1.5cm}}
    {{\LARGE\textbf{{{m['university']}}}\par}}
    \vspace{{0.8cm}}
    {{\Large PROJECT REPORT\par}}
    \vspace{{1.2cm}}
    {{\huge\textbf{{{m['title']}}}\par}}
    \vspace{{1.5cm}}
    {{\large Submitted by: \textbf{{{m['authors']}}}\par}}
    {{\normalsize {m['uid']} \\ {m['department']}\par}}
    \vspace{{1cm}}
    {{\normalsize Supervisor: {m['supervisor']}\par}}
    \vfill
    {{\small Source Code: \url{{{m['github_url']}}}\par}}
\end{{titlepage}}

\tableofcontents

\begin{{abstract}}
HastaNet (SignSense AI) is a full-stack machine learning and agentic AI platform built to make university service desks and placement cells at Chandigarh University, Mohali more accessible. Starting from a 5-class sign recognition prototype (\textit{{are}}, \textit{{hello}}, \textit{{how}}, \textit{{world}}, \textit{{you}}), the system evolves into a comprehensive platform featuring MediaPipe hand-first localization, TensorFlow MobileNetV2, PyTorch SignTinyResCNN, scikit-learn Random Forest, Grad-CAM explainability, LangGraph/LangChain agents, n8n workflow automation, MLOps drift monitoring, cybersecurity defenses, a CU Placement ATS suite, and an academic plagiarism/AI checker.
\end{{abstract}}

\chapter{{Introduction}}
\section{{Background and Motivation}}
Communication barriers at university administrative desks disproportionately affect deaf and hard-of-hearing students. HastaNet serves as an always-available digital aid at admissions, library, and placement counters while complementing professional human interpreters.

\section{{Limitations of Initial Prototypes}}
During early testing of the baseline MobileNetV2 classifier, Grad-CAM visualizations revealed that full-frame webcam crops allowed background faces to influence predictions. This motivated integrating hand-first MediaPipe localization and touch-guided ROI cropping.

\chapter{{System Design and AI Architecture}}
\section{{Vision and Landmark Pipeline}}
Three complementary models operate over the same campus vocabulary:
\begin{{itemize}}
    \item \textbf{{TensorFlow MobileNetV2}}: 2,340,293 parameters, $224\times224\times3$ input, trained with global average pooling and softmax output~\cite{{sandler2018mobilenetv2}}.
    \item \textbf{{PyTorch SignTinyResCNN}}: 154,909 parameters, $64\times64\times3$ input with residual skip connections~\cite{{paszke2019pytorch}}.
    \item \textbf{{scikit-learn Random Forest}}: 120-tree image feature classifier and 100-tree 63-D landmark classifier~\cite{{breiman2001random}}.
\end{{itemize}}

\section{{Campus Desk, Placement Cell, and Academic Tools}}
HastaNet organizes user workflows into dedicated studio workspaces covering trilingual Sign-to-Text (English, Hindi, Punjabi), 15 Tap-to-Talk campus cards, Staff Reply visual playback, Learn Signs practice, a Chandigarh University Placement ATS \& Mock Interview coach, and a Turnitin-style research paper checker.

\section{{Agentic Orchestration, MLOps, and Cybersecurity}}
A stateful LangGraph \texttt{{StateGraph}} coordinates confidence routing, disambiguation advice, LangChain generative responses, and n8n webhook alerts. An MLOps module tracks $p_{{50}}$/$p_{{95}}$ latency and RGB drift, while the cybersecurity guard enforces SHA-256 artifact integrity, prompt-injection filtering, and PyTorch FGSM~\cite{{goodfellow2015explaining}} adversarial testing.

\chapter{{Experimental Evaluation}}
Batch evaluation over all 133 images in \texttt{{pro1/dataset/}} yielded 100.0\% dataset accuracy, while held-out sample \texttt{{6.jpg}} achieved 100.0\% (TensorFlow), 98.6\% (PyTorch), and 96.7\% (Random Forest) consensus. Principal Component Analysis over 1,280-D embeddings captured 31.5\% and 11.2\% variance across the top two axes.

\chapter{{Conclusion and Future Roadmap}}
HastaNet establishes a practical blueprint for inclusive university AI. Future milestones focus on expanding the dataset to 15--20 dynamic campus signs and running supervised pilot trials at Chandigarh University help desks.

\bibliographystyle{{IEEEtran}}
\bibliography{{references}}

\end{{document}}
"""


class OverleafEngine:
    """Generates IEEE, Springer LNCS, Synopsis, and Project Report LaTeX bundles for Overleaf."""

    def __init__(self, overleaf_dir: Path):
        self.overleaf_dir = overleaf_dir
        self.overleaf_dir.mkdir(parents=True, exist_ok=True)
        self.sync_static_files()

    def generate_all(self, meta: Dict[str, Any] = None) -> Dict[str, str]:
        return {
            "ieee": generate_ieee_paper(meta),
            "springer": generate_springer_paper(meta),
            "synopsis": generate_synopsis(meta),
            "report": generate_full_report(meta),
            "references": BIBTEX_REFERENCES,
        }

    def sync_static_files(self, meta: Dict[str, Any] = None) -> Dict[str, str]:
        docs = self.generate_all(meta)
        mapping = {
            "ieee_paper.tex": docs["ieee"],
            "springer_lncs_paper.tex": docs["springer"],
            "synopsis.tex": docs["synopsis"],
            "project_report.tex": docs["report"],
            "references.bib": docs["references"],
        }
        for filename, content in mapping.items():
            (self.overleaf_dir / filename).write_text(content, encoding="utf-8")
        return mapping

    def build_zip_bundle(self, doc_type: str, meta: Dict[str, Any] = None) -> bytes:
        docs = self.generate_all(meta)
        tex_name_map = {
            "ieee": "main.tex",
            "springer": "main.tex",
            "synopsis": "main.tex",
            "report": "main.tex",
        }
        if doc_type not in docs and doc_type != "all":
            raise ValueError(f"Unknown LaTeX template: {doc_type}")

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            if doc_type == "all":
                zf.writestr("ieee_paper.tex", docs["ieee"])
                zf.writestr("springer_lncs_paper.tex", docs["springer"])
                zf.writestr("synopsis.tex", docs["synopsis"])
                zf.writestr("project_report.tex", docs["report"])
            else:
                zf.writestr(tex_name_map[doc_type], docs[doc_type])
            zf.writestr("references.bib", docs["references"])
        return buf.getvalue()
