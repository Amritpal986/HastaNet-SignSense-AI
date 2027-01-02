"""Complete modular LaTeX sections, TikZ diagrams, tables, and BibTeX for Overleaf."""

from typing import Dict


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

@inproceedings{he2016deep,
  author={He, Kaiming and Zhang, Xiangyu and Ren, Shaoqing and Sun, Jian},
  booktitle={Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  title={Deep Residual Learning for Image Recognition},
  year={2016},
  pages={770--778}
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

@article{shannon1948mathematical,
  author={Shannon, Claude E.},
  title={A Mathematical Theory of Communication},
  journal={The Bell System Technical Journal},
  volume={27},
  number={3},
  pages={379--423},
  year={1948}
}

@inproceedings{yao2023react,
  author={Yao, Shunyu and Zhao, Jeffrey and Yu, Dian and Du, Nan and Shafran, Izhak and Narasimhan, Karthik and Cao, Yuan},
  booktitle={International Conference on Learning Representations (ICLR)},
  title={{ReAct}: Synergizing Reasoning and Acting in Language Models},
  year={2023}
}

@article{bragg2017sign,
  author={Bragg, Danielle and Koller, Oscar and Bellard, Mary and Berke, Larwan and Boudreault, Patrick and Braffort, Annelies and Caselli, Naomi and Huenerfauth, Matt and Kacorri, Hernisa and Verhoef, Tessa and Vogler, Christian and Ringel Morris, Meredith},
  title={Sign Language Recognition, Generation, and Translation: An Interdisciplinary Perspective},
  journal={ACM SIGACCESS Conference on Computers and Accessibility (ASSETS)},
  pages={16--31},
  year={2019}
}

@inproceedings{lugaresi2019mediapipe,
  author={Lugaresi, Camillo and Tang, Jiuqiang and Nash, Hadon and McClanahan, Chris and Uboweja, Esha and Hays, Michael and Zhang, Fan and Chang, Chuo-Ling and Yong, Ming Guang and Lee, Juhyun and others},
  booktitle={Third Workshop on Computer Vision for AR/VR at IEEE CVPR},
  title={MediaPipe: A Framework for Building Perception Pipelines},
  year={2019}
}

@article{rastgoo2021sign,
  author={Rastgoo, Razieh and Kiani, Kourosh and Escalera, Sergio},
  title={Sign Language Recognition: A Deep Survey},
  journal={Expert Systems with Applications},
  volume={164},
  pages={113794},
  year={2021},
  publisher={Elsevier}
}

@inproceedings{koller2015continuous,
  author={Koller, Oscar and Forster, Jens and Ney, Hermann},
  booktitle={Computer Vision and Image Understanding},
  title={Continuous Sign Language Recognition: Towards Large Vocabulary Statistical Recognition Systems Handling Multiple Signers},
  volume={141},
  pages={108--125},
  year={2015}
}

@article{mitchell2023detectgpt,
  author={Mitchell, Eric and Lee, Yoonho and Khazatsky, Alexander and Manning, Christopher D. and Finn, Chelsea},
  title={DetectGPT: Zero-Shot Machine-Generated Text Detection using Probability Curvature},
  journal={International Conference on Machine Learning (ICML)},
  pages={24950--24962},
  year={2023}
}
"""


SECTION_01_INTRO = r"""\section{Introduction}
\label{sec:intro}
Everyday interactions at university administrative counters---including admissions offices, fee desks, central libraries, medical dispensaries, hostel offices, and campus placement cells---depend on clear and rapid two-way communication. When deaf or hard-of-hearing students visit these desks without an immediate human interpreter, simple administrative tasks such as checking fee status, requesting an examination schedule, or verifying an identification card can become slow, error-prone, and stressful. Digital assistive platforms are not meant to replace trained sign language interpreters; rather, they serve as an always-available frontline bridge that empowers independent student communication and helps desk personnel learn essential campus signs.

Developing reliable vision-based sign language recognition for real web browsers introduces two technical bottlenecks observed during our initial transfer-learning experiments:
\begin{enumerate}
    \item \textbf{Background and Face Saliency Leakage:} When a convolutional classifier is trained directly on uncropped or fixed-box webcam frames, gradient-weighted saliency maps frequently highlight the speaker's face, clothing, or room edges rather than finger articulation. Any background change or head movement degrades reliability.
    \item \textbf{Monolithic Black-Box Fragility:} Single neural models lack calibrated confidence verification, explainable debugging overlays, sentence-level grammar reconstruction, multilingual voice output, and robustness guards against noisy inputs or adversarial perturbations.
\end{enumerate}

To overcome these challenges, we design and deploy \textbf{HastaNet (SignSense AI)}, a full-stack machine learning, explainable AI, and agentic web platform tailored for Chandigarh University, Gharuan, Mohali. Instead of trusting a full webcam frame blindly, HastaNet applies a \textit{hand-first perception strategy} driven by browser-side 21-keypoint MediaPipe hand localization~\cite{zhang2020mediapipe}, snapping a dynamic region of interest (ROI) directly onto the detected hand alongside touch-draggable positioning and an interactive Touch Sign Pad fallback.

The principal contributions of this work are summarized as follows:
\begin{itemize}
    \item \textbf{Hand-First Tri-Model Recognition Pipeline:} We unify three heterogeneous model families trained on the same vocabulary (\textit{are}, \textit{hello}, \textit{how}, \textit{world}, \textit{you}): a transfer-learned TensorFlow MobileNetV2 network~\cite{sandler2018mobilenetv2,abadi2016tensorflow} (2,340,293 parameters), a custom PyTorch residual convolutional network \texttt{SignTinyResCNN}~\cite{paszke2019pytorch,he2016deep} (154,909 parameters), and dual scikit-learn Random Forest classifiers~\cite{breiman2001random,pedregosa2011scikit} operating on 112-D spatial-edge image descriptors (120 trees) and normalized 63-D wrist-relative hand landmarks (100 trees), augmented with $4\times$ Test-Time Augmentation (TTA) and temporal debounce voting.
    \item \textbf{Multi-Modal Explainable AI (XAI) Diagnostics:} Real-time Grad-CAM spatial attention heatmaps~\cite{selvaraju2017gradcam} over \texttt{out\_relu}, normalized Shannon entropy uncertainty estimation~\cite{shannon1948mathematical}, and 2D Principal Component Analysis (PCA) projection of 1,280-D bottleneck embeddings with Top-3 cosine nearest-neighbor retrieval.
    \item \textbf{Inclusive Campus Desk \& Placement Suite:} Four dedicated university service-counter screens (trilingual Sign-to-Text across English, Hindi, and Punjabi with browser speech synthesis; 15 Tap-to-Talk quick communication cards; Staff Reply with sequential sign-card playback; and Learn Signs practice), plus a Chandigarh University Placement ATS Resume Matcher, Inclusive Mock Interview Coach, and Department of Career Planning and Development (DCPD) batch shortlister.
    \item \textbf{Consent-Driven Feedback, Agentic Orchestration, and Integrity/Security Stack:} A consent-gated ``Wrong Sign?'' human-in-the-loop retraining pipeline; a stateful LangGraph \texttt{StateGraph} and LangChain LCEL reasoning pipeline integrated with n8n webhook automation; MLOps latency and RGB drift tracking; SHA-256 supply-chain verification, Regex WAF prompt filtering, and PyTorch Fast Gradient Sign Method (FGSM)~\cite{goodfellow2015explaining} stress testing; and a Turnitin-style TF-IDF/5-gram similarity and burstiness checker with Overleaf LaTeX publishing.
\end{itemize}
"""


SECTION_02_LITERATURE = r"""\section{Related Work and Literature Survey}
\label{sec:related}
Automated sign language recognition spans appearance-based deep neural networks, skeleton-based geometric pipelines, explainable computer vision, and conversational agentic orchestration~\cite{rastgoo2021sign,bragg2017sign}.

\subsection{Appearance-Based vs.\ Hand-Landmark Recognition}
Deep convolutional backbones such as MobileNetV2~\cite{sandler2018mobilenetv2} achieve favorable parameter-to-accuracy efficiency using inverted residual blocks and linear bottlenecks, making them well-suited to CPU/edge web inference via TensorFlow~\cite{abadi2016tensorflow}. Residual skip connections introduced by He et al.~\cite{he2016deep} stabilize training in compact custom CNNs built in PyTorch~\cite{paszke2019pytorch}. However, pure RGB frame classifiers remain sensitive to lighting and background clutter unless constrained to the signer's hands~\cite{koller2015continuous}. Google's MediaPipe Hands framework~\cite{zhang2020mediapipe,lugaresi2019mediapipe} addresses this by combining a palm detector with a 21-keypoint 3D hand-landmark regression model at real-time browser frame rates, permitting lightweight Random Forest ensembles~\cite{breiman2001random} to classify translation- and scale-invariant joint configurations rapidly~\cite{pedregosa2011scikit}.

\subsection{Explainability, Agentic AI, Security, and Academic Tools}
Grad-CAM~\cite{selvaraju2017gradcam} reveals spatial bias by weighting final convolutional activation maps via class-specific output gradients, directly exposing facial leakage when full webcam images are classified. Beyond raw vision tokens, modern LLM orchestration patterns such as ReAct~\cite{yao2023react} and stateful directed graphs (LangGraph) enable conditional routing between uncertainty disambiguation and semantic sentence synthesis. Meanwhile, Goodfellow et al.~\cite{goodfellow2015explaining} demonstrated via FGSM that bounded $L_\infty$ input perturbations can cause confident misclassifications, motivating built-in adversarial monitors. Finally, zero-shot statistical detectors such as DetectGPT~\cite{mitchell2023detectgpt} highlight how lexical regularity and sentence-length burstiness distinguish synthetic machine prose from varied academic writing. Table~\ref{tab:lit_matrix} contrasts prior approaches with HastaNet's unified design.

\begin{table*}[htbp]
\caption{Comparison of Existing Approaches Against the Proposed HastaNet Platform}
\label{tab:lit_matrix}
\centering
\begin{tabular}{@{}llllll@{}}
\toprule
\textbf{Study / System} & \textbf{Perception Modality} & \textbf{Classifier Family} & \textbf{XAI / Safety} & \textbf{Agentic \& NLU} & \textbf{Campus / Academic Scope} \\
\midrule
MobileNetV2~\cite{sandler2018mobilenetv2} & Full RGB frame & Single CNN & Optional offline CAM & None & Generic classification \\
MediaPipe Hands~\cite{zhang2020mediapipe} & 21 3D hand landmarks & Coordinate regressor & Landmark overlay & None & Raw tracking primitive \\
Classical RF Sign~\cite{breiman2001random} & Hand-crafted vectors & Random Forest & Feature importance & None & Static isolated gestures \\
FGSM Analysis~\cite{goodfellow2015explaining} & Clean vs.\ $L_\infty$ input & Deep CNN & Gradient attack check & None & Security benchmark only \\
\textbf{HastaNet (Proposed)} & \textbf{Hand-first ROI + 21 pts + Touch} & \textbf{TF + PyTorch + Dual RF} & \textbf{Grad-CAM, PCA, FGSM, SHA-256} & \textbf{LangGraph + NLU + n8n} & \textbf{Trilingual Desk, Placement, Overleaf} \\
\bottomrule
\end{tabular}
\end{table*}
"""


SECTION_03_ARCH = r"""\section{System Architecture}
\label{sec:architecture}
HastaNet follows a five-layer modular web architecture served by Flask and Gunicorn in Python~3.9 and backed by persisted local model artifacts (\texttt{.h5}, \texttt{.pt}, \texttt{.json}) plus browser-side MediaPipe JavaScript inference. Fig.~\ref{fig:arch} illustrates the end-to-end data flow from visual capture to campus output, MLOps logging, and Overleaf publishing.

\begin{figure*}[htbp]
\centering
\begin{tikzpicture}[
    node distance=0.85cm and 0.9cm,
    box/.style={rectangle, rounded corners=4pt, draw=black!75, thick, fill=blue!6, text width=3.1cm, align=center, minimum height=1.05cm, font=\footnotesize},
    core/.style={rectangle, rounded corners=4pt, draw=teal!80!black, thick, fill=teal!8, text width=3.2cm, align=center, minimum height=1.05cm, font=\footnotesize},
    sec/.style={rectangle, rounded corners=4pt, draw=purple!75!black, thick, fill=purple!7, text width=3.1cm, align=center, minimum height=1.0cm, font=\footnotesize},
    arr/.style={->, >=stealth, thick, draw=black!75}
]
\node[box] (cap) {\textbf{1. Capture \& Hand-First ROI}\\Webcam + Touch Pad\\MediaPipe 21 Keypoints};
\node[core, right=of cap] (tri) {\textbf{2. Tri-Model Inference}\\TF MobileNetV2 ($4\times$ TTA)\\PyTorch SignTinyResCNN\\Dual Random Forests};
\node[core, right=of tri] (xai) {\textbf{3. XAI \& Uncertainty}\\Grad-CAM Heatmap\\2D PCA + Cosine KNN\\Shannon Entropy Gate};
\node[box, right=of xai] (ag) {\textbf{4. Agentic \& NLU Hub}\\LangGraph StateGraph\\LangChain Trilingual\\n8n Webhook Bridge};

\node[sec, below=0.95cm of cap] (desk) {\textbf{CU Campus 4-Screen UI}\\Sign-to-Text (EN/HI/PA)\\Tap-to-Talk, Staff Reply\\``Wrong Sign?'' Retrain};
\node[sec, below=0.95cm of tri] (place) {\textbf{CU Placement Cell}\\ATS Resume Matcher\\CGPA/Backlog Gate\\DCPD Batch Shortlister};
\node[sec, below=0.95cm of xai] (mlops) {\textbf{MLOps \& Cyber Guard}\\$p_{50}/p_{95}$ Latency + Drift\\SHA-256 + Regex WAF\\PyTorch FGSM Defense};
\node[sec, below=0.95cm of ag] (acad) {\textbf{Academic \& Overleaf}\\Turnitin Similarity + AI\\Academic Paraphraser\\IEEE/Springer/Report TEX};

\draw[arr] (cap) -- (tri);
\draw[arr] (tri) -- (xai);
\draw[arr] (xai) -- (ag);
\draw[arr] (tri.south) -- ++(0,-0.4) -| (desk.north);
\draw[arr] (ag.south) -- ++(0,-0.4) -| (place.north);
\draw[arr] (xai.south) -- (mlops.north);
\draw[arr] (ag.south) -- (acad.north);
\end{tikzpicture}
\caption{Five-layer modular architecture of HastaNet unifying hand-first vision, tri-model consensus, explainable diagnostics, agentic automation, cybersecurity, campus accessibility, placement matching, and Overleaf LaTeX generation.}
\label{fig:arch}
\end{figure*}

\subsection{Backend Modules and REST API Contracts}
Each functional domain is isolated in a dedicated Python service class orchestrated by \texttt{UI\_Sign\_project/app.py} (also mirrored inside \texttt{code/} in this Overleaf repository). Table~\ref{tab:api_routes} summarizes the core backend modules and HTTP endpoints.

\begin{table}[htbp]
\caption{HastaNet Backend Modules and REST API Endpoints}
\label{tab:api_routes}
\centering
\begin{tabular}{@{}lll@{}}
\toprule
\textbf{Module File} & \textbf{Primary Endpoint(s)} & \textbf{Responsibility} \\
\midrule
\texttt{ml\_engine.py} & \texttt{/predict}, \texttt{/evaluate}, \texttt{/retrain} & MobileNetV2, TTA, Grad-CAM, PCA \\
\texttt{pytorch\_engine.py} & \texttt{/pytorch/train}, \texttt{/cyber/adversarial-test} & \texttt{SignTinyResCNN}, FGSM test \\
\texttt{hastanet\_engine.py} & \texttt{/hastanet/landmarks/predict}, \texttt{/feedback} & Dual RF, 15 cards, consent loop \\
\texttt{agentic\_graph.py} & \texttt{/agent/run}, \texttt{/genai/enhance} & LangGraph router, LangChain LCEL \\
\texttt{nlu\_engine.py} & \texttt{/nlu/analyze} & TF-IDF intent, POS, NER, sentiment \\
\texttt{mlops\_engine.py} & \texttt{/mlops/status} & Registry, $p_{50}/p_{95}$, RGB drift \\
\texttt{cyber\_engine.py} & \texttt{/cyber/scan-prompt}, \texttt{/cyber/status} & SHA-256 hashes, WAF, rate limit \\
\texttt{n8n\_bridge.py} & \texttt{/n8n/trigger}, \texttt{/n8n/workflow.json} & Webhook dispatch \& JSON export \\
\texttt{academic\_engine.py} & \texttt{/academic/check}, \texttt{/academic/remove} & Turnitin check \& paraphraser \\
\texttt{placement\_engine.py} & \texttt{/placement/analyze}, \texttt{/shortlist} & CU ATS, mock interview, DCPD \\
\texttt{overleaf\_engine.py} & \texttt{/overleaf/templates}, \texttt{/download/<t>} & Modular LaTeX \& Overleaf ZIP \\
\bottomrule
\end{tabular}
\end{table}
"""


SECTION_04_METHODOLOGY = r"""\section{Hand-First Vision, Tri-Model Ensemble, and Explainability}
\label{sec:methodology}

\subsection{Hand-First Localization and Geometric Normalization}
During live webcam operation, client-side MediaPipe Hands regresses 21 3D coordinates $\{\mathbf{p}_i = (x_i, y_i, z_i)\}_{i=0}^{20}$ per video frame. Rather than feeding the full scene into deep classifiers, HastaNet derives the tight bounding centroid of the active hand and dynamically aligns a square ROI around it, preventing background faces from dominating convolutional receptive fields. For skeleton-based Random Forest classification, coordinates are converted into a translation- and scale-invariant 63-D descriptor vector anchored at the wrist keypoint $\mathbf{p}_0$:
\begin{equation}
\hat{\mathbf{p}}_i = \frac{\mathbf{p}_i - \mathbf{p}_0}{\max_{j \in \{0,\dots,20\}} \left\| (x_j - x_0,\; y_j - y_0) \right\|_2 + \varepsilon}, \quad \mathbf{v}_{\text{lm}} \in \mathbb{R}^{63},
\end{equation}
with $\varepsilon = 10^{-6}$ to ensure numerical stability. On devices without camera access, a touch-friendly 280$\times$280 HTML5 Canvas (\textit{Touch Sign Pad}) allows signers or testers to sketch or tap gesture stamps directly into the pipeline.

\subsection{Tri-Model Vision Architecture}
Every cropped RGB hand image $\mathbf{I}$ is analyzed across three diverse model families:
\begin{enumerate}
    \item \textbf{TensorFlow MobileNetV2 Transfer Classifier:} Pretrained ImageNet MobileNetV2~\cite{sandler2018mobilenetv2} truncated at the final convolutional activation tensor $\mathbf{A} \in \mathbb{R}^{7\times 7\times 1280}$ (\texttt{out\_relu}), followed by Global Average Pooling, a 64-unit ReLU dense projection, and a $K$-way softmax classification head ($K=5$). Input images are resized to $224\times 224$ and scaled to $[-1, 1]$. Out of 2,340,293 parameters across 157 layers, 2,257,984 backbone parameters remain frozen and 82,309 head parameters are fine-tuned. Inference supports $4\times$ Test-Time Augmentation (TTA), averaging probability vectors over original, horizontally mirrored, $+6^\circ$, and $-6^\circ$ rotated views.
    \item \textbf{PyTorch Residual Network (\texttt{SignTinyResCNN}):} Operating on $64\times 64$ normalized RGB tensors, \texttt{SignTinyResCNN} applies two Conv-BatchNorm-ReLU-MaxPool stem stages ($3 \rightarrow 24 \rightarrow 48$ channels), a residual block (\texttt{ResidualBlock(48)}), downsampling to 64 channels, a second residual block (\texttt{ResidualBlock(64)}), global adaptive average pooling, $p=0.2$ dropout, and a linear classifier (154,909 trainable parameters), optimized with AdamW ($\text{lr}=3\times 10^{-3}$, weight decay $10^{-4}$) and cosine annealing.
    \item \textbf{Dual scikit-learn Random Forests:} Alongside the 100-tree 63-D landmark Random Forest, a 120-tree image Random Forest operates on a compact 112-D descriptor concatenating $4\times 4$ downsampled RGB block means ($\mathbb{R}^{48}$), $4\times 4$ pooled finite-difference edge magnitudes ($\mathbb{R}^{16}$), and three 16-bin RGB intensity histograms ($\mathbb{R}^{48}$) extracted from a $32\times 32$ thumbnail.
\end{enumerate}

\subsection{Grad-CAM Saliency, Shannon Uncertainty, and 2D PCA}
For top predicted class $c$, Grad-CAM~\cite{selvaraju2017gradcam} computes channel importance weights across the $k=1,\dots,1280$ feature maps $A^k$ of \texttt{out\_relu}:
\begin{equation}
\alpha_k^c = \frac{1}{H W} \sum_{i=1}^{H} \sum_{j=1}^{W} \frac{\partial y^c}{\partial A_{ij}^k}, \qquad
L_{\text{Grad-CAM}}^c = \operatorname{ReLU}\!\left( \sum_{k=1}^{1280} \alpha_k^c A^k \right),
\end{equation}
rendering a $224\times 224$ Jet heatmap blended over the cropped ROI at weight $0.45$ so operators can immediately confirm hand-focused attention. Calibration uncertainty is quantified via normalized Shannon entropy~\cite{shannon1948mathematical}:
\begin{equation}
\tilde{H}(\mathbf{p}) = -\frac{1}{\ln K} \sum_{c=1}^{K} p_c \ln(p_c + 10^{-9}) \in [0, 1],
\end{equation}
paired with top-two confidence margin $\Delta p = p_{(1)} - p_{(2)}$. Furthermore, 1,280-D bottleneck embeddings stored in double precision across all 133 training samples are projected onto 2D via exact full-SVD PCA to visualize class separation alongside Top-3 cosine nearest neighbors.

\subsection{Consent-Driven Continuous Feedback Loop}
Following ethical data-governance practices for assistive AI, raw webcam frames are never stored silently. When a signer taps the ``Wrong Sign?'' control, selects the true gesture label, and explicitly toggles consent, the cropped ROI is appended to \texttt{pro1/dataset/<label>/}, recorded in \texttt{hastanet\_feedback.json}, and immediately updates both the Random Forest and incremental MobileNetV2 classification head.
"""


SECTION_05_AGENTIC = r"""\section{Agentic Orchestration, MLOps, Security, Placement, and Academic Modules}
\label{sec:agentic}

\subsection{Stateful LangGraph Router, NLU, and n8n Bridge}
Individual stabilized signs are aggregated into a sentence token buffer and routed through a LangGraph \texttt{StateGraph} persisted with \texttt{MemorySaver} checkpoints. After an \texttt{nlu\_preprocess} node extracts TF-IDF cosine intent probabilities across campus and conversational intents, rule-based POS/bigram tags, and sentiment polarity, a conditional edge inspects mean sign confidence $\bar{c}$:
\begin{itemize}
    \item If $\bar{c} < 0.72$, control branches to a \texttt{disambiguate\_agent} node that identifies visually confusable sign pairs and guides lighting or hand-framing adjustments.
    \item Otherwise, control enters a \texttt{langchain\_agent} node invoking LangChain LCEL chains (supporting Gemini/OpenAI API keys when configured or deterministic offline synthesis templates) to rewrite glosses into polite, academic, or casual prose and generate trilingual English, Hindi, and Punjabi responses plus reverse Text-to-Sign instructions.
\end{itemize}
An n8n webhook bridge logs trigger payloads with HMAC/JSON schemas and exports an importable workflow definition (\texttt{signsense\_n8n\_workflow.json}).

\subsection{MLOps Telemetry and Cybersecurity Hardening}
Every prediction updates rolling $p_{50}$ and $p_{95}$ latency percentiles, class distribution counters, and mean RGB intensity z-score drift relative to dataset channel baselines ($\mu_{\text{ref}}, \sigma_{\text{ref}}$) persisted in \texttt{mlops\_registry.json}. Simultaneously, \texttt{CyberSecurityEngine} enforces three active safeguards:
\begin{enumerate}
    \item \textbf{Artifact Supply-Chain Integrity:} Computes SHA-256 digests on \texttt{sign\_language\_model\_1.h5}, \texttt{labels\_1.json}, \texttt{sign\_pytorch\_cnn.pt}, and the n8n workflow JSON to flag unauthorized tampering.
    \item \textbf{Prompt Injection \& XSS Firewall + Rate Limiter:} Scans inbound text against curated regex signatures for instruction overrides, prompt exfiltration, XSS scripts, SQL injection, and shell subcommands under a 180 req/min burst ceiling.
    \item \textbf{FGSM Adversarial Robustness Monitor:} Computes single-step white-box perturbations on \texttt{SignTinyResCNN}~\cite{goodfellow2015explaining}:
    \begin{equation}
    \mathbf{x}_{\text{adv}} = \operatorname{clip}\!\left(\mathbf{x} + \varepsilon \cdot \operatorname{sign}\!\left(\nabla_{\mathbf{x}} \mathcal{L}_{\text{CE}}(f_\theta(\mathbf{x}), \hat{y})\right),\; 0,\; 1\right),
    \end{equation}
    exposing both the perturbed image and an $8\times$-amplified $\left|\mathbf{x}_{\text{adv}} - \mathbf{x}\right|$ difference map alongside high-frequency Laplacian noise energy scoring.
\end{enumerate}

\subsection{CU Mohali Placement Cell and Academic Overleaf Publisher}
To broaden impact across campus staff and students, HastaNet integrates a \textbf{Placement & Inclusive Career Cell} module (\texttt{placement\_engine.py}) that evaluates student resumes against CU recruitment drives (TCS Ninja, Infosys SP, Deloitte Analyst, Chandigarh Tech Startups) using CGPA/backlog eligibility gates, JD keyword overlap, inclusive mock-interview rubric scoring, and DCPD batch CSV/JSON shortlisting. Complementary to this, \texttt{academic\_engine.py} and \texttt{overleaf\_engine.py} compute Turnitin-style TF-IDF cosine and 5-gram shingle similarity against an academic reference corpus alongside sentence-length burstiness and AI-clich\'e density~\cite{mitchell2023detectgpt}, provide a double-comma-sanitized academic paraphraser, and bundle synchronized multi-file IEEE, Springer LNCS, Synopsis, and Project Report packages directly for Overleaf.
"""


SECTION_06_RESULTS = r"""\section{Experimental Results and Evaluation}
\label{sec:results}
All experiments reported below were executed locally on Apple Silicon (arm64, Python~3.9.6, TensorFlow~2.20.0, PyTorch~2.8.0, scikit-learn~1.6.1) directly against the saved production artifacts and test dataset in \texttt{pro1/}.

\subsection{Dataset Composition and Model Specifications}
The active campus prototype dataset comprises 133 labeled hand-gesture images spanning five balanced classes. Table~\ref{tab:dataset_specs} details class counts, while Table~\ref{tab:model_specs} summarizes the parameter footprint and feature geometry of all deployed vision classifiers.

\begin{table}[htbp]
\caption{Dataset Class Counts and Dataset-Wide MobileNetV2 Metrics}
\label{tab:dataset_specs}
\centering
\begin{tabular}{@{}lcccc@{}}
\toprule
\textbf{Sign Class} & \textbf{Samples} & \textbf{Precision} & \textbf{Recall} & \textbf{F1-Score} \\
\midrule
\texttt{are} & 24 & 1.000 & 1.000 & 1.000 \\
\texttt{hello} & 20 & 1.000 & 1.000 & 1.000 \\
\texttt{how} & 26 & 1.000 & 1.000 & 1.000 \\
\texttt{world} & 37 & 1.000 & 1.000 & 1.000 \\
\texttt{you} & 26 & 1.000 & 1.000 & 1.000 \\
\midrule
\textbf{Total / Macro Avg.} & \textbf{133} & \textbf{1.000} & \textbf{1.000} & \textbf{1.000} \\
\bottomrule
\end{tabular}
\end{table}

\begin{table}[htbp]
\caption{Tri-Model Vision Architecture Specifications}
\label{tab:model_specs}
\centering
\begin{tabular}{@{}llll@{}}
\toprule
\textbf{Model} & \textbf{Input Representation} & \textbf{Complexity} & \textbf{Dataset Eval} \\
\midrule
TF MobileNetV2 & $224\times 224\times 3$ RGB & 2,340,293 params & 100.0\% (897.6\,ms) \\
PyTorch SignTinyResCNN & $64\times 64\times 3$ RGB & 154,909 params & $\sim$1.2\,ms / img \\
Random Forest (Image) & 112-D spatial+edge+hist & 120 trees & $\sim$2.7\,ms / img \\
Random Forest (Landmark) & 63-D wrist-norm pts & 100 trees & $<$1.0\,ms / frame \\
\bottomrule
\end{tabular}
\end{table}

\subsection{Dataset Evaluation, Confusion Matrix, and Latent Space}
Full batch evaluation of MobileNetV2 over all 133 images yielded \textbf{100.0\%} accuracy with \textbf{99.96\%} average top-1 confidence in \textbf{897.6\,ms} total execution time. The $5\times 5$ confusion matrix was strictly diagonal ($\operatorname{diag}(24, 20, 26, 37, 26)$) with zero off-diagonal confusions. Full-SVD PCA projection of the 1,280-D bottleneck embeddings explained \textbf{31.54\%} variance on PC1 and \textbf{11.16\%} on PC2 (\textbf{42.70\%} cumulative 2D variance), forming distinct geometric clusters suitable for Top-3 cosine nearest-neighbor inspection.

\subsection{Held-Out Test-Set Tri-Model Benchmark}
Table~\ref{tab:testset} presents verified predictions across all five held-out files in \texttt{pro1/test\_dataset/}, comparing TensorFlow MobileNetV2 (with $4\times$ TTA and Grad-CAM), PyTorch \texttt{SignTinyResCNN}, and the 120-tree Random Forest classifier.

\begin{table*}[htbp]
\caption{Held-Out Test Sample Consensus Across TensorFlow, PyTorch, and Random Forest}
\label{tab:testset}
\centering
\begin{tabular}{@{}llll@{}}
\toprule
\textbf{Test Input File} & \textbf{TF MobileNetV2 ($4\times$ TTA + XAI)} & \textbf{PyTorch SignTinyResCNN} & \textbf{scikit-learn RF (120 trees)} \\
\midrule
\texttt{2.jpg} & \texttt{how} (99.87\%, 350.6\,ms warm-up) & \texttt{you} (60.99\%, 1.2\,ms) & \texttt{how} (89.17\%, 2.71\,ms) \\
\texttt{4.jpg} & \texttt{world} (99.91\%, 112.5\,ms) & \texttt{world} (58.61\%, 1.2\,ms) & \texttt{world} (98.33\%, 2.74\,ms) \\
\texttt{6.jpg} & \texttt{hello} (99.99\%, 148.7\,ms) & \texttt{hello} (98.59\%, 1.2\,ms) & \texttt{hello} (96.67\%, 3.06\,ms) \\
\texttt{Screenshot 2025-07-26 130512.png} & \texttt{world} (83.71\%, 211.7\,ms) & \texttt{world} (62.63\%, 1.1\,ms) & \texttt{world} (55.00\%, 2.54\,ms) \\
\texttt{image.png} & \texttt{world} (99.88\%, 116.2\,ms) & \texttt{world} (85.17\%, 1.1\,ms) & \texttt{world} (91.67\%, 2.76\,ms) \\
\bottomrule
\end{tabular}
\end{table*}

Two insights emerge directly from Table~\ref{tab:testset}: (1) on \texttt{2.jpg}, where the lightweight $64\times 64$ PyTorch CNN mispredicts \texttt{you} (60.99\%), both MobileNetV2 (99.87\%) and Random Forest (89.17\%) agree on \texttt{how}, illustrating the protective value of multi-model consensus; (2) on the compressed screenshot sample, all three frameworks agree on \texttt{world} at lower confidence (55.0\%--83.71\%), triggering agentic confidence verification.

\subsection{FGSM Adversarial Robustness Sweep}
To quantify white-box vulnerability of the compact PyTorch model, we swept the FGSM perturbation radius $\varepsilon \in [0.005, 0.08]$ on held-out image \texttt{6.jpg} (clean prediction: \texttt{hello} at 98.59\% confidence). Table~\ref{tab:fgsm} and Fig.~\ref{fig:fgsm_plot} show that \texttt{SignTinyResCNN} resists small noise up to $\varepsilon = 0.01$ before undergoing rapid label inversion at $\varepsilon \ge 0.02$.

\begin{table}[htbp]
\caption{FGSM Robustness Sweep on \texttt{SignTinyResCNN} (\texttt{6.jpg}, Clean: \texttt{hello} 98.59\%)}
\label{tab:fgsm}
\centering
\begin{tabular}{@{}cccc@{}}
\toprule
\textbf{Epsilon ($\varepsilon$)} & \textbf{Adversarial Prediction} & \textbf{Adversarial Confidence} & \textbf{Robust?} \\
\midrule
0.005 & \texttt{hello} & 94.50\% & Yes \\
0.010 & \texttt{hello} & 83.62\% & Yes \\
0.020 & \texttt{you} & 42.07\% & No \\
0.040 & \texttt{are} & 53.02\% & No \\
0.080 & \texttt{how} & 99.96\% & No \\
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[htbp]
\centering
\begin{tikzpicture}
\begin{axis}[
    width=0.92\linewidth,
    height=4.8cm,
    xlabel={FGSM Perturbation Radius ($\varepsilon$)},
    ylabel={Confidence on \texttt{6.jpg} (\%)},
    xmin=0, xmax=0.085,
    ymin=30, ymax=105,
    grid=both,
    legend pos=south east,
    font=\footnotesize
]
\addplot[color=teal!80!black, mark=*, very thick] coordinates {
    (0.000, 98.59)
    (0.005, 94.50)
    (0.010, 83.62)
    (0.020, 42.07)
    (0.040, 53.02)
    (0.080, 99.96)
};
\addlegendentry{Top-1 Confidence (Flips at $\varepsilon \ge 0.02$)}
\end{axis}
\end{tikzpicture}
\caption{Top-1 confidence trajectory under FGSM perturbation ($\varepsilon \in [0, 0.08]$); predictions remain \texttt{hello} up to $\varepsilon = 0.01$ before inverting to alternate classes.}
\label{fig:fgsm_plot}
\end{figure}

\subsection{Security, Academic Integrity, and Placement Verification}
Live supply-chain verification confirmed \texttt{all\_verified = true} across all four tracked model and workflow SHA-256 digests. In Academic Integrity testing on sample manuscript prose, the Turnitin-style TF-IDF/5-gram similarity analyzer and academic paraphraser reduced measured corpus similarity from \textbf{58.3\%} to \textbf{0.0\%} and AI-pattern probability from \textbf{50.4\%} to \textbf{10.0\%}, while the Placement ATS engine verified structured skill matching, CGPA/backlog screening, and DCPD batch shortlisting.
"""


SECTION_07_CONCLUSION = r"""\section{Conclusion and Future Work}
\label{sec:conclusion}
HastaNet (SignSense AI) demonstrates how a compact 5-class sign-language model can be evolved into a transparent, resilient, and human-centered campus platform for Chandigarh University, Mohali. By combining MediaPipe hand-first localization with TensorFlow MobileNetV2, PyTorch \texttt{SignTinyResCNN}, and dual scikit-learn Random Forests, the system suppresses full-frame face leakage while preserving sub-2\,ms secondary verification and Grad-CAM visual auditability. Coupled with LangGraph agentic routing, trilingual English/Hindi/Punjabi campus workflows, MLOps drift monitors, FGSM and WAF security checks, a CU Placement ATS assistant, and Turnitin/Overleaf publishing tools, the platform provides an immediately runnable research and campus-service testbed.

\subsection{Limitations and Ethical Deployment Roadmap}
While dataset-wide accuracy reaches 100.0\% on the 133-image prototype corpus and strong cross-model agreement holds on held-out images, two constraints remain for campus-wide deployment: (1) the current trained model covers five static greeting/query tokens (\textit{are}, \textit{hello}, \textit{how}, \textit{world}, \textit{you}), whereas the Tap-to-Talk interface bridges 15 broader campus categories; and (2) dynamic multi-frame signs involving wrist trajectory require temporal sequence modeling beyond static hand crops. Planned work focuses on collecting consented multi-signer datasets across 15--20 CU campus vocabulary signs under varied lighting, adding lightweight landmark sequence heads, and conducting supervised pilot trials alongside human interpreters at university admissions and DCPD help counters.
"""


SECTION_08_APPENDIX = r"""\section{Code-to-Overleaf Integration Appendix}
\label{sec:appendix_code}
Every computational component described in this paper is directly linked inside the \texttt{code/} directory of this Overleaf bundle and synchronized with the GitHub repository (\url{__GITHUB_URL__}). Table~\ref{tab:code_map} indexes all synchronized implementation modules.

\begin{table}[htbp]
\caption{Synchronized Full-Project Code Files Linked in Overleaf (\texttt{code/})}
\label{tab:code_map}
\centering
\begin{tabular}{@{}ll@{}}
\toprule
\textbf{Path in Overleaf Project} & \textbf{System Role} \\
\midrule
\texttt{code/app.py} & Flask server, 30+ REST endpoints \\
\texttt{code/ml\_engine.py} & MobileNetV2, TTA, Grad-CAM, PCA, KNN \\
\texttt{code/pytorch\_engine.py} & \texttt{SignTinyResCNN} training \& FGSM attack \\
\texttt{code/hastanet\_engine.py} & Dual Random Forests, CU cards, consent loop \\
\texttt{code/agentic\_graph.py} & LangGraph \texttt{StateGraph} \& LangChain LCEL \\
\texttt{code/nlu\_engine.py} & TF-IDF intents, POS, NER, sentiment \\
\texttt{code/mlops\_engine.py} & Model registry, $p_{50}/p_{95}$, RGB drift \\
\texttt{code/cyber\_engine.py} & SHA-256 supply chain \& Regex WAF \\
\texttt{code/n8n\_bridge.py} & n8n webhook dispatcher \& workflow JSON \\
\texttt{code/academic\_engine.py} & Turnitin similarity \& AI paraphraser \\
\texttt{code/placement\_engine.py} & CU Placement ATS \& Mock Interview \\
\texttt{code/overleaf\_engine.py} & Modular LaTeX \& Overleaf ZIP publisher \\
\texttt{code/templates/index.html} & 10-section responsive studio UI \\
\texttt{code/static/script.js} & MediaPipe Hands, Touch ROI \& API client \\
\bottomrule
\end{tabular}
\end{table}

\subsection{Core Inference and Security Excerpts}
To keep manuscript compilation concise while preserving full reproducibility inside Overleaf, full source files remain directly editable in the \texttt{code/} folder and excerpts can be embedded via \texttt{\textbackslash lstinputlisting}. Listing~\ref{lst:fgsm} and Listing~\ref{lst:landmark} highlight key extracts from \texttt{code/pytorch\_engine.py} and \texttt{code/hastanet\_engine.py}.

\begin{lstlisting}[language=Python, caption={Selected PyTorch \texttt{SignTinyResCNN} Forward and FGSM Logic (\texttt{code/pytorch\_engine.py})}, label={lst:fgsm}, firstline=66, lastline=71]
code/pytorch_engine.py
\end{lstlisting}
"""


SYNOPSIS_WORKPLAN_SECTION = r"""\section{Implementation Plan, Software Stack, and Expected Outcomes}
\label{sec:synopsis_plan}
\subsection{Hardware and Software Environment}
\begin{itemize}
    \item \textbf{Core Frameworks:} Python 3.9, Flask 3.1.3, Gunicorn 23.0.0, TensorFlow 2.20.0 / Keras 3.10.0, PyTorch 2.8.0 / Torchvision 0.23.0, scikit-learn 1.6.1, Pillow 11.3.0, NumPy 2.0.2.
    \item \textbf{Agentic, NLU, and Academic Stack:} LangGraph 0.6.11, LangChain 0.3.30, n8n webhook automation, pypdf 6.21.4, and MediaPipe Hands JS (21 keypoints).
    \item \textbf{Deployment and Source Control:} GitHub (\url{__GITHUB_URL__}), Docker, Render (\texttt{render.yaml}), CI workflow, and Overleaf multi-file LaTeX synchronization.
\end{itemize}

\subsection{Six-Month Milestone Schedule}
\begin{table}[htbp]
\caption{Proposed Six-Month Development and Chandigarh University Pilot Plan}
\centering
\begin{tabular}{@{}clp{8.5cm}@{}}
\toprule
\textbf{Month} & \textbf{Phase} & \textbf{Deliverables \& Verification} \\
\midrule
1 & Requirement Discovery & Consult deaf/hard-of-hearing students, staff, and interpreters; finalize 15--20 CU campus signs and consent protocol. \\
2 & Data Collection & Capture consented multi-signer RGB and 21-keypoint MediaPipe landmark data across varied campus lighting. \\
3 & Tri-Model Training & Benchmark TensorFlow MobileNetV2, PyTorch \texttt{SignTinyResCNN}, and Random Forest classifiers with Grad-CAM checks. \\
4 & Desk \& Placement Build & Implement Sign-to-Text (EN/HI/PA), Tap-to-Talk, Staff Reply, Learn Signs, Placement ATS, and Turnitin/Overleaf studio. \\
5 & Campus Help-Desk Pilot & Trial deployment at Chandigarh University Admissions and DCPD desks under human-interpreter oversight. \\
6 & Evaluation \& Publication & Finalize usability feedback, IEEE/Springer manuscript submission, and complete B.E. project thesis defense. \\
\bottomrule
\end{tabular}
\end{table}

\subsection{Expected Outcomes}
An inclusive, accessible web system that reduces initial help-desk friction for deaf students, supports CU Mohali staff in learning everyday campus signs, protects fairness and model robustness via XAI and cybersecurity monitors, and provides a reproducible placement and academic publishing workbench.
"""


REPORT_FRONTMATTER = r"""\begin{titlepage}
    \centering
    \vspace*{1.0cm}
    {\LARGE\textbf{__UNIVERSITY__}\par}
    \vspace{0.3cm}
    {\large __DEPARTMENT__\par}
    \vspace{1.2cm}
    {\Large\textbf{A PROJECT REPORT ON}\par}
    \vspace{0.6cm}
    {\huge\textbf{__TITLE__}\par}
    \vspace{1.2cm}
    {\normalsize Submitted in partial fulfillment of the requirements for the award of the degree of\par}
    \vspace{0.2cm}
    {\large\textbf{Bachelor of Engineering in Computer Science \& Engineering}\par}
    \vspace{1.2cm}
    {\large Submitted by: \textbf{__AUTHORS__}\par}
    {\normalsize Affiliation / UID: __UID__ \\ Email: __EMAIL__\par}
    \vspace{0.8cm}
    {\normalsize Under the Guidance of: \textbf{__SUPERVISOR__}\par}
    \vfill
    {\small Source Repository: \url{__GITHUB_URL__}\par}
\end{titlepage}

\chapter*{Candidate's Declaration}
I hereby declare that the project work entitled \textit{``__TITLE__''} submitted to __UNIVERSITY__ is an authentic record of my original implementation carried out under the supervision of __SUPERVISOR__. All experimental metrics reported herein were measured directly against the deployed codebase.
\par\vspace{1.0cm}
\noindent\textbf{__AUTHORS__} \hfill __UID__

\chapter*{Certificate}
This is to certify that the project report entitled \textit{``__TITLE__''} is a bona fide work carried out by \textbf{__AUTHORS__} at __DEPARTMENT__, __UNIVERSITY__.
\par\vspace{1.0cm}
\noindent\textbf{__SUPERVISOR__} \hfill Head of Department

\chapter*{Acknowledgement}
I express sincere gratitude to my supervisor \textbf{__SUPERVISOR__}, faculty mentors at __DEPARTMENT__, and the Department of Career Planning and Development (DCPD) and accessibility community at Chandigarh University, Gharuan, Mohali, whose insights guided the campus desk, placement cell, and academic integrity modules of HastaNet.

\tableofcontents
\listoffigures
\listoftables
"""


README_OVERLEAF = r"""# HastaNet (SignSense AI) — Overleaf Multi-File Project

This directory is formatted for direct connection with Overleaf (`https://www.overleaf.com/project`).

## Master Documents (Choose any in Overleaf Menu -> Main document)
- `main_ieee.tex` — Complete IEEE Conference/Journal Research Paper (`IEEEtran`)
- `main_springer.tex` — Complete Springer LNCS Paper (`llncs` with safe auto-fallback)
- `main_synopsis.tex` — Chandigarh University Project Synopsis (`article`)
- `main_report.tex` — Complete Chandigarh University Project Report (`report`)

## Modular Structure (Separate Files)
- `sections/01_introduction.tex` through `sections/08_appendix_code.tex`
- `sections/synopsis_body.tex`
- `references.bib` — Complete BibTeX bibliography (16 references)
- `code/` — Full synchronized Python backend (`app.py`, `ml_engine.py`, `pytorch_engine.py`, `hastanet_engine.py`, `agentic_graph.py`, `nlu_engine.py`, `mlops_engine.py`, `cyber_engine.py`, `n8n_bridge.py`, `academic_engine.py`, `placement_engine.py`, `overleaf_engine.py`) and frontend (`templates/index.html`, `static/script.js`, `static/style.css`).

## How to Open in Overleaf
1. **1-Click Multi-File Bundle**: Upload `HastaNet_Overleaf_Complete.zip` in Overleaf (**New Project -> Upload Project**) or use the app's **Open Full Multi-File Project + Code in Overleaf** button.
2. **GitHub Sync**: In Overleaf, select **New Project -> Import from GitHub** and choose `Amritpal986/HastaNet-SignSense-AI` (use branch `overleaf-research` for root-level TeX layout, or branch `main` under `overleaf/`).
"""


def get_sections_dict(meta: Dict[str, str]) -> Dict[str, str]:
    """Return map of relative section paths inside overleaf/sections/ to rendered LaTeX."""
    github_url = meta["github_url"]
    sec08 = (
        SECTION_08_APPENDIX.replace("__GITHUB_URL__", github_url)
        .replace(
            r"""\begin{lstlisting}[language=Python, caption={Selected PyTorch \texttt{SignTinyResCNN} Forward and FGSM Logic (\texttt{code/pytorch\_engine.py})}, label={lst:fgsm}, firstline=66, lastline=71]
code/pytorch_engine.py
\end{lstlisting}""",
            r"""\lstinputlisting[language=Python, caption={PyTorch \texttt{SignTinyResCNN} Forward Architecture (\texttt{code/pytorch\_engine.py})}, label={lst:fgsm}, firstline=41, lastline=72]{code/pytorch_engine.py}
\lstinputlisting[language=Python, caption={Translation- and Scale-Invariant 63-D MediaPipe Normalization (\texttt{code/hastanet\_engine.py})}, label={lst:landmark}, firstline=270, lastline=280]{code/hastanet_engine.py}""",
        )
    )
    synopsis_extra = SYNOPSIS_WORKPLAN_SECTION.replace("__GITHUB_URL__", github_url)
    return {
        "sections/01_introduction.tex": SECTION_01_INTRO,
        "sections/02_literature_review.tex": SECTION_02_LITERATURE,
        "sections/03_system_architecture.tex": SECTION_03_ARCH,
        "sections/04_methodology_vision_xai.tex": SECTION_04_METHODOLOGY,
        "sections/05_agentic_mlops_security.tex": SECTION_05_AGENTIC,
        "sections/06_experimental_results.tex": SECTION_06_RESULTS,
        "sections/07_conclusion_future_work.tex": SECTION_07_CONCLUSION,
        "sections/08_appendix_code.tex": sec08,
        "sections/synopsis_extra.tex": synopsis_extra,
    }


def apply_meta(template: str, meta: Dict[str, str]) -> str:
    """Substitute metadata placeholders safely without touching LaTeX braces."""
    return (
        template.replace("__TITLE__", meta["title"])
        .replace("__AUTHORS__", meta["authors"])
        .replace("__UID__", meta["uid"])
        .replace("__DEPARTMENT__", meta["department"])
        .replace("__UNIVERSITY__", meta["university"])
        .replace("__EMAIL__", meta["email"])
        .replace("__SUPERVISOR__", meta["supervisor"])
        .replace("__GITHUB_URL__", meta["github_url"])
    )
