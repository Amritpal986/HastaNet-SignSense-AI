import io
import re
import shutil
import zipfile
from pathlib import Path
from typing import Any, Dict, List

from overleaf_sections import (
    BIBTEX_REFERENCES,
    README_OVERLEAF,
    REPORT_FRONTMATTER,
    apply_meta,
    get_sections_dict,
)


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

ABSTRACT_TEXT = (
    r"Campus service counters such as admissions desks, central libraries, medical dispensaries, and "
    r"placement cells frequently experience communication delays when desk personnel are unfamiliar "
    r"with sign language. Moreover, naive full-frame convolutional classifiers trained on webcam crops "
    r"often attend to facial regions or background clutter rather than active finger articulation. "
    r"This work presents HastaNet (SignSense AI), a browser-accessible assistive platform developed for "
    r"Chandigarh University, Mohali. HastaNet pairs hand-first 21-keypoint MediaPipe hand localization "
    r"with a tri-model ensemble combining TensorFlow MobileNetV2 (2,340,293 parameters), a lightweight "
    r"PyTorch residual convolutional network SignTinyResCNN (154,909 parameters), and dual scikit-learn "
    r"Random Forests (120-tree 112-D spatial-edge image descriptors and 100-tree 63-D wrist-normalized "
    r"landmarks). For transparent deployment, the platform integrates Grad-CAM spatial attention maps, "
    r"normalized Shannon entropy gating, 2D PCA cosine nearest-neighbor inspection, a stateful LangGraph "
    r"and LangChain orchestration hub, trilingual English/Hindi/Punjabi workflows across four campus desk "
    r"screens, MLOps drift tracking, SHA-256 supply-chain verification, FGSM adversarial testing, a "
    r"Placement ATS assistant, and Turnitin/Overleaf publishing tools. Evaluated on our 133-image "
    r"5-class prototype dataset (\textit{are}, \textit{hello}, \textit{how}, \textit{world}, \textit{you}), "
    r"MobileNetV2 achieves 100.0\% batch accuracy (99.96\% mean confidence, 42.70\% cumulative 2D PCA variance), "
    r"while PyTorch infers in $\sim$1.2\,ms and FGSM stress tests confirm robustness up to $\varepsilon = 0.01$."
)


SHARED_LISTINGS_SETUP = r"""\lstset{
  basicstyle=\ttfamily\scriptsize,
  breaklines=true,
  frame=single,
  numbers=left,
  numberstyle=\tiny\color{gray},
  keywordstyle=\color{blue!75!black}\bfseries,
  commentstyle=\color{teal!60!black}\itshape,
  stringstyle=\color{purple!70!black}
}
\pgfplotsset{compat=1.18}
\usetikzlibrary{arrows.meta,positioning}"""


def _merge_meta(meta: Dict[str, Any] = None) -> Dict[str, str]:
    merged = dict(DEFAULT_META)
    if meta:
        for k, v in meta.items():
            if isinstance(v, str) and v.strip():
                merged[k] = v.strip()
    return merged


def generate_main_ieee(meta: Dict[str, str]) -> str:
    tpl = r"""\documentclass[conference]{IEEEtran}
\IEEEoverridecommandlockouts
\usepackage{cite}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{graphicx}
\usepackage{textcomp}
\usepackage{xcolor}
\usepackage{booktabs}
\usepackage{listings}
\usepackage{tikz}
\usepackage{pgfplots}
\usepackage{hyperref}

__LISTINGS_SETUP__

\begin{document}

\title{__TITLE__}

\author{\IEEEauthorblockN{__AUTHORS__}
\IEEEauthorblockA{\textit{__DEPARTMENT__} \\
\textit{__UNIVERSITY__}\\
__EMAIL__ \;|\; \url{__GITHUB_URL__}}
}

\maketitle

\begin{abstract}
__ABSTRACT__
\end{abstract}

\begin{IEEEkeywords}
Sign Language Recognition, MediaPipe Hands, MobileNetV2, PyTorch, Random Forest, Explainable AI, Grad-CAM, LangGraph, FGSM, Assistive Technology
\end{IEEEkeywords}

\input{sections/01_introduction}
\input{sections/02_literature_review}
\input{sections/03_system_architecture}
\input{sections/04_methodology_vision_xai}
\input{sections/05_agentic_mlops_security}
\input{sections/06_experimental_results}
\input{sections/07_conclusion_future_work}
\appendix
\input{sections/08_appendix_code}

\bibliographystyle{IEEEtran}
\bibliography{references}

\end{document}
"""
    return apply_meta(
        tpl.replace("__LISTINGS_SETUP__", SHARED_LISTINGS_SETUP).replace("__ABSTRACT__", ABSTRACT_TEXT),
        meta,
    )


def generate_main_springer(meta: Dict[str, str]) -> str:
    tpl = r"""\newif\ifsprinllncs
\IfFileExists{llncs.cls}{%
  \sprinllncstrue
  \documentclass[runningheads]{llncs}
}{%
  \sprinllncsfalse
  \documentclass[11pt,a4paper]{article}
  \usepackage[margin=0.95in]{geometry}
  \providecommand{\keywords}[1]{\par\smallskip\noindent\textbf{Keywords:} #1}
}
\usepackage{graphicx}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{xcolor}
\usepackage{listings}
\usepackage{tikz}
\usepackage{pgfplots}
\usepackage{hyperref}

__LISTINGS_SETUP__

\begin{document}

\title{__TITLE__}
\ifsprinllncs
  \titlerunning{HastaNet: Inclusive Campus Sign Intelligence}
  \author{__AUTHORS__}
  \authorrunning{__AUTHORS__}
  \institute{__DEPARTMENT__, __UNIVERSITY__\\
  \email{__EMAIL__}\\
  \url{__GITHUB_URL__}}
\else
  \author{__AUTHORS__ \\ \small __DEPARTMENT__, __UNIVERSITY__ \\ \small \texttt{__EMAIL__} \;|\; \url{__GITHUB_URL__}}
  \date{}
\fi

\maketitle

\begin{abstract}
__ABSTRACT__
\keywords{Sign Language Recognition \and MediaPipe Hands \and MobileNetV2 \and Random Forest \and Explainable AI \and LangGraph \and Assistive Computing.}
\end{abstract}

\input{sections/01_introduction}
\input{sections/02_literature_review}
\input{sections/03_system_architecture}
\input{sections/04_methodology_vision_xai}
\input{sections/05_agentic_mlops_security}
\input{sections/06_experimental_results}
\input{sections/07_conclusion_future_work}
\appendix
\input{sections/08_appendix_code}

\ifsprinllncs
  \bibliographystyle{splncs04}
\else
  \bibliographystyle{IEEEtran}
\fi
\bibliography{references}

\end{document}
"""
    return apply_meta(
        tpl.replace("__LISTINGS_SETUP__", SHARED_LISTINGS_SETUP).replace("__ABSTRACT__", ABSTRACT_TEXT),
        meta,
    )


def generate_main_synopsis(meta: Dict[str, str]) -> str:
    tpl = r"""\documentclass[12pt,a4paper]{article}
\usepackage[margin=0.95in]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{xcolor}
\usepackage{listings}
\usepackage{tikz}
\usepackage{pgfplots}
\usepackage{hyperref}

__LISTINGS_SETUP__

\begin{document}

\begin{center}
    {\Large\textbf{PROJECT SYNOPSIS}}\\[0.35cm]
    {\LARGE\textbf{__TITLE__}}\\[0.35cm]
    {\normalsize Submitted in partial fulfillment of the requirements for the Degree of Bachelor of Engineering in Computer Science \& Engineering}\\[0.3cm]
    \textbf{Submitted by:} __AUTHORS__ (__UID__) \\
    \textbf{Department:} __DEPARTMENT__ \\
    \textbf{University:} __UNIVERSITY__ \\
    \textbf{Supervisor:} __SUPERVISOR__ \;|\; \textbf{Email:} __EMAIL__ \\
    \textbf{Repository:} \url{__GITHUB_URL__}
\end{center}

\hrule
\vspace{0.35cm}

\begin{abstract}
__ABSTRACT__
\end{abstract}

\tableofcontents
\newpage

\input{sections/01_introduction}
\input{sections/02_literature_review}
\input{sections/03_system_architecture}
\input{sections/04_methodology_vision_xai}
\input{sections/05_agentic_mlops_security}
\input{sections/06_experimental_results}
\input{sections/synopsis_extra}
\input{sections/07_conclusion_future_work}

\bibliographystyle{IEEEtran}
\bibliography{references}

\end{document}
"""
    return apply_meta(
        tpl.replace("__LISTINGS_SETUP__", SHARED_LISTINGS_SETUP).replace("__ABSTRACT__", ABSTRACT_TEXT),
        meta,
    )


def generate_main_report(meta: Dict[str, str]) -> str:
    tpl = r"""\documentclass[12pt,a4paper]{report}
\usepackage[margin=1.0in]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{xcolor}
\usepackage{listings}
\usepackage{tikz}
\usepackage{pgfplots}
\usepackage{hyperref}

__LISTINGS_SETUP__

\begin{document}

__FRONTMATTER__

\begin{abstract}
__ABSTRACT__
\end{abstract}

\chapter{Problem Context and Research Motivation}
\input{sections/01_introduction}

\chapter{Literature Survey}
\input{sections/02_literature_review}

\chapter{System Architecture and API Engineering}
\input{sections/03_system_architecture}

\chapter{Hand-First Vision, Tri-Model Ensemble, and Explainability}
\input{sections/04_methodology_vision_xai}

\chapter{Agentic AI, MLOps, Cybersecurity, Placement, and Overleaf Publishing}
\input{sections/05_agentic_mlops_security}

\chapter{Experimental Evaluation and Results}
\input{sections/06_experimental_results}

\chapter{Conclusion and Campus Deployment Roadmap}
\input{sections/07_conclusion_future_work}

\appendix
\chapter{Synchronized Full-Project Source Code}
\input{sections/08_appendix_code}

\bibliographystyle{IEEEtran}
\bibliography{references}

\end{document}
"""
    return apply_meta(
        tpl.replace("__LISTINGS_SETUP__", SHARED_LISTINGS_SETUP)
        .replace("__FRONTMATTER__", REPORT_FRONTMATTER)
        .replace("__ABSTRACT__", ABSTRACT_TEXT),
        meta,
    )


def build_standalone_tex(main_tex: str, sections: Dict[str, str]) -> str:
    """Inline \\input{sections/...} and embed references.bib so 1-click Overleaf POST compiles cleanly."""
    result = main_tex
    for rel_path, content in sections.items():
        stem = rel_path[:-4] if rel_path.endswith(".tex") else rel_path
        clean_content = re.sub(
            r"\\lstinputlisting\[.*?\]\{[^}]+\}",
            r"\\noindent\\textit{[Full file available inside the Overleaf multi-file ZIP / GitHub repository under \\texttt{code/}.]}",
            content,
            flags=re.DOTALL,
        )
        result = result.replace(f"\\input{{{stem}}}", clean_content).replace(f"\\input{{{rel_path}}}", clean_content)

    bib_block = (
        "\\begin{filecontents*}{references.bib}\n"
        + BIBTEX_REFERENCES.strip()
        + "\n\\end{filecontents*}\n\n"
    )
    return bib_block + result


class OverleafEngine:
    """Manages modular Overleaf LaTeX papers, synchronized project code, and ZIP bundles."""

    CODE_FILES: List[str] = [
        "app.py",
        "ml_engine.py",
        "pytorch_engine.py",
        "hastanet_engine.py",
        "agentic_graph.py",
        "nlu_engine.py",
        "mlops_engine.py",
        "cyber_engine.py",
        "n8n_bridge.py",
        "academic_engine.py",
        "placement_engine.py",
        "overleaf_engine.py",
        "overleaf_sections.py",
        "requirements.txt",
        "templates/index.html",
        "static/script.js",
        "static/style.css",
        "n8n_workflows/signsense_n8n_workflow.json",
    ]

    def __init__(self, overleaf_dir: Path, project_code_dir: Path = None):
        self.overleaf_dir = overleaf_dir
        self.project_code_dir = project_code_dir or (overleaf_dir.parent / "UI_Sign_project")
        self.overleaf_dir.mkdir(parents=True, exist_ok=True)
        self.sync_static_files()

    def generate_all(self, meta: Dict[str, Any] = None) -> Dict[str, str]:
        m = _merge_meta(meta)
        sections = get_sections_dict(m)
        mains = {
            "ieee": generate_main_ieee(m),
            "springer": generate_main_springer(m),
            "synopsis": generate_main_synopsis(m),
            "report": generate_main_report(m),
        }
        docs: Dict[str, str] = {
            "ieee": build_standalone_tex(mains["ieee"], sections),
            "springer": build_standalone_tex(mains["springer"], sections),
            "synopsis": build_standalone_tex(mains["synopsis"], sections),
            "report": build_standalone_tex(mains["report"], sections),
            "references": BIBTEX_REFERENCES,
            "readme": README_OVERLEAF,
            "main_ieee": mains["ieee"],
            "main_springer": mains["springer"],
            "main_synopsis": mains["synopsis"],
            "main_report": mains["report"],
        }
        for rel_path, content in sections.items():
            docs[rel_path] = content
        return docs

    def list_code_files(self) -> Dict[str, str]:
        out: Dict[str, str] = {}
        for rel in self.CODE_FILES:
            src = self.project_code_dir / rel
            if src.is_file():
                out[f"code/{rel}"] = src.read_text(encoding="utf-8", errors="replace")
        return out

    def sync_code_directory(self) -> List[str]:
        code_root = self.overleaf_dir / "code"
        synced: List[str] = []
        for rel in self.CODE_FILES:
            src = self.project_code_dir / rel
            if src.is_file():
                dst = code_root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                synced.append(f"code/{rel}")
        return synced

    def sync_static_files(self, meta: Dict[str, Any] = None) -> Dict[str, str]:
        m = _merge_meta(meta)
        sections = get_sections_dict(m)
        written: Dict[str, str] = {}

        top_files = {
            "main_ieee.tex": generate_main_ieee(m),
            "main_springer.tex": generate_main_springer(m),
            "main_synopsis.tex": generate_main_synopsis(m),
            "main_report.tex": generate_main_report(m),
            "references.bib": BIBTEX_REFERENCES,
            "README_OVERLEAF.md": README_OVERLEAF,
        }
        # Clean legacy single-file drafts if present so Overleaf directory stays cleanly modular
        for legacy in ("ieee_paper.tex", "springer_lncs_paper.tex", "synopsis.tex", "project_report.tex"):
            lp = self.overleaf_dir / legacy
            if lp.is_file():
                lp.unlink()

        for filename, content in {**top_files, **sections}.items():
            target = self.overleaf_dir / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            written[filename] = content

        self.sync_code_directory()

        # Also refresh the complete multi-file Overleaf bundle for GitHub raw snip_uri launch
        bundle_path = self.overleaf_dir / "HastaNet_Overleaf_Complete.zip"
        bundle_path.write_bytes(self.build_zip_bundle("all", m))
        return written

    def build_zip_bundle(self, doc_type: str, meta: Dict[str, Any] = None) -> bytes:
        m = _merge_meta(meta)
        sections = get_sections_dict(m)
        mains = {
            "ieee": generate_main_ieee(m),
            "springer": generate_main_springer(m),
            "synopsis": generate_main_synopsis(m),
            "report": generate_main_report(m),
        }
        if doc_type not in mains and doc_type != "all":
            raise ValueError(f"Unknown LaTeX template: {doc_type}")

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            if doc_type == "all":
                zf.writestr("main_ieee.tex", mains["ieee"])
                zf.writestr("main_springer.tex", mains["springer"])
                zf.writestr("main_synopsis.tex", mains["synopsis"])
                zf.writestr("main_report.tex", mains["report"])
            else:
                zf.writestr("main.tex", mains[doc_type])
            for rel_path, sec_tex in sections.items():
                zf.writestr(rel_path, sec_tex)
            zf.writestr("references.bib", BIBTEX_REFERENCES)
            zf.writestr("README_OVERLEAF.md", README_OVERLEAF)
            for code_rel, code_text in self.list_code_files().items():
                zf.writestr(code_rel, code_text)
        return buf.getvalue()
