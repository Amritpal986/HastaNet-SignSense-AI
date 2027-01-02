# HastaNet (SignSense AI) — Overleaf Multi-File Project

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
