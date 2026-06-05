# BrainTumor-Agent

BrainTumor-Agent is a research-oriented brain tumor imaging assistant built on YOLOv8 segmentation and agent-based tool orchestration. The system integrates local tumor segmentation, quantitative image metrics, structured auxiliary reporting, case-memory management, model metric summaries, and desktop/web interaction interfaces.

## Medical Disclaimer

This system is only for medical imaging assistance, research demos, and teaching. It cannot replace professional diagnosis, treatment advice, pathology, or clinical decision making.

## System Capabilities

- `agent/brain_tumor_agent.py`: routes user requests and calls tools.
- `tools/tumor_detector.py`: YOLOv8 detection/segmentation tool.
- `tools/image_metrics.py`: extracts image size, box area, mask area, and ratios.
- `tools/report_generator.py`: builds structured auxiliary reports.
- `tools/case_memory.py`: stores analyzed cases in SQLite.
- `tools/model_evaluator.py`: reads saved training metrics from `plots/training_metrics.csv`.
- `app/gui_agent.py`: independent Agent GUI. The original `gui.py` is kept.
- `main_agent.py`: command line Agent demo.
- `backend/main.py`: FastAPI backend for the Web version.
- `frontend/`: React/Vite frontend for browser-based demos.

## Project Structure

```text
BrainTumor-Agent/
  agent/
  tools/
  app/
  backend/
  frontend/
  data/
  reports/
  saved_models3_predict/
  dataset/ or datasets/
  plots/
  config.py
  main_agent.py
  detect.py
  train2.py
  evaluate_and_plot.py
  .env.example
```

## Setup

Install the core dependencies:

```bash
pip install ultralytics pyqt5 qdarkstyle pillow numpy matplotlib scikit-learn openai python-dotenv
```

Install Web backend dependencies:

```bash
pip install -r backend/requirements.txt
```

Install frontend dependencies:

```bash
cd frontend
npm install
```

Optional frontend API configuration:

```bash
cd frontend
copy .env.example .env
```

Copy the environment template:

```powershell
Copy-Item .env.example .env
```

Edit `.env`:

```env
BRAIN_TUMOR_MODEL_PATH=saved_models3_predict/best_model2.pt
BRAIN_TUMOR_DATASET_ROOT=datasets/dataset2
BRAIN_TUMOR_CONF=0.25
BRAIN_TUMOR_IOU=0.5
BRAIN_TUMOR_DEVICE=cpu
BRAIN_TUMOR_TASK=segment

OPENAI_API_KEY=
OPENAI_BASE_URL=https://api.deepseek.com
OPENAI_MODEL=deepseek-chat
```

`OPENAI_API_KEY` is optional. Without it, the Agent still performs local YOLO detection, report generation, case saving, and history queries.

## Dataset And Training Notes

The default dataset root is controlled by `BRAIN_TUMOR_DATASET_ROOT` and points to `datasets/dataset2`.
`train2.py` resolves relative paths from the project root, so it can be launched from another working directory without losing the dataset.

The training script automatically uses the first available validation split among:

```text
valid/
val/
test/
```

It writes the generated YOLO data config to `BRAIN_TUMOR_DATA_YAML` / `brain_tumor.yaml`.
The checked-in `brain_tumor.yaml` is aligned with this repository and the four classes:

```text
glioma, meningioma, pituitary, no_tumor
```

## Run The Agent GUI

```bash
python app/gui_agent.py
```

Main workflow:

1. Upload an MRI image.
2. Click `Run Agent Analysis`.
3. Review detection image and structured metrics.
4. Click `Save` to persist the case.
5. Use recent cases to inspect saved history.
6. Click `Metrics` to show saved training metrics.

## Run The Agent CLI

```bash
python main_agent.py --image dataset/train/images/00054_145.jpg
```

Save a case after analysis:

```bash
python main_agent.py --image dataset/train/images/00054_145.jpg --save
```

Ask for history:

```bash
python main_agent.py --ask "query recent cases"
```

## Run The FastAPI + React Web App

Start the backend:

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

If you use the `yolov8` conda environment on this machine, run:

```powershell
.\run_backend_yolov8.ps1
```

Start the frontend in another terminal:

```bash
cd frontend
npm run dev
```

Or run:

```powershell
.\run_frontend.ps1
```

Open:

```text
http://127.0.0.1:5173
```

Web features:

- MRI image upload.
- Agent analysis through FastAPI.
- Detection image rendering in browser.
- Structured tumor metrics panel.
- Agent report and chat panel.
- Case saving and recent case history.
- Model metric summary.

## Troubleshooting

- If Chinese text looks garbled in PowerShell output, read files with UTF-8, for example `Get-Content -Encoding UTF8 README.md`. The project source files are UTF-8.
- If backend startup fails with `Model file not found`, check `BRAIN_TUMOR_MODEL_PATH` in `.env` and confirm the `.pt` file exists.
- If training loads the wrong dataset, check `BRAIN_TUMOR_DATASET_ROOT` and regenerate `brain_tumor.yaml` safely with `python train2.py --prepare-only --skip-clean`.
- If the LLM provider is unavailable, the Agent now falls back to the local YOLO report instead of failing the whole image analysis.

## Project Summary

This project implements a brain tumor imaging assistance system based on YOLOv8 segmentation and LLM-compatible tool orchestration. It encapsulates tumor segmentation, image metric extraction, structured report generation, training-metric summarization, and SQLite case-memory management as modular tools. The system supports automatic MRI image analysis, case persistence, historical case queries, and assistant-style result explanation through command-line, PyQt, FastAPI, and React interfaces.
