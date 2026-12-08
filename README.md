# California Housing Price Prediction Service

End-to-end machine learning pipeline and FastAPI inference microservice trained on OpenML dataset `43939` (California Housing, target: `median_house_value`).

## 1. Environment Setup & Dependency Installation

Create a virtual environment and install pinned dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
