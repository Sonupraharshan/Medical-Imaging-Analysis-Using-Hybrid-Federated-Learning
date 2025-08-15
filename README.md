# Medical Imaging Analysis Using Hybrid Federated Learning

Step-by-step project scaffold for FL / CFL / QFL experiments.

## Setup

1. Create and activate venv
   python -m venv .venv
   source .venv/bin/activate
2. Install deps
   pip install -r requirements.txt

## Basic commands

- Run baseline federated training (toy test, no dataset required):
  python src/experiments/run_fl.py

## Data

Put raw dataset files under data/raw/. Processed data will be written into data/processed/.
