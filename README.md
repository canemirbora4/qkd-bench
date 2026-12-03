# qkd-bench

A test bed for benchmarking ML attack detectors for BB84 QKD, built on
[SeQUeNCe](https://github.com/sequence-toolbox/SeQUeNCe) 1.3.1.

Can Emir Bora, Göksel Deniz Çelik, Boğaziçi University.
Advisor: Prof. Dr. Fatih Alagöz.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
python experiments/demo_dataset.py --out data/demo --jobs 8
```
