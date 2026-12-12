# Reliable Humanitarian Message Classification Across Unseen Natural Disasters

This MSDS 453 project studies how well NLP models classify humanitarian messages
from disaster events they have never seen. It compares a TF-IDF logistic
regression baseline with DistilBERT and evaluates confidence-based human review.

## Held-out results

The final HumAID test set pooled 7,595 messages from three events held out in
full: Cyclone Idai, the Puebla earthquake, and Hurricane Matthew. Macro-F1 uses
the same ten categories for each model.

| Model | Pooled macro-F1 |
|---|---:|
| DistilBERT (mean across three seeds) | 0.6703 |
| TF-IDF + logistic regression | 0.5946 |
| Majority-class reference | 0.0590 |

The frozen confidence thresholds deferred 17.5–18.2% of test messages to
simulated review at the nominal 20% setting across the three DistilBERT runs.
See the [data freeze](docs/data-freeze.md) for the event split and the
[held-out evidence guide](docs/study-evidence.md#held-out-aggregates) for the
evaluation outputs. The submitted notebook pins the
[implementation revision](https://github.com/Prathamesh18032/msds453-disaster-triage/tree/79d180b978f1d972f621b382c6483b3b200d2944).

## Quick start

Clone the public repository and run the file, link, and notebook checks with
Python 3 and Git:

```sh
git clone https://github.com/Prathamesh18032/msds453-disaster-triage.git
cd msds453-disaster-triage
python3 scripts/verify_repository.py
```

Follow the [Python 3.12 setup](docs/runtime-foundation.md#environment) to install
the pinned dependencies and run `make check` and `make test`. The test suite and
the [CPU evaluation walkthrough](docs/evaluation.md#cpu-walkthrough-with-invented-rows)
use synthetic data. The [Disaster Triage Desk](docs/triage-desk.md) demonstrates
manual routing and simulated handoffs with fictional messages. Automated
suggestions in the desk require the retained local model and confidence policy.

## Project layout

| Location | Purpose |
|---|---|
| `src/disaster_triage/` | Data preparation, training, evaluation, and the triage desk |
| `tests/` | Offline tests with synthetic fixtures |
| `configs/` | Synthetic configuration and gated research template |
| `notebooks/` | Runtime verification, training workflow, and evidence rendering |
| `scripts/` | Repository checks, notebook execution, and research handoff tools |

## Technical guides

- [Study design and evaluation contract](docs/execution-contract.md)
- [Data preparation and audit](docs/data-preparation.md)
- [Classical baselines](docs/classical-baselines.md) and [DistilBERT training](docs/transformer-execution.md)
- [Kaggle runtime setup](docs/kaggle-start-here.md)
- [Evidence notebooks, tables, and figures](docs/study-evidence.md)
- [Context-classification pilot](docs/context-pilot.md)

## Data and contributing

Research data, credentials, model weights, caches, and generated outputs
belong in ignored local storage. The [execution contract](docs/execution-contract.md)
documents the data terms, scientific policy, and prediction bundle format.
See [CONTRIBUTING.md](CONTRIBUTING.md) for the review workflow and validation
checks.
