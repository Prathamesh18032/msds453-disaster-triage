# Disaster message triage across unseen events

When a flood update mentions both volunteers serving meals and families running
out of water, which team should see it first? This MSDS 453 project tests how
well NLP models sort disaster messages into ten humanitarian categories.

[Research results](docs/results.md) · [Triage Desk](#disaster-triage-desk) · [Quick start](#quick-start)

## Key findings

- We tested both models on **7,595 messages from three unseen disasters**.
  Holding out entire events tests whether the models can handle new contexts.
- **0.6703 macro-F1** was DistilBERT’s average across three training seeds.
  Macro-F1 gives rare categories such as missing people the same weight as common ones.
- DistilBERT outperformed the TF-IDF baseline by **7.57 percentage points**
  on pooled macro-F1 and led on every event.
- **17.5–18.2%** of messages went to simulated review at the nominal 20% setting.

## Model comparison

![Pooled macro-F1 across three held-out disasters. DistilBERT averaged 0.6703, logistic regression scored 0.5946 and the majority reference scored 0.0590.](docs/assets/model-comparison.svg)

| Model | Pooled macro-F1 |
|---|---:|
| DistilBERT (three-seed mean) | **0.6703** |
| TF-IDF + logistic regression | 0.5946 |
| Majority-class reference | 0.0590 |

## Disaster Triage Desk

In the fictional Riverbend drill, the model predicts volunteer activity with
90.6% confidence. The coordinator spots the water request, changes the category
and selects Relief & Shelter for a simulated handoff.

[![Riverbend inbox with two of twelve messages flagged for review. The coordinator changes the model’s rescue suggestion to Requests or urgent needs.](docs/assets/triage-desk.png)](docs/assets/triage-desk.png)

[Run the offline drill](docs/triage-desk.md) manually. Automated suggestions
require the privately retained model and confidence policy.

## Practical impact and limits

Confidence can help coordinators decide what to inspect first. Even above the
review threshold, the seed-42 model misclassified **54 requests**. This offline
prototype has no field validation or measured impact on response times.

## Detailed results

[Compare disasters and seeds](docs/results.md) · [Explore classification errors](docs/results.md#where-the-model-struggled) · [Inspect the confusion matrix](docs/results.md#confusion-matrix)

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

## Data, citation and contributing

The study uses [HumAID v1.0](https://crisisnlp.qcri.org/humaid_dataset.html),
event set 1. See the [event split](docs/data-freeze.md) and the
[held-out evidence guide](docs/study-evidence.md#held-out-aggregates).
The submitted notebook pins the
[implementation revision](https://github.com/Prathamesh18032/msds453-disaster-triage/tree/79d180b978f1d972f621b382c6483b3b200d2944).

Alam, Firoj, Umair Qazi, Muhammad Imran, and Ferda Ofli. 2021.
[HumAID: Human-Annotated Disaster Incidents Data from Twitter with Deep Learning Benchmarks](https://doi.org/10.1609/icwsm.v15i1.18116).
*Proceedings of the International AAAI Conference on Web and Social Media* 15 (1), 933–942.

Research data, credentials, model weights, caches, and generated outputs
belong in ignored local storage. The [execution contract](docs/execution-contract.md)
documents the data terms, scientific policy, and prediction bundle format.
See [CONTRIBUTING.md](CONTRIBUTING.md) for the review workflow and validation
checks.
