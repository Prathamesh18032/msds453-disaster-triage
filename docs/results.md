# How well does triage transfer to unseen disasters?

[Project overview](../README.md) · [Error analysis](#where-the-model-struggled) · [Confusion matrix](#confusion-matrix) · [Simulated review](#what-the-review-queue-missed)

**DistilBERT outperformed TF-IDF with logistic regression on all three disasters.**
The largest practical concern was distinguishing a request for help from a
report of help already under way. Across three runs, that distinction accounted
for more than half of all missed requests.

## Performance by disaster

Each model classified the same [held-out HumAID messages](data-freeze.md).
Macro-F1 averages the F1 scores of ten categories, giving each equal weight.
The pooled score uses all messages together. The last two columns give the
DistilBERT mean and sample standard deviation (SD) across seeds.

| Event | Messages | TF-IDF + LR | DistilBERT | SD |
|---|---:|---:|---:|---:|
| Cyclone Idai | 3,933 | 0.5649 | **0.6495** | 0.0034 |
| Puebla earthquake | 2,008 | 0.4761 | **0.5476** | 0.0053 |
| Hurricane Matthew | 1,654 | 0.6053 | **0.6528** | 0.0044 |
| **Pooled** | **7,595** | **0.5946** | **0.6703** | **0.0026** |

### Why the event ranking changes

Puebla had no examples of displacement or missing people. Matthew had no
missing-person examples. Under the fixed ten-category rule, an absent category
contributes zero to macro-F1 even when the model never predicts it.

As an **exploratory comparison**, we averaged DistilBERT’s F1 over the eight
categories represented in all three events, using the same predictions.

| Event | Primary · 10 categories | Exploratory · 8 shared categories |
|---|---:|---:|
| Cyclone Idai | 0.6495 | 0.6565 |
| Puebla earthquake | 0.5476 | 0.6845 |
| Hurricane Matthew | 0.6528 | 0.7018 |

Puebla moved ahead of Idai on the shared categories. The mix of labels
therefore matters when interpreting which disaster was hardest to classify.

## Variation across training seeds

| DistilBERT training seed | Pooled macro-F1 |
|---|---:|
| 42 | 0.6726 |
| 43 | 0.6675 |
| 44 | 0.6707 |
| **Mean** | **0.6703** |
| **Sample standard deviation** | **0.0026** |

The runs varied little on these same messages. The sample standard deviation
describes training variability. Three seeds cannot establish statistical
significance or tell us how much performance will vary on future disasters.

## Where the model struggled

### Asking for help or reporting that help arrived?

Of 257 annotated requests, logistic regression identified 111 (**43.2% recall**).
DistilBERT identified 156–158 (**60.7–61.5% recall**). The gain came with
more false alarms. DistilBERT incorrectly labeled 184–204 other messages
as requests per run, compared with 158 for logistic regression.

| Seed | Requests missed | Of those, labeled rescue |
|---|---:|---:|
| 42 | 99 | 62 |
| 43 | 101 | 58 |
| 44 | 99 | 62 |

A message can describe ongoing relief work and an unmet need in the same
sentence. A single category forces a choice between the two. The
[fictional Riverbend example](../README.md#disaster-triage-desk) illustrates
why a coordinator might prioritize the need.

### Two other difficult distinctions

- **Missing people and casualties.** All 19 missing or found cases came from
  Idai. Seed 42 correctly identified 11 and assigned four to injuries or
  fatalities. With so few cases, one prediction changes recall by 5.3 percentage
  points. The other events offer no evidence about recall for this category.
- **Non-humanitarian and other relevant information.** Seed 42 classified
  58 of 194 non-humanitarian messages as other relevant information. In the
  reverse direction, it classified 90 of 844 as non-humanitarian. Short updates
  may leave their connection to the disaster unclear.

### What a closer review suggested

A [targeted review](study-evidence.md#private-error-review) examined 12 errors
involving requests and 12 involving missing or found people, all from seed 42.
It included both missed cases and false alarms.

| Reviewer assessment | Cases |
|---|---:|
| Overlapping labels | 11 |
| Clear model error | 8 |
| Additional context needed | 3 |
| Apparent annotation disagreement | 2 |
| **Total** | **24** |

Overlap was the most frequent assessment in this sample. These observations
suggest possible explanations. The sampling design cannot estimate how often
each explanation applies across the test set.

## Confusion matrix

Seed 42 was the original screening run and powers the [offline Desk](triage-desk.md).
This diagnostic covers its predictions for all 7,595 messages before review.
The headline comparison averages all three runs.

Read across a row to see where messages with that actual label went. The
diagonal gives recall. For example, **61.5%** of requests kept their label and
**24.1%** went to rescue, volunteering or donations.

[![Seed-42 confusion matrix. Recall ranges from 39.2% for non-humanitarian messages to 95.0% for injuries and fatalities. A text breakdown follows.](assets/confusion-matrix.svg)](assets/confusion-matrix.svg)

[Open the full-size matrix](assets/confusion-matrix.svg)

<details>
<summary>Read the percentages by category</summary>

Each entry starts with the actual category and message count, followed by
predictions from most to least frequent. Omitted predictions have zero cases.
Rescue includes volunteering and donations. Rounding can affect totals.

- **Advice (160)** — 61.9% advice, 12.5% other relevant information, 10.0% rescue, 5.6% injuries or fatalities, 4.4% infrastructure damage, 1.9% non-humanitarian, 1.9% requests, 1.3% sympathy, 0.6% displacement.
- **Displacement (95)** — 78.9% displacement, 6.3% injuries or fatalities, 5.3% other relevant information, 3.2% rescue, 2.1% sympathy, 1.1% advice, 1.1% infrastructure damage, 1.1% missing or found people, 1.1% requests.
- **Infrastructure damage (698)** — 78.9% infrastructure damage, 8.0% other relevant information, 3.7% rescue, 3.2% injuries or fatalities, 3.0% sympathy, 1.0% non-humanitarian, 1.0% requests, 0.6% advice, 0.6% displacement.
- **Injuries or fatalities (911)** — 95.0% injuries or fatalities, 1.5% rescue, 1.3% sympathy, 0.9% infrastructure damage, 0.4% other relevant information, 0.3% non-humanitarian, 0.2% requests, 0.1% advice, 0.1% displacement, 0.1% missing or found people.
- **Missing or found people (19)** — 57.9% missing or found people, 21.1% injuries or fatalities, 10.5% infrastructure damage, 5.3% rescue, 5.3% sympathy.
- **Non-humanitarian (194)** — 39.2% non-humanitarian, 29.9% other relevant information, 11.3% rescue, 6.2% sympathy, 5.2% infrastructure damage, 3.1% requests, 2.6% injuries or fatalities, 2.1% advice, 0.5% displacement.
- **Other relevant information (844)** — 46.3% other relevant information, 15.6% rescue, 10.7% non-humanitarian, 6.9% advice, 6.5% sympathy, 5.9% infrastructure damage, 3.4% injuries or fatalities, 3.2% requests, 1.2% displacement, 0.2% missing or found people.
- **Requests (257)** — 61.5% requests, 24.1% rescue, 4.3% sympathy, 3.5% other relevant information, 1.9% infrastructure damage, 1.9% non-humanitarian, 1.2% displacement, 0.8% advice, 0.8% injuries or fatalities.
- **Rescue (3,177)** — 87.4% rescue, 3.7% requests, 3.5% other relevant information, 3.0% sympathy, 0.5% displacement, 0.5% infrastructure damage, 0.5% injuries or fatalities, 0.5% non-humanitarian, 0.3% advice, 0.2% missing or found people.
- **Sympathy (1,240)** — 88.1% sympathy, 5.0% rescue, 2.6% requests, 1.4% injuries or fatalities, 1.2% other relevant information, 0.8% infrastructure damage, 0.6% non-humanitarian, 0.3% advice, 0.1% displacement.

</details>

## What the review queue missed

The confidence thresholds were set before testing to flag roughly 20% of
messages. Across the three runs, **17.5–18.2%** actually entered simulated
review. For seed 42, the queue contained **1,327 messages**, including
**68 of the 257 requests**.

| Outcome for an annotated request | Seed 42 |
|---|---:|
| Flagged for review | 68 |
| Correctly classified above the review threshold | 135 |
| Misclassified above the review threshold | 54 |
| **Total requests** | **257** |

A coordinator who checked only the queue would miss those 54 errors.
The simulation measured which cases the policy flagged. It did not establish
whether reviewers would correct them, save time or improve relief outcomes.

---

[Evaluation protocol](evaluation.md#locked-held-out-campaign) · [Aggregate evidence guide](study-evidence.md#held-out-aggregates) · [HumAID citation and data terms](../README.md#data-citation-and-contributing)
