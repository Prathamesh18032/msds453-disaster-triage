# DistilBERT context follow-up

The local CPU pilot tests whether a model starting from the accepted seed-42,
epoch-3 checkpoint can distinguish plausible incident reports from explicit
fiction, drills, retractions and quotations. The course desk and holdout remain
under their existing workflow and training cutoff. Pilot data, weights and
results live under ignored `artifacts/context/<experiment>/`.

## Prepare and review

Use a new experiment identity for each planned comparison. Each role file is a
JSON object with a `role` and a `pairs` array. Every pair has a unique scenario
`id`, a `kind`, and two `messages` with `text` and a `label` from the package's
ten categories. The `observed` role uses two one-message scenarios with the
`observed` kind. Keep the exact previously seen examples in that role.

| Input | Required contents |
|---|---|
| `train.json` | 200 pairs (100 fiction, 40 drill, 40 retraction, 20 quotation) |
| `selection.json` | 50 pairs (25 fiction, 10 drill, 10 retraction, 5 quotation) |
| `diagnostics.json` | 10 request/offer pairs and 10 token-limit correction pairs |
| `observed.json` | Two previously observed fiction checks |
| `final-inventory.json` | Scenario IDs, kinds, and normalized message hashes for 50 new pairs in the selection proportions |

Each contrast pair contains one explicitly non-humanitarian message and one
plausible report with its applicable category. Group related scenarios and
paraphrases within a single role. Give Priya the shuffled, unlabeled
`review/Priya-blind-final.csv` only for independent labeling. Use the draft key
after her labels are returned to reconcile disagreements and write `final.json`.
Keep model predictions out of the labeling process.

```sh
disaster-triage context prepare --root . --experiment context-pilot-v1 --draft
```

Draft preparation checks the private role inventories and fixes a 2,000-row
sample from the original training inventory. It includes all 140 missing/found
rows and samples the other labels proportionally by event with deterministic
seed-42 ordering. It prints only counts and the sample digest.

Prathamesh reviews the development labels and scenario grouping. Record his
review in canonical `review.json` with fields `reviewer` (`Prathamesh`), `date`
(ISO date), `scenario_groups_reviewed` (`true`) and `approved_files` (name to
canonical digest for `train.json`, `selection.json`, `diagnostics.json` and
`observed.json`). The package's `provenance.save_json` and
`evaluation_lock.digest` produce the canonical JSON bytes and digests.
After approval, run `prepare` again without `--draft` and retain its manifest
digest independently.

## Train and lock

Pass the printed SHA-256 as `--manifest-sha256` on every subsequent command.

```sh
disaster-triage context validate --experiment context-pilot-v1 --manifest-sha256 "$manifest"
disaster-triage context train --experiment context-pilot-v1 --manifest-sha256 "$manifest" --run control
disaster-triage context train --experiment context-pilot-v1 --manifest-sha256 "$manifest" --run context200
disaster-triage context train --experiment context-pilot-v1 --manifest-sha256 "$manifest" --run context400
disaster-triage context evaluate --experiment context-pilot-v1 --manifest-sha256 "$manifest" --stage select
```

Each run restarts from the accepted parent with fresh AdamW state, constant
learning rate 1e-5, FP32 computation, 128-token preprocessing, and 300
optimizer updates. Two batches of eight make each update. Loss weights use
each run's own training frequencies. The 200 new messages are a deterministic
half of the pairs in each scenario kind. The first 20 updates are timed and
checkpointed. The forecast reserves the remaining declared runs with a 25%
margin. The separate four-hour ledger includes training and evaluation.
Reissue the same command to resume a checkpointed interruption. If the process
was killed before it closed its ledger entry, reconcile that entry from the
saved timestamps and progress before resuming.

If selection yields a winner, retain its selection digest and run:

```sh
disaster-triage context train --experiment context-pilot-v1 --manifest-sha256 "$manifest" \
  --run repeat --selection-sha256 "$selection"
disaster-triage context evaluate --experiment context-pilot-v1 --manifest-sha256 "$manifest" \
  --stage lock --selection-sha256 "$selection"
```

Selection checks the original 6,376-message model-selection role first, then
compares fully correct pairs with the parent and the original-data control.
The lock records the seed-43 consistency check and the seed-42 candidate's
temperature and threshold. Temperature uses 2,129 original calibration
messages. The nominal 20% threshold uses a different 2,121-message role.
Retain the candidate lock digest independently. [Temperature scaling](https://proceedings.mlr.press/v70/guo17a.html)

## Run the final challenge

Write Priya's submitted labels as canonical `final-independent-labels.json`, an
object mapping the 100 blind CSV message IDs to categories. With the reconciled
`final.json`, record `final-seal.json` with `reviewer` (`Priya`), `reconciler`
(`Prathamesh`), `date` (ISO date), `independent` (`true`), `manifest_sha256`,
`challenge_sha256` and `independent_labels_sha256`. Use exact canonical file
digests. The challenge must match the scenario inventory committed in the main
manifest. Scoring reads the challenge only after it has verified the candidate
lock and the final seal.

```sh
disaster-triage context evaluate --experiment context-pilot-v1 --manifest-sha256 "$manifest" \
  --stage final --lock-sha256 "$candidate_lock" --final-seal-sha256 "$final_seal"
```

The aggregate acceptance compares fiction false alerts, fully correct pairs,
exact-category recall on plausible reports, and new incident misses. The
10-point false-alert gate applies to the 25 fiction scenarios. The report also
shows the other scenario types and the pooled false-alert rate. It includes
paired bootstrap intervals, per-class original-role scores, request/offer errors
in both directions, and the additional review load imposed by truncation. The
paired challenge tests sensitivity to the wording of the invented scenarios.
Its composition is set by design. [Contrast sets](https://aclanthology.org/2020.findings-emnlp.117/)

A passing candidate yields a private bundle and SHA-256. Start the opt-in preview
on a second loopback port using the same pinned local tokenizer assets.

```sh
disaster-triage demo serve --root . --port 8766 \
  --candidate artifacts/context/context-pilot-v1/candidate-bundle --candidate-sha256 "$bundle"
```

The desk identifies the active model and sends all truncated messages to
**Needs a closer look** in the candidate preview. The full message and
coordinator confirmation stay available. If the adoption gates fail, retain the
current desk and use the selection errors for any later labeling.
