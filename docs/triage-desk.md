# Disaster Triage Desk

The Riverbend Flood Drill demonstrates model-assisted routing for a relief
coordinator. It runs the saved seed-42, epoch-3 DistilBERT checkpoint on invented
English messages and applies that run's accepted Slice 8 confidence policy.
A coordinator can inspect each suggestion, change the category or destination,
and confirm a simulated handoff.

## Run locally

From the implementation checkout, use the pinned Python 3.12 environment
described in the [runtime guide](runtime-foundation.md).

```sh
.venv/bin/python -m disaster_triage demo serve --root . --port 8765
```

Open [the local desk](http://127.0.0.1:8765/). An installed copy of the package also
exposes `disaster-triage demo serve --root . --port 8765`. Start it on the laptop
before presenting to verify that the desk reports **Model ready**.

The local root supplies the retained Slice 8 selection, readiness, inference and
policy records under `artifacts/evaluation/slice-8-2026-11-22/`, the selected
training config and checkpoint under `artifacts/transformer/`, and the pinned
DistilBERT snapshot under `.cache/huggingface/hub/`. The server reads those
assets from the implementation root and verifies their digests before use.
Keep them private. The app can also serve a fictional scenario photo as
`artifacts/demo/scene.jpg`. The bundled header works without the image.

The **Model unavailable** state keeps the drill available for manual routing.
Restore the expected local assets and restart the server to enable live
prediction. Classifier requests and operator choices stay on this computer.
Browser refresh starts a new session.

## Present the drill

1. Open the desk and load the Riverbend inbox. The 12 examples are invented.
2. Open **Needs a closer look** and inspect the original wording alongside
   the calibrated category suggestion. Check **All messages** for every item.
3. Forward the community shelter's drinking-water request to **Relief &
   Shelter**. Then enter this invented example and run live inference.

   > Volunteers are serving meals at the gym, but families by the levee still
   > need drinking water.

   The saved model suggests **Rescue, volunteers, or donations**. Set the
   coordinator's category to **Requests or urgent needs** and forward to
   **Relief & Shelter**. Show the handoff receipt and use **Undo**.
4. Open **Study evidence** and explain how the frozen confidence policy flags
   some cases for closer review. The study figures describe the historical
   holdout. The live counters describe the current drill.

A suggestion is a text category. The coordinator decides how to route the
message and whether to verify a report. An operator exercise comparing manual
and model-assisted sorting would measure any difference in workload.
