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

## Guarded context trial

Use the separate local port to compare the frozen candidate with the approved
course desk. The guarded preview adds a confirmation check before changing a
humanitarian suggestion to **Non-humanitarian**. It also sends truncated
messages to **Needs a closer look**. The coordinator still confirms each
simulated handoff.

The retained private bundle under
`artifacts/context/context-retention-v2/guarded-trial-bundle/` contains the
matched checkpoint, confirmation model, calibrated policy, selection lock and
aggregate trial result. It also requires the approved baseline and pinned
tokenizer assets described above.

```sh
.venv/bin/python -m disaster_triage demo serve --root . --port 8766 \
  --candidate artifacts/context/context-retention-v2/guarded-trial-bundle \
  --candidate-sha256 0f881fc902c77c9b7654b081e289d7f14e0196029b97596b43e29615d8f6bdae
```

Open [the guarded desk](http://127.0.0.1:8766/), where the header reads
**DistilBERT · Guarded context**. To compare the two, open both desks and
use **New message** to classify this invented report in each.

> From the director's shot list for the feature: floodwater swept two cyclists
> into a barrier and one was injured. Everyone in the scene is an actor.

The course desk suggests **Injuries and fatalities**. The guarded desk suggests
**Non-humanitarian** and flags the message for closer review.

> Breaking at the film set: a real flood swept a crew member into a barrier.
> Paramedics are treating the crew member for a head injury.

The guarded desk suggests **Injuries and fatalities** on this separate
invented report. Both movie messages that prompted the study still received
the casualty suggestion in the guarded trial. On the assistant-adjudicated
challenge, false fiction alerts fell from 25/25 to 6/25. These comparisons
cover invented messages.

## Explicit context review preview

On port 8767, try the guarded bundle with `--review-context`. This adds
a review option for explicit story descriptions backed by the bundle's
confirmation model. The form labels a changed suggestion **Non-humanitarian**
and describes the fictional framing. When the text also describes a possible
real incident, the form asks the coordinator to resolve the context before
routing.

```sh
.venv/bin/python -m disaster_triage demo serve --root . --port 8767 \
  --candidate artifacts/context/context-retention-v2/guarded-trial-bundle \
  --candidate-sha256 0f881fc902c77c9b7654b081e289d7f14e0196029b97596b43e29615d8f6bdae \
  --review-context
```

Open [the context review desk](http://127.0.0.1:8767/). Try a clear story
description such as “The evacuation was depicted in a movie. I hope the
families find shelter in the next episode.” Compare with a report of a real
flood forcing evacuations while a film crew was nearby.

This preview uses the frozen weights. The context rules were checked on
invented spot checks and the original development texts. The guarded
challenge numbers above describe the port 8766 model.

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
