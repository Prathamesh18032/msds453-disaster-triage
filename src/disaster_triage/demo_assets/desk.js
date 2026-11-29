"use strict";

const destinations = {
  relief: "Relief & Shelter",
  infrastructure: "Infrastructure",
  welfare: "People & Welfare",
  donations: "Volunteers & Supplies",
  information: "Information Desk",
};
const categories = {
  caution_and_advice: ["Caution and advice", "information"],
  displaced_people_and_evacuations: ["Displacement and evacuation", "relief"],
  infrastructure_and_utility_damage: ["Infrastructure and utilities", "infrastructure"],
  injured_or_dead_people: ["Injuries and fatalities", "welfare"],
  missing_or_found_people: ["Missing or found people", "welfare"],
  not_humanitarian: ["Non-humanitarian", "information"],
  other_relevant_information: ["Other relevant information", "information"],
  requests_or_urgent_needs: ["Requests or urgent needs", "relief"],
  rescue_volunteering_or_donation_effort: ["Rescue, volunteers, or donations", "donations"],
  sympathy_and_support: ["Sympathy and support", "information"],
};
const exercises = [
  ["Community update", "The community shelter is almost out of drinking water. Please send bottles before morning."],
  ["Volunteer post", "Our neighborhood group has 40 clean blankets to donate. We can deliver them to the Riverbend relief team this afternoon."],
  ["Public works update", "The power lines are down across the west bridge. Crews have closed the road."],
  ["Community update", "Volunteers are serving meals at the gym, but families by the levee still need drinking water."],
  ["Shelter update", "Families from the low-lying blocks are being evacuated to the civic hall. The first bus is leaving the library car park."],
  ["Public notice", "Stay off flooded roads and follow the marked detour past the community college. Turn around if you see water over the road."],
  ["Community update", "Has anyone seen my neighbor since the flood? Our building evacuated this morning and we still cannot reach her."],
  ["Community update", "Thinking of everyone affected by the Riverbend floods. Sending strength to the families and the relief crews."],
  ["Public works update", "The water treatment plant has lost power. The utility crew says service is interrupted in the south neighborhood."],
  ["Shelter update", "The school gym is open for evacuees from the low-lying blocks. Bring a change of clothes if you have one."],
  ["Community update", "Can someone get medicine to the shelter? Several families left their prescriptions behind when they evacuated."],
  ["Volunteer post", "We have six volunteers and two vans available to help move donated supplies to the community hall."],
];
const queueLabels = {
  all: "Fictional reports from Riverbend",
  unclassified: "Messages awaiting a model suggestion",
  review: "Messages flagged for extra review",
  forwarded: "Handoffs within the exercise",
};
const percent = new Intl.NumberFormat(undefined, {style: "percent", maximumFractionDigits: 1});
const clock = new Intl.DateTimeFormat(undefined, {hour: "numeric", minute: "2-digit"});

const byId = id => document.getElementById(id);
const search = byId("search");
const categoryFilter = byId("category-filter");
const list = byId("messages");
const inspector = byId("inspector");
const compose = byId("compose-dialog");
const forward = byId("forward-dialog");
const reset = byId("reset-dialog");
const messageText = byId("message-text");
const queueButtons = [...document.querySelectorAll("[data-queue]")];
const destinationButtons = Object.entries(destinations).map(([key, label]) => {
  const control = button("", "queue-button destination-button", () => selectQueue(`desk:${key}`));
  control.dataset.queue = `desk:${key}`;
  control.setAttribute("aria-pressed", "false");
  const mark = element("span", "destination-mark");
  mark.setAttribute("aria-hidden", "true");
  const count = element("span", "queue-count", "0");
  count.dataset.count = key;
  control.append(mark, element("span", "destination-label", label), count);
  return control;
});
byId("destination-queues").append(...destinationButtons);
queueButtons.push(...destinationButtons);

let items;
let nextId;
let selectedId;
let queue = "all";
let availableLabels = Object.keys(categories);
let ready = false;
let busy = false;
let pendingForward = null;
let toastUndo = null;
let activity;

function createItem(source, text, prediction = null) {
  return {
    id: nextId++,
    source,
    text,
    exercise: source !== "Entered in exercise",
    prediction,
    category: prediction?.category ?? null,
    desk: prediction ? categories[prediction.category][1] : null,
    handoff: null,
  };
}

function resetExercise() {
  nextId = 1;
  activity = [];
  items = exercises.map(([source, text]) => createItem(source, text));
  selectedId = items[0].id;
  queue = "all";
  search.value = "";
  categoryFilter.value = "";
  messageText.value = "";
  updateCharacterCount();
  byId("toast").hidden = true;
  render();
}

function element(tag, classes, text) {
  const node = document.createElement(tag);
  if (classes) node.className = classes;
  if (text !== undefined) node.textContent = text;
  return node;
}

function button(text, classes, action) {
  const node = element("button", classes, text);
  node.type = "button";
  node.addEventListener("click", action);
  return node;
}

function displayId(id) {
  return `RB-${String(id).padStart(3, "0")}`;
}

function status(item) {
  if (item.handoff) return ["Forwarded", "pill-forwarded"];
  if (!item.prediction) return ["Unclassified", ""];
  if (item.prediction.needs_review) return ["Needs review", "pill-review"];
  return ["Ready for decision", ""];
}

function countQueues() {
  return {
    all: items.length,
    unclassified: items.filter(item => !item.prediction).length,
    review: items.filter(item => item.prediction?.needs_review && !item.handoff).length,
    forwarded: items.filter(item => item.handoff).length,
    ...Object.fromEntries(Object.keys(destinations).map(key => [
      `desk:${key}`, items.filter(item => item.handoff?.desk === key).length,
    ])),
  };
}

function filteredItems() {
  const query = search.value.trim().toLocaleLowerCase();
  return items.filter(item => {
    const matchesQueue = queue === "all" ||
      (queue === "review" && item.prediction?.needs_review && !item.handoff) ||
      (queue === "unclassified" && !item.prediction) ||
      (queue === "forwarded" && item.handoff) ||
      (queue.startsWith("desk:") && item.handoff?.desk === queue.slice(5));
    const category = item.category;
    const name = category ? categories[category][0] : "";
    const matchesSearch = !query || [item.text, item.source, displayId(item.id), name]
      .some(value => value.toLocaleLowerCase().includes(query));
    return matchesQueue && matchesSearch && (!categoryFilter.value || category === categoryFilter.value);
  });
}

function renderList(animatedIds = []) {
  const oldScroll = list.scrollTop;
  const focusedId = document.activeElement?.dataset?.messageId;
  const visible = filteredItems();
  byId("list-count").textContent = `${visible.length} ${visible.length === 1 ? "message" : "messages"}`;
  const rows = visible.map(item => {
    const li = element("li", animatedIds.includes(item.id) ? "animated-row" : "");
    const row = button("", "message-row", () => {
      selectedId = item.id;
      renderList();
      renderInspector();
      if (matchMedia("(max-width: 720px)").matches) focusDetails();
    });
    row.dataset.messageId = item.id;
    if (item.id === selectedId) row.setAttribute("aria-current", "true");

    const heading = element("span", "row-head");
    heading.append(element("span", "", item.source), element("span", "row-id", displayId(item.id)));
    const [statusText, statusClass] = status(item);
    const footer = element("span", "row-footer");
    footer.append(element("span", `pill ${statusClass}`, statusText));
    if (item.category) footer.append(element("span", "pill pill-category", categories[item.category][0]));
    row.append(heading, element("span", "row-text", item.text), footer);
    li.append(row);
    return li;
  });
  list.replaceChildren(...rows);
  if (!rows.length) list.append(element("li", "empty-state", "No messages match these filters."));
  list.scrollTop = oldScroll;
  if (focusedId) {
    [...list.querySelectorAll("button")].find(row => row.dataset.messageId === focusedId)
      ?.focus({preventScroll: true});
  }
}

function options(select, entries, selected) {
  for (const [value, label] of entries) {
    const option = element("option", "", label);
    option.value = value;
    option.selected = value === selected;
    select.append(option);
  }
}

function decisionSelect(label, values, selected) {
  const field = element("label", "decision-field");
  const select = element("select", "decision-select");
  options(select, values, selected);
  field.append(element("span", "", label), select);
  return [field, select];
}

function showForward(item) {
  pendingForward = item.id;
  byId("forward-summary").textContent =
    `Forward ${displayId(item.id)} to ${destinations[item.desk]} as “${categories[item.category][0]}”?`;
  forward.showModal();
}

function renderInspector(animateHandoff = false) {
  const item = items.find(candidate => candidate.id === selectedId);
  if (!item) {
    inspector.replaceChildren(element("p", "empty-state", "Select a message to review."));
    return;
  }

  const heading = element("div", "detail-heading");
  const headingText = element("div");
  const headingLabel = element("h2", "", "Message details");
  headingLabel.id = "detail-heading";
  headingLabel.tabIndex = -1;
  headingText.append(headingLabel, element("p", "detail-meta", `${displayId(item.id)} · ${item.source}`));
  const [statusText, statusClass] = status(item);
  heading.append(headingText, element("span", `pill ${statusClass}`, statusText));
  const original = element("blockquote", "original", item.text);
  const back = button("Back to inbox", "button button-light back-to-inbox", () => {
    const inboxHeading = byId("inbox-heading");
    inboxHeading.focus({preventScroll: true});
    inboxHeading.scrollIntoView({block: "start", behavior: reducedMotion() ? "instant" : "smooth"});
  });
  inspector.replaceChildren(heading, back, original);

  const prediction = item.prediction;
  const suggestion = element("section", "suggestion");
  suggestion.append(element("h3", "",
    prediction?.context_reason === "fiction_context" ? "Context suggestion" : "Model suggestion"));
  if (!prediction) {
    const note = ready
      ? "Classify this message or choose its category manually."
      : "Choose a category and a desk to route this message manually.";
    suggestion.append(element("p", "suggestion-note", note));
    if (ready && !item.handoff) {
      const controls = element("div", "forward-controls");
      const classify = button("Classify selected message", "button button-light", () => classifyInbox([item]));
      classify.disabled = busy;
      controls.append(classify);
      suggestion.append(controls);
    }
  } else {
    suggestion.append(element("p", "suggestion-category", categories[prediction.category][0]));
    if (prediction.confidence !== null) {
      const confidence = element("div", "confidence");
      const confidenceLabel = element("div", "confidence-label");
      confidenceLabel.append(element("span", "", "Calibrated category confidence"), element("strong", "", percent.format(prediction.confidence)));
      const bar = element("progress");
      bar.max = 1;
      bar.value = prediction.confidence;
      bar.setAttribute("aria-label", "Calibrated category confidence");
      confidence.append(confidenceLabel, bar);
      suggestion.append(confidence);
    }
    if (prediction.needs_review) {
      let note = prediction.truncated ? "Read the full message before deciding."
        : "Below the review threshold. Read the full message before deciding.";
      if (prediction.context_reason === "fiction_context") {
        note = "Explicit fictional framing. Confirm the category before routing.";
      } else if (prediction.context_reason === "context_unclear") {
        note = "Check whether this describes a story or a real incident before deciding.";
      }
      suggestion.append(element("p", "review-note", note));
    }
    if (prediction.truncated) suggestion.append(element("p", "suggestion-note", "The model processed a truncated version of this message."));
  }
  inspector.append(suggestion);

  if (item.handoff) {
    const routed = element("section", animateHandoff ? "handoff handoff-animated" : "handoff");
    routed.append(
      element("strong", "", `Forwarded to ${destinations[item.handoff.desk]}`),
      element("p", "", `${categories[item.handoff.category][0]} · ${clock.format(item.handoff.at)}`),
      element("p", "", "Simulated handoff"),
      button("Undo handoff", "button button-light", () => undo(item.id)),
    );
    inspector.append(routed);
    return;
  }

  const decision = element("section", "decision");
  decision.append(element("h3", "", "Coordinator decision"));
  const [categoryField, categoryChoice] = decisionSelect(
    "Confirmed category", [["", "Choose a category"], ...availableLabels.map(key => [key, categories[key][0]])], item.category ?? "",
  );
  const [deskField, deskChoice] = decisionSelect(
    "Destination", [["", "Choose a desk"], ...Object.entries(destinations)], item.desk ?? "",
  );
  const controls = element("div", "forward-controls");
  const forwardButton = button("Review and forward", "button button-primary", () => showForward(item));
  forwardButton.id = "forward-selected";
  const syncDecision = () => { forwardButton.disabled = !item.category || !item.desk || busy; };
  categoryChoice.addEventListener("change", () => {
    item.category = categoryChoice.value || null;
    item.desk = item.category ? categories[item.category][1] : null;
    deskChoice.value = item.desk ?? "";
    syncDecision();
    renderList();
  });
  deskChoice.addEventListener("change", () => {
    item.desk = deskChoice.value || null;
    syncDecision();
  });
  syncDecision();
  controls.append(forwardButton, element("small", "", "Simulated handoff"));
  decision.append(categoryField, deskField, controls);
  inspector.append(decision);
}

function syncControls() {
  const run = byId("run-exercise");
  const remaining = items.some(item => item.exercise && !item.prediction && !item.handoff);
  run.disabled = !ready || busy || !remaining;
  run.textContent = busy ? "Classifying…" : remaining ? "Run exercise triage" : "Exercise classified";
  byId("submit-message").disabled = busy;
  byId("submit-message").textContent = busy ? "Classifying…" : ready ? "Classify message" : "Add without classification";
  byId("open-reset").disabled = busy;
  byId("open-compose").disabled = busy;
  byId("inference-indicator").hidden = !busy;
  compose.querySelectorAll("[data-close]").forEach(control => { control.disabled = busy; });
}

function render(animatedIds = [], animateHandoff = false) {
  const counts = countQueues();
  byId("total-count").textContent = counts.all;
  byId("review-count").textContent = counts.review;
  byId("forwarded-count").textContent = counts.forwarded;
  byId("inbox-context").textContent = queueLabels[queue] ?? `Handoffs for ${destinations[queue.slice(5)]}`;
  queueButtons.forEach(control => {
    control.setAttribute("aria-pressed", String(control.dataset.queue === queue));
    control.querySelector("[data-count]").textContent = counts[control.dataset.queue];
  });
  syncControls();
  renderList(animatedIds);
  renderInspector(animateHandoff);
  renderActivity();
}

function renderActivity() {
  const receipts = activity.slice(0, 3).map(({id, type, desk, at}) => {
    const receipt = element("li", "activity-row");
    const badge = element("span", `pill ${type === "Forwarded" ? "pill-forwarded" : ""}`, type);
    const jump = button(displayId(id), "activity-link", () => {
      const item = items.find(candidate => candidate.id === id);
      selectedId = id;
      search.value = "";
      categoryFilter.value = "";
      selectQueue(item?.handoff ? `desk:${item.handoff.desk}` : "all");
      byId("detail-heading")?.focus();
    });
    const time = element("time", "", clock.format(at));
    time.dateTime = at.toISOString();
    receipt.append(badge, jump, element("span", "activity-desk", destinations[desk]), time);
    return receipt;
  });
  if (!receipts.length) receipts.push(element("li", "activity-empty", "No handoffs yet."));
  byId("handoff-activity").replaceChildren(...receipts);
}

function notify(message, undoId = null) {
  toastUndo = undoId;
  byId("announcement").textContent = message;
  byId("toast-text").textContent = message;
  byId("toast-undo").hidden = undoId === null;
  byId("toast").hidden = false;
}

function showServiceError(message) {
  byId("service-error-text").textContent = message;
  byId("service-error").hidden = false;
}

async function request(path, config = {}) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 30000);
  try {
    const response = await fetch(path, {...config, signal: controller.signal});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "The local model could not complete the request.");
    return data;
  } finally {
    clearTimeout(timer);
  }
}

async function checkModel() {
  const state = byId("model-state");
  const statusText = byId("model-status");
  const retry = byId("retry-model");
  retry.disabled = true;
  state.dataset.state = "connecting";
  statusText.textContent = "Connecting to model";
  try {
    const data = await request("/api/status");
    if (!data.ready) throw new Error(data.error || "The local model is unavailable.");
    if (data.labels) {
      if (data.labels.length !== Object.keys(categories).length ||
          new Set(data.labels).size !== data.labels.length ||
          data.labels.some(label => !Object.hasOwn(categories, label))) {
        throw new Error("The loaded model’s categories do not match this exercise.");
      }
      availableLabels = data.labels;
    }
    ready = true;
    state.dataset.state = "ready";
    statusText.textContent = "Model ready";
    if (typeof data.model === "string") {
      state.title = data.model;
      if (data.model !== "DistilBERT · Seed 42") statusText.textContent = data.model;
    }
    byId("service-error").hidden = true;
    const oldFilter = categoryFilter.value;
    categoryFilter.replaceChildren();
    options(categoryFilter, [["", "All categories"], ...availableLabels.map(key => [key, categories[key][0]])], oldFilter);
  } catch (error) {
    ready = false;
    state.dataset.state = "error";
    statusText.textContent = "Model unavailable";
    const detail = error.name === "TypeError" || error.name === "AbortError"
      ? "Start the local demo server, then check the model again."
      : error.message;
    showServiceError(detail);
  } finally {
    retry.disabled = false;
    render();
  }
}

function validPrediction(result) {
  if (!result || !availableLabels.includes(result.category) ||
      typeof result.needs_review !== "boolean" || typeof result.truncated !== "boolean") return false;
  const scored = Number.isFinite(result.confidence) && result.confidence >= 0 && result.confidence <= 1;
  if (result.context_reason === "fiction_context") {
    return result.needs_review && result.category === "not_humanitarian" && result.confidence === null;
  }
  if (result.context_reason === "context_unclear") return result.needs_review && scored;
  return result.context_reason === undefined && scored;
}

async function predict(messages) {
  const data = await request("/api/predict", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({messages}),
  });
  if (!Array.isArray(data.predictions) || data.predictions.length !== messages.length ||
      data.predictions.some(result => !validPrediction(result))) {
    throw new Error("The local model did not return a complete set of predictions. Try again.");
  }
  return data.predictions;
}

function setPrediction(item, prediction) {
  item.prediction = prediction;
  item.category ??= prediction.category;
  item.desk ??= categories[item.category][1];
}

function errorMessage(error) {
  return error.name === "TypeError" || error.name === "AbortError"
    ? "The local model did not respond. Check the connection and try again."
    : error.message;
}

async function classifyInbox(batch, focusInbox = false) {
  const pending = batch.filter(item => !item.handoff && !item.prediction);
  if (!ready || busy || !pending.length) return;
  busy = true;
  render();
  let classified = [];
  try {
    const predictions = await predict(pending.map(item => item.text));
    predictions.forEach((prediction, index) => setPrediction(pending[index], prediction));
    selectedId = pending.find(item => item.id === selectedId)?.id ?? pending[0].id;
    classified = pending.map(item => item.id);
    if (queue === "unclassified") queue = "all";
    byId("service-error").hidden = true;
    notify(`${pending.length} ${pending.length === 1 ? "message" : "messages"} classified. Review the suggested categories.`);
  } catch (error) {
    showServiceError(errorMessage(error));
  } finally {
    busy = false;
    render(classified);
    if (classified.length) {
      if (focusInbox) byId("inbox-heading").focus();
      else focusDetails();
    }
  }
}

function updateCharacterCount() {
  byId("character-count").textContent = `${messageText.value.length} of 600 characters`;
}

function composeError(message) {
  const error = byId("compose-error");
  error.textContent = message;
  error.hidden = !message;
}

function focusDetails() {
  byId("detail-heading")?.focus({preventScroll: true});
  if (matchMedia("(max-width: 720px)").matches) {
    inspector.scrollIntoView({block: "start", behavior: reducedMotion() ? "instant" : "smooth"});
  }
}

function reducedMotion() {
  return matchMedia("(prefers-reduced-motion: reduce)").matches;
}

function celebrateHandoff(start, desk) {
  if (reducedMotion()) return;
  const metric = byId("forwarded-count").parentElement;
  metric.classList.remove("updated");
  requestAnimationFrame(() => metric.classList.add("updated"));

  const target = destinationButtons.find(control => control.dataset.queue === `desk:${desk}`);
  target?.classList.remove("receiving");
  requestAnimationFrame(() => target?.classList.add("receiving"));
  const end = target?.querySelector("[data-count]").getBoundingClientRect()
    ?? byId("forwarded-count").getBoundingClientRect();
  if (!start || end.bottom <= 0 || end.top >= innerHeight) return;
  const x = start.left + start.width / 2 - 14;
  const y = start.top + start.height / 2 - 14;
  const dx = end.left + end.width / 2 - 14 - x;
  const dy = end.top + end.height / 2 - 14 - y;
  const dot = element("span", "route-flight", "✓");
  dot.setAttribute("aria-hidden", "true");
  dot.style.left = `${x}px`;
  dot.style.top = `${y}px`;
  document.body.append(dot);
  const animation = dot.animate([
    {transform: "scale(.66)", opacity: 0},
    {transform: `translate(${dx * .5}px, ${dy * .28 - 20}px) scale(1.05)`, opacity: 1, offset: .5},
    {transform: `translate(${dx}px, ${dy}px) scale(.48)`, opacity: .35},
  ], {duration: 520, easing: "cubic-bezier(.22,.7,.33,1)"});
  animation.finished.then(() => dot.remove(), () => dot.remove());
}

function undo(id) {
  const item = items.find(candidate => candidate.id === id);
  if (!item?.handoff) return;
  activity.unshift({id, type: "Undone", desk: item.handoff.desk, at: new Date()});
  item.handoff = null;
  selectedId = id;
  if (queue === "forwarded" || queue.startsWith("desk:")) queue = "all";
  render();
  focusDetails();
  notify(`Handoff undone for ${displayId(id)}.`);
}

function selectQueue(nextQueue) {
  queue = nextQueue;
  const shown = filteredItems();
  if (!shown.some(item => item.id === selectedId)) selectedId = shown[0]?.id ?? null;
  render();
}
queueButtons.filter(control => !control.dataset.queue.startsWith("desk:")).forEach(control => {
  control.addEventListener("click", () => selectQueue(control.dataset.queue));
});
search.addEventListener("input", () => renderList());
categoryFilter.addEventListener("change", () => renderList());
byId("run-exercise").addEventListener("click", () => classifyInbox(items.filter(item => item.exercise && !item.prediction && !item.handoff), true));
byId("retry-model").addEventListener("click", checkModel);
byId("open-evidence").addEventListener("click", () => byId("evidence-dialog").showModal());
byId("open-reset").addEventListener("click", () => reset.showModal());
byId("open-compose").addEventListener("click", () => {
  composeError("");
  compose.showModal();
});
document.querySelectorAll("[data-close]").forEach(control => control.addEventListener("click", () => control.closest("dialog").close()));
byId("toast-undo").addEventListener("click", () => undo(toastUndo));
byId("toast-dismiss").addEventListener("click", () => { byId("toast").hidden = true; });

messageText.addEventListener("input", updateCharacterCount);
compose.addEventListener("cancel", event => { if (busy) event.preventDefault(); });
byId("compose-form").addEventListener("submit", async event => {
  event.preventDefault();
  if (busy) return;
  const input = messageText.value.trim();
  if (!input) {
    composeError("Enter a message for the model to classify.");
    messageText.focus();
    return;
  }
  busy = true;
  composeError("");
  syncControls();
  let added = null;
  try {
    const [prediction] = ready ? await predict([input]) : [null];
    added = createItem("Entered in exercise", input, prediction);
    items.unshift(added);
    selectedId = added.id;
    queue = "all";
    search.value = "";
    categoryFilter.value = "";
    messageText.value = "";
    updateCharacterCount();
    compose.close();
    list.scrollTop = 0;
  } catch (error) {
    composeError(errorMessage(error));
  } finally {
    busy = false;
    render(added ? [added.id] : []);
    if (added) {
      focusDetails();
      notify(added.prediction ? "Message classified and added to the inbox." : "Message added for manual review.");
    }
  }
});

byId("forward-form").addEventListener("submit", event => {
  event.preventDefault();
  const item = items.find(candidate => candidate.id === pendingForward);
  if (!item?.category || !item.desk || item.handoff) {
    forward.close();
    return;
  }
  const origin = byId("forward-selected")?.getBoundingClientRect();
  item.handoff = {desk: item.desk, category: item.category, at: new Date()};
  activity.unshift({id: item.id, type: "Forwarded", ...item.handoff});
  forward.close();
  render([], true);
  focusDetails();
  celebrateHandoff(origin, item.handoff.desk);
  notify(`Forwarded to ${destinations[item.handoff.desk]} within the exercise.`, item.id);
});
forward.addEventListener("close", () => { pendingForward = null; });

byId("reset-form").addEventListener("submit", event => {
  event.preventDefault();
  if (busy) return;
  reset.close();
  resetExercise();
  notify("Exercise reset.");
});

resetExercise();
checkModel();
