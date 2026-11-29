"""Private inputs for the independent DistilBERT context experiment."""

from collections import Counter, defaultdict
from pathlib import Path
from re import fullmatch

from .accounting import identity
from .bundles import RoleRow
from .constants import LABELS
from .data_policy import text_views
from .dataset import FrozenDataset, _json_load
from .evaluation_lock import checked_json, digest, private_at
from .provenance import save_json, sha256_bytes, sha256_file
from .transformer_data import ELIGIBLE_SHA256, FREEZE_ID, FREEZE_SHA256, aligned_projection, is_digest

NON = LABELS.index("not_humanitarian")
MISSING = LABELS.index("missing_or_found_people")
REQUEST = LABELS.index("requests_or_urgent_needs")
OFFER = LABELS.index("rescue_volunteering_or_donation_effort")
CASUALTY = LABELS.index("injured_or_dead_people")
ROLE_COUNTS = {"train": 25172, "model_selection": 6376, "calibration": 2129, "policy": 2121}
CONTEXT_KINDS = {"fiction": 25, "drill": 10, "retraction": 10, "quotation": 5}
RECIPE = {
    "runs": {"control": 0, "context200": 200, "context400": 400},
    "updates": 300, "pilot_updates": 20, "seconds_cap": 14400,
    "learning_rate": 1e-5, "physical_batch": 8, "effective_batch": 16,
    "precision": "fp32", "max_tokens": 128, "seed": 42, "repeat_seed": 43,
}
FILES = ("train.json", "selection.json", "diagnostics.json", "observed.json", "review.json", "final-inventory.json")


class ContextError(ValueError):
    """A context-pilot failure whose message contains no private rows."""


def read_record(path):
    value = _json_load(path.read_bytes())
    if not isinstance(value, dict):
        raise ContextError("Expected a JSON object in the private experiment inputs.")
    return value


def freeze(root):
    return FrozenDataset.from_verified_descriptor(
        root, f"data/processed/freezes/{FREEZE_ID}", digest=FREEZE_SHA256, mode="research",
    )


def role_data(frozen, role):
    if role not in ROLE_COUNTS:
        raise ContextError("The context pilot accepts only the original train and development roles.")
    content = (frozen.directory / "roles" / f"{role}.jsonl").read_bytes()
    if sha256_bytes(content) != frozen.descriptor["files"][f"roles/{role}.jsonl"]:
        raise ContextError("Frozen role inventory mismatch.")
    rows = tuple(RoleRow(**_json_load(line)) for line in content.splitlines())
    if len(rows) != ROLE_COUNTS[role]:
        raise ContextError("Frozen role size mismatch.")
    records = frozen.load_role(role)
    texts = [_json_load(line)["text"] for line in aligned_projection(rows, records, role).splitlines()]
    return rows, texts


def original_sample(frozen):
    path = frozen.directory / "eligible-manifest.jsonl"
    content = path.read_bytes()
    if sha256_bytes(content) != ELIGIBLE_SHA256:
        raise ContextError("The eligible inventory does not match the accepted freeze.")
    groups, ids, strata, rare = set(), set(), defaultdict(list), []
    for line in content.splitlines():
        row = _json_load(line)
        row_id, group = row["row_id"], row["group_id"]
        if row_id in ids or group in groups:
            raise ContextError("Frozen identities or duplicate groups overlap.")
        ids.add(row_id)
        groups.add(group)
        if row["role"] == "train":
            if row["y_true"] == MISSING:
                rare.append(row_id)
            else:
                strata[row["y_true"], row["event_id"]].append(row_id)
    total = sum(map(len, strata.values()))
    if len(rare) != 140 or total != ROLE_COUNTS["train"] - 140:
        raise ContextError("Original training population differs from the declared sample frame.")
    quotas = {key: divmod(1860 * len(values), total) for key, values in strata.items()}
    # Guarantee representation for all observed event/label cells. Reconcile
    # the integer remainder in descending order of the unfilled quota.
    counts = {key: max(1, whole) for key, (whole, _) in quotas.items()}
    while sum(counts.values()) != 1860:
        direction = 1 if sum(counts.values()) < 1860 else -1
        key = max(
            (key for key in counts if 0 < counts[key] + direction <= len(strata[key])),
            key=lambda key: (direction * (1860 * len(strata[key]) - total * counts[key]), key),
        )
        counts[key] += direction
    sample = sorted(rare)
    for key, count in sorted(counts.items()):
        sample.extend(sorted(strata[key], key=lambda row_id: sha256_bytes(f"42|{row_id}".encode()))[:count])
    return sample


def message_key(text):
    if not isinstance(text, str) or not text.strip() or len(text) > 600:
        raise ContextError("Every pilot message must contain 1–600 characters.")
    return sha256_bytes(text_views(text)[0].casefold().encode("utf-8"))


def pairs(record, role, identities, messages):
    expected_count = {
        "train": {key: count * 4 for key, count in CONTEXT_KINDS.items()},
        "selection": CONTEXT_KINDS, "final": CONTEXT_KINDS,
        "diagnostics": {"request_offer": 10, "truncation": 10},
        "observed": {"observed": 2},
    }[role]
    if record.keys() != {"role", "pairs"} or record["role"] != role or not isinstance(record["pairs"], list):
        raise ContextError("Unexpected pilot role schema.")
    counts = Counter()
    for pair in record["pairs"]:
        if pair.keys() != {"id", "kind", "messages"} or pair["kind"] not in expected_count:
            raise ContextError("Unexpected pilot pair schema or kind.")
        key = identity(pair["id"])
        if key in identities:
            raise ContextError("Scenario identities must be disjoint across all pilot roles.")
        identities.add(key)
        counts[pair["kind"]] += 1
        if not isinstance(pair["messages"], list) or len(pair["messages"]) != (1 if role == "observed" else 2):
            raise ContextError("Pilot scenarios have an incorrect number of messages.")
        labels = []
        for message in pair["messages"]:
            if message.keys() != {"text", "label"} or message["label"] not in LABELS:
                raise ContextError("Expected a declared category for each pilot message.")
            fingerprint = message_key(message["text"])
            if fingerprint in messages:
                raise ContextError("A normalized message is duplicated across pilot roles.")
            messages.add(fingerprint)
            labels.append(LABELS.index(message["label"]))
        if role in ("train", "selection", "final") and labels.count(NON) != 1:
            raise ContextError("Each contrast pair needs one non-humanitarian and one incident label.")
        if role == "observed" and labels != [NON]:
            raise ContextError("Observed fiction checks must carry the non-humanitarian label.")
        if pair["kind"] == "request_offer" and set(labels) != {REQUEST, OFFER}:
            raise ContextError("Each request/offer pair must represent both directions.")
        if pair["kind"] == "truncation" and labels != [NON, NON]:
            raise ContextError("Each truncation pair must carry a decisive non-humanitarian correction.")
    if counts != expected_count:
        raise ContextError("Pilot role does not have the required scenario composition.")
    return record["pairs"]


def nested_subset(train):
    groups = defaultdict(list)
    for pair in train:
        groups[pair["kind"]].append(pair)
    return [
        pair for kind in CONTEXT_KINDS
        for pair in sorted(groups[kind], key=lambda p: sha256_bytes(f"42|{p['id']}".encode()))[:len(groups[kind]) // 2]
    ]


def require_development_review(directory, files):
    review = checked_json(directory / "review.json", files["review.json"])
    roles = ("train.json", "selection.json", "diagnostics.json", "observed.json")
    if (review.keys() != {"reviewer", "date", "approved_files", "scenario_groups_reviewed"}
            or review["reviewer"] != "Prathamesh" or review["scenario_groups_reviewed"] is not True
            or not fullmatch(r"\d{4}-\d{2}-\d{2}", review["date"])
            or review["approved_files"] != {name: files[name] for name in roles}):
        raise ContextError("Prathamesh's documented review must bind all four development input files.")


def final_seal(path, expected, manifest_sha256):
    seal = checked_json(path, expected)
    if (seal.keys() != {"reviewer", "reconciler", "date", "independent", "challenge_sha256",
                        "independent_labels_sha256", "manifest_sha256"}
            or (seal["reviewer"], seal["reconciler"], seal["independent"]) != ("Priya", "Prathamesh", True)
            or not fullmatch(r"\d{4}-\d{2}-\d{2}", seal["date"])
            or seal["manifest_sha256"] != manifest_sha256
            or not is_digest(seal["challenge_sha256"])
            or not is_digest(seal["independent_labels_sha256"])):
        raise ContextError("The final challenge seal requires Priya's independent labels and reconciliation.")
    return seal



def final_inventory(challenge):
    return {pair["id"]: {"kind": pair["kind"], "messages": [message_key(message["text"])
                                                            for message in pair["messages"]]}
            for pair in challenge}


def check_inventory(inventory, identities, messages):
    kinds, fingerprints = Counter(), set(messages)
    for key, scenario in inventory.items():
        if (identity(key) in identities or scenario.keys() != {"kind", "messages"}
                or scenario["kind"] not in CONTEXT_KINDS or len(scenario["messages"]) != 2):
            raise ContextError("Final inventory overlaps development or has an invalid scenario.")
        kinds[scenario["kind"]] += 1
        for fingerprint in scenario["messages"]:
            if not is_digest(fingerprint) or fingerprint in fingerprints:
                raise ContextError("Final inventory has a duplicate or invalid message fingerprint.")
            fingerprints.add(fingerprint)
    if kinds != CONTEXT_KINDS:
        raise ContextError("Final inventory does not have the required scenario composition.")


class ContextInputs:
    def __init__(self, root, experiment, expected):
        self.root = Path(root).resolve()
        self.directory = private_at(self.root, f"artifacts/context/{identity(experiment)}")
        self.sha256 = expected
        self.manifest = checked_json(self.path("manifest.json"), expected)
        if (self.manifest.keys() != {"experiment", "schema_version", "recipe", "labels", "freeze_sha256",
                                     "parent", "files", "subset_sha256"}
                or self.manifest["experiment"] != experiment or self.manifest["schema_version"] != 1
                or self.manifest["recipe"] != RECIPE or self.manifest["labels"] != list(LABELS)
                or self.manifest["freeze_sha256"] != FREEZE_SHA256
                or set(self.manifest["files"]) != {*FILES, "original-sample.json"}):
            raise ContextError("Manifest does not match the declared context experiment.")
        self.frozen = freeze(self.root)
        self.identities, self.messages = set(), set()
        self.roles = {role: pairs(self.read(f"{role}.json"), role, self.identities, self.messages)
                      for role in ("train", "selection", "diagnostics", "observed")}
        self.subset = nested_subset(self.roles["train"])
        self.sample = self.read("original-sample.json")["row_ids"]
        if self.sample != original_sample(self.frozen) or digest(self.subset) != self.manifest["subset_sha256"]:
            raise ContextError("Training sample or nested subset differs from its fixed seed inventory.")
        require_development_review(self.directory, self.manifest["files"])
        self.final_inventory = self.read("final-inventory.json")
        check_inventory(self.final_inventory, self.identities, self.messages)

    def path(self, name):
        return private_at(self.root, (self.directory / name).relative_to(self.root))

    def read(self, name):
        return checked_json(self.path(name), self.manifest["files"][name])

    def open_final(self, seal):
        final = pairs(checked_json(self.path("final.json"), seal["challenge_sha256"]),
                      "final", self.identities.copy(), self.messages.copy())
        if final_inventory(final) != self.final_inventory:
            raise ContextError("Reviewed final challenge differs from the frozen scenario inventory.")
        independent = checked_json(self.path("final-independent-labels.json"), seal["independent_labels_sha256"])
        adjudicated = {message_key(message["text"])[:16]: message["label"]
                       for pair in final for message in pair["messages"]}
        if (len(adjudicated) != 100 or independent.keys() != adjudicated.keys()
                or any(label not in LABELS for label in independent.values())):
            raise ContextError("Priya's blind labels must match all 100 sealed message identities.")
        return final, sum(independent[key] == label for key, label in adjudicated.items())
