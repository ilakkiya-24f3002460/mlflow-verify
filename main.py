import hashlib
import json
import math
import re
import threading
from datetime import datetime, timedelta, timezone

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

app = FastAPI()

# ---------------------------------------------------------------------------
# Stateful alias / replay store
#
# Keyed by the request's deterministic fingerprint.
# In production, replace with durable shared storage.
# ---------------------------------------------------------------------------

STATE = {}
LOCK = threading.Lock()

SAFE_INT_MAX = 9007199254740991

VERSION_RE = re.compile(r"^[1-9][0-9]*$")

DIGEST_RE = re.compile(r"^[0-9a-f]+$")

TIME_RE = re.compile(
    r"^"
    r"(\d{4})-(\d{2})-(\d{2})"
    r"T"
    r"(\d{2}):(\d{2}):(\d{2})"
    r"(?:\.(\d{1,3}))?"
    r"(Z|[+-]\d{2}:\d{2})"
    r"$"
)


# ---------------------------------------------------------------------------
# Deterministic helpers
# ---------------------------------------------------------------------------

def u8(value):
    return value.encode("utf-8")


def compact_json(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def fingerprint(value):
    return hashlib.sha256(
        compact_json(value).encode("utf-8")
    ).hexdigest()


def sorted_codes(codes):
    return sorted(set(codes), key=u8)


def is_safe_int(value):
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 <= value <= SAFE_INT_MAX
    )


def is_finite(value):
    if isinstance(value, bool):
        return False

    if not isinstance(value, (int, float)):
        return False

    return math.isfinite(float(value))


def valid_fractional_digest(value):
    return (
        isinstance(value, str)
        and len(value) > 0
        and DIGEST_RE.fullmatch(value) is not None
    )


# ---------------------------------------------------------------------------
# Timestamp parsing
# ---------------------------------------------------------------------------

def parse_timestamp(value):
    if not isinstance(value, str):
        return None

    m = TIME_RE.fullmatch(value)

    if not m:
        return None

    year = int(m.group(1))
    month = int(m.group(2))
    day = int(m.group(3))

    hour = int(m.group(4))
    minute = int(m.group(5))
    second = int(m.group(6))

    fraction = m.group(7) or ""
    zone = m.group(8)

    try:
        dt = datetime(
            year,
            month,
            day,
            hour,
            minute,
            second,
        )
    except ValueError:
        return None

    if hour > 23 or minute > 59 or second > 59:
        return None

    millis = int((fraction + "000")[:3])

    if zone == "Z":
        offset_minutes = 0
    else:
        offset_hour = int(zone[1:3])
        offset_minute = int(zone[4:6])

        if offset_hour > 14:
            return None

        if offset_minute > 59:
            return None

        if offset_hour == 14 and offset_minute != 0:
            return None

        sign = 1 if zone[0] == "+" else -1

        offset_minutes = (
            sign * (offset_hour * 60 + offset_minute)
        )

    dt = dt.replace(
        microsecond=millis * 1000,
        tzinfo=timezone(
            timedelta(minutes=offset_minutes)
        ),
    )

    return dt.astimezone(timezone.utc)


# ---------------------------------------------------------------------------
# Version validation
# ---------------------------------------------------------------------------

def valid_version(value):
    if not isinstance(value, str):
        return False

    if VERSION_RE.fullmatch(value) is None:
        return False

    try:
        number = int(value)
    except ValueError:
        return False

    return 1 <= number <= SAFE_INT_MAX


# ---------------------------------------------------------------------------
# Policy validation
# ---------------------------------------------------------------------------

REQUIRED_POLICY_FIELDS = {
    "datasetDigest",
    "schemaDigest",
    "maxAgeSeconds",
    "accuracyFloor",
    "requiredSlices",
    "maxLatencyMs",
    "maxSizeBytes",
    "minImprovement",
}


def validate_policy(policy):
    reasons = []

    if not isinstance(policy, dict):
        return ["INVALID_POLICY"]

    if set(policy.keys()) != REQUIRED_POLICY_FIELDS:
        reasons.append("INVALID_POLICY")
        return sorted_codes(reasons)

    # Policy digests must be non-empty.
    if not isinstance(policy["datasetDigest"], str):
        reasons.append("INVALID_POLICY")
    elif len(policy["datasetDigest"]) == 0:
        reasons.append("INVALID_POLICY")

    if not isinstance(policy["schemaDigest"], str):
        reasons.append("INVALID_POLICY")
    elif len(policy["schemaDigest"]) == 0:
        reasons.append("INVALID_POLICY")

    # maxAgeSeconds
    if not is_safe_int(policy["maxAgeSeconds"]):
        reasons.append("INVALID_POLICY")

    # accuracy floor
    if not is_finite(policy["accuracyFloor"]):
        reasons.append("INVALID_POLICY")
    elif not 0 <= float(policy["accuracyFloor"]) <= 1:
        reasons.append("INVALID_POLICY")

    # required slices
    required_slices = policy["requiredSlices"]

    if not isinstance(required_slices, dict):
        reasons.append("INVALID_POLICY")
    else:
        for name, floor in required_slices.items():

            if not isinstance(name, str):
                reasons.append("INVALID_POLICY")
                continue

            if not is_finite(floor):
                reasons.append("INVALID_POLICY")
                continue

            if not 0 <= float(floor) <= 1:
                reasons.append("INVALID_POLICY")

    # latency
    if not is_finite(policy["maxLatencyMs"]):
        reasons.append("INVALID_POLICY")
    elif float(policy["maxLatencyMs"]) < 0:
        reasons.append("INVALID_POLICY")

    # size
    if not is_safe_int(policy["maxSizeBytes"]):
        reasons.append("INVALID_POLICY")

    # improvement
    if not is_finite(policy["minImprovement"]):
        reasons.append("INVALID_POLICY")
    elif not 0 <= float(policy["minImprovement"]) <= 1:
        reasons.append("INVALID_POLICY")

    return sorted_codes(reasons)


# ---------------------------------------------------------------------------
# Evaluation validation
# ---------------------------------------------------------------------------

REQUIRED_EVALUATION_FIELDS = {
    "createdAt",
    "artifactDigest",
    "datasetDigest",
    "schemaDigest",
    "accuracy",
    "latencyMs",
    "sizeBytes",
    "slices",
}


def evaluate_version(version_obj, as_of, policy):
    """
    Returns sorted failure codes for this version.
    """

    failures = []

    if not isinstance(version_obj, dict):
        return ["INVALID_VERSION"]

    version = version_obj.get("version")

    if not valid_version(version):
        failures.append("INVALID_VERSION")

    # Artifact digest from registry entry.
    registered_artifact = version_obj.get("artifactDigest")

    evaluation = version_obj.get("evaluation")

    if evaluation is None:
        failures.append("MISSING_EVALUATION")
        return sorted_codes(failures)

    if not isinstance(evaluation, dict):
        failures.append("MISSING_EVALUATION")
        return sorted_codes(failures)

    # Exact evaluation shape.
    if set(evaluation.keys()) != REQUIRED_EVALUATION_FIELDS:
        failures.append("MISSING_EVALUATION")

    created_at = evaluation.get("createdAt")

    created_dt = parse_timestamp(created_at)

    if created_dt is None:
        failures.append("INVALID_TIMESTAMP")

    # ------------------------------------------------------------------
    # Numeric values
    # ------------------------------------------------------------------

    accuracy = evaluation.get("accuracy")
    latency = evaluation.get("latencyMs")
    size = evaluation.get("sizeBytes")

    if not is_finite(accuracy):
        failures.append("NON_FINITE")
    elif not 0 <= float(accuracy) <= 1:
        failures.append("METRIC_RANGE")

    if not is_finite(latency):
        failures.append("NON_FINITE")
    elif float(latency) < 0:
        failures.append("METRIC_RANGE")

    if not is_safe_int(size):
        failures.append("METRIC_RANGE")

    # ------------------------------------------------------------------
    # Timestamp gates
    # ------------------------------------------------------------------

    if created_dt is not None:

        if created_dt > as_of:
            failures.append("FUTURE_EVALUATION")

        oldest = as_of - timedelta(
            seconds=policy["maxAgeSeconds"]
        )

        if created_dt < oldest:
            failures.append("STALE_EVALUATION")

    # ------------------------------------------------------------------
    # Evidence / lineage binding
    # ------------------------------------------------------------------

    if (
        not isinstance(registered_artifact, str)
        or evaluation.get("artifactDigest") != registered_artifact
    ):
        failures.append("ARTIFACT_MISMATCH")

    if evaluation.get("datasetDigest") != policy["datasetDigest"]:
        failures.append("DATASET_MISMATCH")

    if evaluation.get("schemaDigest") != policy["schemaDigest"]:
        failures.append("SCHEMA_MISMATCH")

    # ------------------------------------------------------------------
    # Aggregate gates
    # ------------------------------------------------------------------

    if is_finite(accuracy):
        if float(accuracy) < float(policy["accuracyFloor"]):
            failures.append("ACCURACY_FLOOR")

    if is_finite(latency):
        if float(latency) > float(policy["maxLatencyMs"]):
            failures.append("LATENCY_LIMIT")

    if is_safe_int(size):
        if size > policy["maxSizeBytes"]:
            failures.append("SIZE_LIMIT")

    # ------------------------------------------------------------------
    # Slice gates
    # ------------------------------------------------------------------

    slices = evaluation.get("slices")

    if not isinstance(slices, dict):
        # Missing all required slices.
        for name in policy["requiredSlices"]:
            failures.append(f"MISSING_SLICE:{name}")
    else:

        for name, floor in policy["requiredSlices"].items():

            if name not in slices:
                failures.append(
                    f"MISSING_SLICE:{name}"
                )
                continue

            value = slices[name]

            if not is_finite(value):
                failures.append(
                    f"SLICE_RANGE:{name}"
                )
                continue

            if not 0 <= float(value) <= 1:
                failures.append(
                    f"SLICE_RANGE:{name}"
                )
                continue

            if float(value) < float(floor):
                failures.append(
                    f"SLICE_FLOOR:{name}"
                )

    return sorted_codes(failures)


# ---------------------------------------------------------------------------
# Main promotion logic
# ---------------------------------------------------------------------------

def process_promotion(body):
    top_reasons = []

    as_of = body.get("asOf")

    if parse_timestamp(as_of) is None:
        top_reasons.append("INVALID_TIMESTAMP")

    champion_version = body.get("championVersion")

    # The caller explicitly requires a string.
    if not isinstance(champion_version, str):
        top_reasons.append("INVALID_VERSION")

    policy = body.get("policy")

    policy_reasons = validate_policy(policy)

    top_reasons.extend(policy_reasons)

    versions = body.get("versions")

    if not isinstance(versions, list):
        top_reasons.append("INVALID_POLICY")
        versions = []

    # If the global request is structurally malformed, construct a
    # deterministic block response.
    if top_reasons:
        return {
            "action": "block",
            "championVersion": (
                champion_version
                if isinstance(champion_version, str)
                else None
            ),
            "selectedVersion": None,
            "eligibleVersions": [],
            "failedGates": {},
            "aliasMutation": None,
            "evidence": None,
        }

    as_of_dt = parse_timestamp(as_of)

    # ------------------------------------------------------------------
    # Reject duplicates/noncanonical versions BEFORE lookup maps.
    # ------------------------------------------------------------------

    failed_gates = {}
    valid_occurrences = []

    seen_versions = set()

    for version_obj in versions:

        if not isinstance(version_obj, dict):
            # No usable version ID.
            continue

        version = version_obj.get("version")

        # Invalid/noncanonical version.
        if not valid_version(version):
            key = (
                version
                if isinstance(version, str)
                else ""
            )

            codes = failed_gates.setdefault(
                key,
                []
            )

            codes.append("INVALID_VERSION")
            continue

        # Duplicate occurrence.
        if version in seen_versions:
            codes = failed_gates.setdefault(
                version,
                []
            )

            codes.append("DUPLICATE_VERSION")
            continue

        seen_versions.add(version)
        valid_occurrences.append(version_obj)

    # ------------------------------------------------------------------
    # Construct lookup only after duplicates/noncanonical entries
    # have been rejected.
    # ------------------------------------------------------------------

    lookup = {}

    for version_obj in valid_occurrences:
        version = version_obj["version"]

        failures = evaluate_version(
            version_obj,
            as_of_dt,
            policy,
        )

        if failures:
            failed_gates[version] = failures
        else:
            lookup[version] = version_obj

    # ------------------------------------------------------------------
    # Normalize failed-gate code arrays.
    # ------------------------------------------------------------------

    for version in list(failed_gates.keys()):
        failed_gates[version] = sorted_codes(
            failed_gates[version]
        )

    # Sort failedGates deterministically by UTF-8 version.
    ordered_failed = {}

    for version in sorted(
        failed_gates.keys(),
        key=u8,
    ):
        ordered_failed[version] = failed_gates[version]

    failed_gates = ordered_failed

    # ------------------------------------------------------------------
    # Eligible versions.
    # ------------------------------------------------------------------

    eligible = list(lookup.keys())

    eligible.sort(
        key=lambda v: (
            -float(lookup[v]["evaluation"]["accuracy"]),
            float(lookup[v]["evaluation"]["latencyMs"]),
            lookup[v]["evaluation"]["sizeBytes"],
            int(v),
        )
    )

    # ------------------------------------------------------------------
    # Champion evidence
    # ------------------------------------------------------------------

    champion_valid = (
        champion_version in lookup
    )

    # Champion must also be a listed version.
    listed_versions = {
        v.get("version")
        for v in versions
        if isinstance(v, dict)
    }

    if champion_version not in listed_versions:
        # No special gate was specified for a missing champion, but
        # INVALID_VERSION is the appropriate evidence failure.
        failed_gates.setdefault(
            champion_version,
            []
        ).append("INVALID_VERSION")

        failed_gates[champion_version] = sorted_codes(
            failed_gates[champion_version]
        )

        # Rebuild deterministic ordering.
        failed_gates = {
            k: failed_gates[k]
            for k in sorted(
                failed_gates,
                key=u8,
            )
        }

        champion_valid = False

    # ------------------------------------------------------------------
    # No valid champion -> block.
    # ------------------------------------------------------------------

    if not champion_valid:
        return {
            "action": "block",
            "championVersion": champion_version,
            "selectedVersion": None,
            "eligibleVersions": eligible,
            "failedGates": failed_gates,
            "aliasMutation": None,
            "evidence": None,
        }

    champion_obj = lookup[champion_version]

    # Best eligible candidate according to deterministic ranking.
    challenger_version = eligible[0] if eligible else None

    # If champion is itself the best-ranked eligible version, there is
    # no challenger to promote.
    if challenger_version is None:
        return {
            "action": "retain",
            "championVersion": champion_version,
            "selectedVersion": champion_version,
            "eligibleVersions": eligible,
            "failedGates": failed_gates,
            "aliasMutation": None,
            "evidence": champion_obj["evaluation"],
        }

    challenger_obj = lookup[challenger_version]

    # If ranking chooses the champion itself, retain.
    if challenger_version == champion_version:
        return {
            "action": "retain",
            "championVersion": champion_version,
            "selectedVersion": champion_version,
            "eligibleVersions": eligible,
            "failedGates": failed_gates,
            "aliasMutation": None,
            "evidence": champion_obj["evaluation"],
        }

    # ------------------------------------------------------------------
    # Improvement gate.
    # ------------------------------------------------------------------

    improvement = round(
        float(challenger_obj["evaluation"]["accuracy"])
        - float(champion_obj["evaluation"]["accuracy"]),
        12,
    )

    if improvement >= float(policy["minImprovement"]):

        return {
            "action": "promote",
            "championVersion": champion_version,
            "selectedVersion": challenger_version,
            "eligibleVersions": eligible,
            "failedGates": failed_gates,
            "aliasMutation": {
                "alias": "champion",
                "version": challenger_version,
            },
            "evidence": challenger_obj["evaluation"],
        }

    # Otherwise retain current champion.
    return {
        "action": "retain",
        "championVersion": champion_version,
        "selectedVersion": champion_version,
        "eligibleVersions": eligible,
        "failedGates": failed_gates,
        "aliasMutation": None,
        "evidence": champion_obj["evaluation"],
    }


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------

@app.post("/promote")
async def promote(request: Request):

    try:
        body = await request.json()
    except Exception:
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    if not isinstance(body, dict):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    # Exact top-level mandatory checks mentioned in the contract.
    if "policy" not in body:
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    if not isinstance(body.get("versions"), list):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    if not isinstance(body.get("championVersion"), str):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    # ------------------------------------------------------------------
    # Replay/idempotency
    #
    # The request fingerprint includes all supplied evidence and policy.
    # Therefore replaying the exact request returns the original
    # promotion response, including the original alias mutation.
    # ------------------------------------------------------------------

    request_id = fingerprint(body)

    with LOCK:

        existing = STATE.get(request_id)

        if existing is not None:
            return existing

        result = process_promotion(body)

        # Store the complete result, including promote/retain/block.
        STATE[request_id] = result

        return result
