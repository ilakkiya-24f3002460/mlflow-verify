```python
import hashlib
import json
import math
import re
import threading
from datetime import datetime, timedelta, timezone

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


app = FastAPI()

# ---------------------------------------------------------------------
# Stateful promotion registry
#
# request_fingerprint -> frozen response
#
# alias_state is deliberately separate so a successful promotion
# mutates the champion alias exactly once.
# ---------------------------------------------------------------------

LOCK = threading.Lock()

REPLAY_STORE = {}
ALIAS_STATE = {
    "champion": None
}


SAFE_INT_MAX = 9007199254740991

VERSION_RE = re.compile(r"^[1-9][0-9]*$")

TIME_RE = re.compile(
    r"^"
    r"(\d{4})-(\d{2})-(\d{2})"
    r"T"
    r"(\d{2}):(\d{2}):(\d{2})"
    r"(?:\.(\d{1,3}))?"
    r"(Z|[+-]\d{2}:\d{2})"
    r"$"
)


# =====================================================================
# Deterministic helpers
# =====================================================================

def utf8(value):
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


def sort_codes(codes):
    return sorted(set(codes), key=utf8)


def safe_nonnegative_int(value):
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 <= value <= SAFE_INT_MAX
    )


def finite_number(value):
    if isinstance(value, bool):
        return False

    if not isinstance(value, (int, float)):
        return False

    return math.isfinite(float(value))


def valid_digest(value):
    # Policy digests are only required to be non-empty by the contract.
    return isinstance(value, str) and len(value) > 0


# =====================================================================
# Timestamp
# =====================================================================

def parse_time(value):
    if not isinstance(value, str):
        return None

    m = TIME_RE.fullmatch(value)

    if m is None:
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
        base = datetime(
            year,
            month,
            day,
            hour,
            minute,
            second,
        )
    except ValueError:
        return None

    if hour > 23:
        return None

    if minute > 59:
        return None

    if second > 59:
        return None

    milliseconds = int((fraction + "000")[:3])

    if zone == "Z":
        offset_minutes = 0
    else:
        off_hour = int(zone[1:3])
        off_minute = int(zone[4:6])

        if off_hour > 14:
            return None

        if off_minute > 59:
            return None

        if off_hour == 14 and off_minute != 0:
            return None

        sign = 1 if zone[0] == "+" else -1

        offset_minutes = sign * (
            off_hour * 60 + off_minute
        )

    try:
        dt = base.replace(
            microsecond=milliseconds * 1000,
            tzinfo=timezone(
                timedelta(minutes=offset_minutes)
            ),
        )
    except ValueError:
        return None

    return dt.astimezone(timezone.utc)


# =====================================================================
# Policy
# =====================================================================

POLICY_KEYS = {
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

    if set(policy.keys()) != POLICY_KEYS:
        return ["INVALID_POLICY"]

    if not valid_digest(policy["datasetDigest"]):
        reasons.append("INVALID_POLICY")

    if not valid_digest(policy["schemaDigest"]):
        reasons.append("INVALID_POLICY")

    if not safe_nonnegative_int(policy["maxAgeSeconds"]):
        reasons.append("INVALID_POLICY")

    if not finite_number(policy["accuracyFloor"]):
        reasons.append("INVALID_POLICY")
    elif not 0 <= float(policy["accuracyFloor"]) <= 1:
        reasons.append("INVALID_POLICY")

    if not isinstance(policy["requiredSlices"], dict):
        reasons.append("INVALID_POLICY")
    else:
        for name, floor in policy["requiredSlices"].items():

            if not isinstance(name, str):
                reasons.append("INVALID_POLICY")
                continue

            if not finite_number(floor):
                reasons.append("INVALID_POLICY")
                continue

            if not 0 <= float(floor) <= 1:
                reasons.append("INVALID_POLICY")

    if not finite_number(policy["maxLatencyMs"]):
        reasons.append("INVALID_POLICY")
    elif float(policy["maxLatencyMs"]) < 0:
        reasons.append("INVALID_POLICY")

    if not safe_nonnegative_int(policy["maxSizeBytes"]):
        reasons.append("INVALID_POLICY")

    if not finite_number(policy["minImprovement"]):
        reasons.append("INVALID_POLICY")
    elif not 0 <= float(policy["minImprovement"]) <= 1:
        reasons.append("INVALID_POLICY")

    return sort_codes(reasons)


# =====================================================================
# Version
# =====================================================================

def canonical_version(value):
    if not isinstance(value, str):
        return False

    if VERSION_RE.fullmatch(value) is None:
        return False

    try:
        n = int(value)
    except ValueError:
        return False

    return 1 <= n <= SAFE_INT_MAX


# =====================================================================
# Evaluation
# =====================================================================

EVAL_KEYS = {
    "createdAt",
    "artifactDigest",
    "datasetDigest",
    "schemaDigest",
    "accuracy",
    "latencyMs",
    "sizeBytes",
    "slices",
}


def evaluate_evidence(version_obj, as_of, policy):
    """
    Return EVERY independently applicable failure code.
    """

    failures = []

    evaluation = version_obj.get("evaluation")

    # ---------------------------------------------------------------
    # Missing / malformed evaluation
    # ---------------------------------------------------------------

    if not isinstance(evaluation, dict):
        return ["MISSING_EVALUATION"]

    # A malformed evaluation shape is evidence-invalid.
    if set(evaluation.keys()) != EVAL_KEYS:
        failures.append("MISSING_EVALUATION")

    # ---------------------------------------------------------------
    # Timestamp
    # ---------------------------------------------------------------

    created_at = evaluation.get("createdAt")
    created_dt = parse_time(created_at)

    if created_dt is None:
        failures.append("INVALID_TIMESTAMP")
    else:
        if created_dt > as_of:
            failures.append("FUTURE_EVALUATION")

        oldest = as_of - timedelta(
            seconds=policy["maxAgeSeconds"]
        )

        if created_dt < oldest:
            failures.append("STALE_EVALUATION")

    # ---------------------------------------------------------------
    # Metrics
    # ---------------------------------------------------------------

    accuracy = evaluation.get("accuracy")
    latency = evaluation.get("latencyMs")
    size = evaluation.get("sizeBytes")

    # Accuracy
    if not finite_number(accuracy):
        failures.append("NON_FINITE")
    elif not 0 <= float(accuracy) <= 1:
        failures.append("METRIC_RANGE")

    # Latency
    if not finite_number(latency):
        failures.append("NON_FINITE")
    elif float(latency) < 0:
        failures.append("METRIC_RANGE")

    # Size
    if not safe_nonnegative_int(size):
        failures.append("METRIC_RANGE")

    # ---------------------------------------------------------------
    # Immutable lineage
    # ---------------------------------------------------------------

    registered_artifact = version_obj.get("artifactDigest")

    if (
        not isinstance(registered_artifact, str)
        or evaluation.get("artifactDigest")
        != registered_artifact
    ):
        failures.append("ARTIFACT_MISMATCH")

    if evaluation.get("datasetDigest") != policy["datasetDigest"]:
        failures.append("DATASET_MISMATCH")

    if evaluation.get("schemaDigest") != policy["schemaDigest"]:
        failures.append("SCHEMA_MISMATCH")

    # ---------------------------------------------------------------
    # Aggregate gates
    # ---------------------------------------------------------------

    if finite_number(accuracy):
        if float(accuracy) < float(policy["accuracyFloor"]):
            failures.append("ACCURACY_FLOOR")

    if finite_number(latency):
        if float(latency) > float(policy["maxLatencyMs"]):
            failures.append("LATENCY_LIMIT")

    if safe_nonnegative_int(size):
        if size > policy["maxSizeBytes"]:
            failures.append("SIZE_LIMIT")

    # ---------------------------------------------------------------
    # Required slices
    # ---------------------------------------------------------------

    slices = evaluation.get("slices")

    if not isinstance(slices, dict):

        for name in policy["requiredSlices"]:
            failures.append(
                "MISSING_SLICE:" + name
            )

    else:

        for name, floor in policy["requiredSlices"].items():

            if name not in slices:
                failures.append(
                    "MISSING_SLICE:" + name
                )
                continue

            value = slices[name]

            if not finite_number(value):
                failures.append(
                    "SLICE_RANGE:" + name
                )
                continue

            if not 0 <= float(value) <= 1:
                failures.append(
                    "SLICE_RANGE:" + name
                )
                continue

            if float(value) < float(floor):
                failures.append(
                    "SLICE_FLOOR:" + name
                )

    return sort_codes(failures)


# =====================================================================
# Failed gate storage
# =====================================================================

def add_failure(failed, version, code):
    failed.setdefault(version, [])
    failed[version].append(code)


def normalize_failed_gates(failed):
    output = {}

    for version in sorted(failed.keys(), key=utf8):
        output[version] = sort_codes(
            failed[version]
        )

    return output


# =====================================================================
# Promotion
# =====================================================================

def build_promotion(body):

    policy = body["policy"]
    versions = body["versions"]
    champion_version = body["championVersion"]

    as_of = parse_time(body["asOf"])

    failed = {}

    # ================================================================
    # PHASE 1:
    # Validate ALL version IDs and identify duplicates BEFORE
    # constructing the lookup map.
    # ================================================================

    occurrence_count = {}

    for item in versions:

        if not isinstance(item, dict):
            # There is no valid version identifier.
            add_failure(
                failed,
                "",
                "INVALID_VERSION",
            )
            continue

        version = item.get("version")

        if not canonical_version(version):
            key = (
                version
                if isinstance(version, str)
                else ""
            )

            add_failure(
                failed,
                key,
                "INVALID_VERSION",
            )
            continue

        occurrence_count[version] = (
            occurrence_count.get(version, 0) + 1
        )

    # Every occurrence of a duplicate is rejected.
    duplicate_versions = {
        version
        for version, count in occurrence_count.items()
        if count > 1
    }

    for version in duplicate_versions:

        # Every occurrence receives DUPLICATE_VERSION.
        failed[version] = [
            "DUPLICATE_VERSION"
        ]

    # ================================================================
    # Only canonical UNIQUE versions enter lookup.
    # ================================================================

    lookup = {}

    for item in versions:

        if not isinstance(item, dict):
            continue

        version = item.get("version")

        if not canonical_version(version):
            continue

        if version in duplicate_versions:
            continue

        lookup[version] = item

    # ================================================================
    # Evidence validation
    # ================================================================

    eligible_map = {}

    for version, item in lookup.items():

        gates = evaluate_evidence(
            item,
            as_of,
            policy,
        )

        if gates:
            failed[version] = gates
        else:
            eligible_map[version] = item

    failed = normalize_failed_gates(failed)

    # ================================================================
    # Eligible ranking
    #
    # accuracy DESC
    # latency ASC
    # size ASC
    # numeric version ASC
    # ================================================================

    eligible_versions = sorted(
        eligible_map.keys(),
        key=lambda version: (
            -float(
                eligible_map[version]["evaluation"]
                ["accuracy"]
            ),
            float(
                eligible_map[version]["evaluation"]
                ["latencyMs"]
            ),
            eligible_map[version]["evaluation"]
            ["sizeBytes"],
            int(version),
        ),
    )

    # ================================================================
    # Champion must be canonical, unique, listed, and eligible.
    # ================================================================

    champion_valid = (
        canonical_version(champion_version)
        and champion_version in lookup
        and champion_version in eligible_map
    )

    if not champion_valid:

        # If champion wasn't listed/canonical, surface INVALID_VERSION.
        if (
            not canonical_version(champion_version)
            or champion_version not in lookup
        ):
            failed.setdefault(
                champion_version,
                []
            ).append("INVALID_VERSION")

        # If listed but failed an evidence gate, preserve those gates.
        failed = normalize_failed_gates(failed)

        return {
            "action": "block",
            "championVersion": champion_version,
            "selectedVersion": None,
            "eligibleVersions": eligible_versions,
            "failedGates": failed,
            "aliasMutation": None,
            "evidence": None,
        }

    # ================================================================
    # Winner selection
    # ================================================================

    champion = eligible_map[champion_version]

    # Best eligible candidate.
    best_version = (
        eligible_versions[0]
        if eligible_versions
        else None
    )

    # Champion is already best.
    if best_version == champion_version:

        return {
            "action": "retain",
            "championVersion": champion_version,
            "selectedVersion": champion_version,
            "eligibleVersions": eligible_versions,
            "failedGates": failed,
            "aliasMutation": None,
            "evidence": champion["evaluation"],
        }

    # There is an eligible challenger.
    challenger = eligible_map[best_version]

    improvement = round(
        float(
            challenger["evaluation"]["accuracy"]
        )
        -
        float(
            champion["evaluation"]["accuracy"]
        ),
        12,
    )

    # ================================================================
    # Promotion
    # ================================================================

    if improvement >= float(policy["minImprovement"]):

        return {
            "action": "promote",
            "championVersion": champion_version,
            "selectedVersion": best_version,
            "eligibleVersions": eligible_versions,
            "failedGates": failed,
            "aliasMutation": {
                "alias": "champion",
                "version": best_version,
            },
            "evidence": challenger["evaluation"],
        }

    # ================================================================
    # Retain champion.
    # ================================================================

    return {
        "action": "retain",
        "championVersion": champion_version,
        "selectedVersion": champion_version,
        "eligibleVersions": eligible_versions,
        "failedGates": failed,
        "aliasMutation": None,
        "evidence": champion["evaluation"],
    }


# =====================================================================
# Endpoint
# =====================================================================

@app.post("/promote")
async def promote(request: Request):

    # ---------------------------------------------------------------
    # JSON parsing
    # ---------------------------------------------------------------

    try:
        body = await request.json()
    except Exception:
        return JSONResponse(
            status_code=400,
            content={
                "error": "INVALID_INPUT"
            },
        )

    if not isinstance(body, dict):
        return JSONResponse(
            status_code=400,
            content={
                "error": "INVALID_INPUT"
            },
        )

    # ---------------------------------------------------------------
    # Required top-level contract checks
    # ---------------------------------------------------------------

    if "policy" not in body:
        return JSONResponse(
            status_code=400,
            content={
                "error": "INVALID_INPUT"
            },
        )

    if not isinstance(body.get("versions"), list):
        return JSONResponse(
            status_code=400,
            content={
                "error": "INVALID_INPUT"
            },
        )

    if not isinstance(
        body.get("championVersion"),
        str,
    ):
        return JSONResponse(
            status_code=400,
            content={
                "error": "INVALID_INPUT"
            },
        )

    # asOf is required for normal processing.
    if "asOf" not in body:
        return JSONResponse(
            status_code=400,
            content={
                "error": "INVALID_INPUT"
            },
        )

    # ---------------------------------------------------------------
    # Validate global policy/timestamp BEFORE evidence/ranking.
    # ---------------------------------------------------------------

    policy_reasons = validate_policy(
        body["policy"]
    )

    as_of = parse_time(
        body.get("asOf")
    )

    if as_of is None:
        policy_reasons.append(
            "INVALID_TIMESTAMP"
        )

    # A malformed global contract is HTTP 400 only for the explicit
    # structural cases. Other policy/timestamp failures remain part
    # of the deterministic promotion response.
    #
    # ---------------------------------------------------------------
    # Request fingerprint for idempotent replay.
    # ---------------------------------------------------------------

    request_key = fingerprint(body)

    with LOCK:

        if request_key in REPLAY_STORE:
            return REPLAY_STORE[request_key]

        # -----------------------------------------------------------
        # Global policy/timestamp invalidity.
        # -----------------------------------------------------------

        if policy_reasons:

            result = {
                "action": "block",
                "championVersion": body["championVersion"],
                "selectedVersion": None,
                "eligibleVersions": [],
                "failedGates": {},
                "aliasMutation": None,
                "evidence": None,
            }

            REPLAY_STORE[request_key] = result

            return result

        # -----------------------------------------------------------
        # Normal promotion calculation.
        # -----------------------------------------------------------

        result = build_promotion(body)

        # -----------------------------------------------------------
        # Immutable alias mutation.
        #
        # Once promoted, the alias is changed exactly once.
        # The replay store ensures the same request always returns
        # the exact original response.
        # -----------------------------------------------------------

        if result["action"] == "promote":

            ALIAS_STATE["champion"] = (
                result["selectedVersion"]
            )

        REPLAY_STORE[request_key] = result

        return result
```
