"""共享 JSON Schema 片段。

唯一目的是消除 11 份 schema 之间的定义漂移。片段在此集中定义，
各 schema 以 ``$ref`` 引用。任何跨 schema 的常量改动只改本文件一处。
"""

SCHEMA_VERSION = "2.0"

SHA256_PATTERN = "^[0-9a-f]{64}$"
SHA256_WITH_PREFIX = "^sha256:[0-9a-f]{64}$"
GIT_COMMIT_PATTERN = "^[0-9a-f]{40}$"
UTC_TIMESTAMP_PATTERN = "^\\d{4}-\\d{2}-\\d{2}T\\d{2}:\\d{2}:\\d{2}Z$"
RESULT_ID_PATTERN = "^RQ\\d+_[A-Z][A-Z0-9_]*$"
EVIDENCE_ID_PATTERN = "^EV-\\d{8}T\\d{6}Z-\\d{5}$"
RUN_ID_PATTERN = "^RUN-\\d{8}T\\d{6}Z-[0-9a-f]{6}$"
EXPERIMENT_ID_PATTERN = "^EXP-[A-Z0-9]+(-[A-Z0-9]+)*$"
SHA256 = {"type": "string", "pattern": SHA256_PATTERN}
SHA256_PREFIXED = {"type": "string", "pattern": SHA256_WITH_PREFIX}
GIT_COMMIT = {"type": "string", "pattern": GIT_COMMIT_PATTERN}
UTC_TIMESTAMP = {"type": "string", "pattern": UTC_TIMESTAMP_PATTERN}
RESULT_ID = {"type": "string", "pattern": RESULT_ID_PATTERN}
EVIDENCE_ID = {"type": "string", "pattern": EVIDENCE_ID_PATTERN}
RUN_ID = {"type": "string", "pattern": RUN_ID_PATTERN}
EXPERIMENT_ID = {"type": "string", "pattern": EXPERIMENT_ID_PATTERN}
SCHEMA_VERSION_CONST = {"const": "2.0"}

TIER_ENUM = ["paper_primary", "paper_supporting", "exploratory"]
CAPTURE_MODE_ENUM = ["observed", "reconstructed"]
INTEGRITY_STATUS_ENUM = ["verified", "reconstructed", "incomplete", "invalid"]
CLAIM_STATUS_ENUM = ["primary", "supporting", "context_only", "blocked"]
VERDICT_ENUM = [
    "REPRODUCED",
    "REPRODUCED_WITH_CAVEAT",
    "REPRODUCED_PARTIAL",
    "NOT_REPRODUCED",
    "NOT_EXECUTABLE",
    "NOT_APPLICABLE",
]
STATUS_ENUM = ["PASS", "WARN", "FAIL", "SKIPPED"]
RUN_KIND_ENUM = ["observed", "simulated"]
ANALYSIS_PROFILE_ENUM = [
    "proportion",
    "paired_numeric",
    "latency_distribution",
    "descriptive",
    "null_informative",
]
UNIT_ENUM = ["ratio", "usd", "count", "token", "second"]

GATE_RESULT = {
    "type": "object",
    "additionalProperties": False,
    "required": ["gate_id", "status", "checked_at"],
    "properties": {
        "gate_id": {"type": "string", "pattern": "^[A-Z]+-G?[0-9A-Z]+-[0-9]{3}$"},
        "status": {"enum": STATUS_ENUM},
        "checked_at": UTC_TIMESTAMP,
        "detail": {"type": "string"},
        "critical": {"type": "boolean"},
    },
}

GATE_REPORT = {
    "type": "object",
    "additionalProperties": False,
    "required": ["gates"],
    "properties": {
        "gates": {"type": "array", "minItems": 1, "items": GATE_RESULT},
    },
}

SOURCE_REF = {
    "type": "object",
    "additionalProperties": False,
    "required": ["kind", "path"],
    "properties": {
        "kind": {
            "enum": [
                "executor_log",
                "structured_stdout",
                "container_exit",
                "registry",
                "manifest",
                "derived",
            ]
        },
        "path": {"type": "string", "minLength": 1},
        "sha256": SHA256,
    },
}


def ref(name: str) -> dict:
    """返回对本模块内片段的 $ref。"""
    return {"$ref": f"#/$defs/{name}"}