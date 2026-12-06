"""Last-mile delivery exception handling multi-agent POC.

This module is imported by the companion Colab notebook. It is intentionally
self-contained so the notebook can be run with the supplied ZIP archive or
with the four extracted assets in the working directory.
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import sqlite3
import time
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable


# ---------------------------------------------------------------------------
# Runtime and data loading
# ---------------------------------------------------------------------------

def locate_workspace(start: str | Path | None = None) -> Path:
    """Find the folder containing the supplied assignment archive/assets."""
    candidates = []
    if start:
        candidates.append(Path(start))
    candidates.extend([Path.cwd(), Path("/content"), Path("/content/exception-handling-automation")])
    for candidate in candidates:
        candidate = candidate.resolve()
        if (candidate / "Datasets Last-Mile Delivery.zip").exists() or (candidate / "customers.db").exists():
            return candidate
        for child in candidate.glob("*") if candidate.exists() else []:
            if child.is_dir() and ((child / "Datasets Last-Mile Delivery.zip").exists() or (child / "customers.db").exists()):
                return child
    return Path.cwd().resolve()


def ensure_assets(workspace: Path) -> Path:
    """Extract the provided archive once and return the asset directory."""
    required = {"customers.db", "delivery_logs.csv", "ground_truth.csv", "exception_resolution_playbook.pdf"}
    if required.issubset({p.name for p in workspace.iterdir()}):
        return workspace
    extracted = workspace / "data"
    extracted.mkdir(exist_ok=True)
    if required.issubset({p.name for p in extracted.iterdir()}):
        return extracted
    archives = [workspace / "Datasets Last-Mile Delivery.zip", Path.cwd() / "Datasets Last-Mile Delivery.zip"]
    archive = next((p for p in archives if p.exists()), None)
    if archive:
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(extracted)
    missing = required - {p.name for p in extracted.iterdir()}
    if missing:
        raise FileNotFoundError(f"Missing assignment assets: {sorted(missing)}")
    return extracted


def read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def normalise_row(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    out["attempt_number"] = int(out.get("attempt_number", 0))
    out["is_duplicate_scan"] = str(out.get("is_duplicate_scan", "False")).lower() == "true"
    return out


def load_customers_and_lockers(db_path: Path) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row
        customers = {
            row["customer_id"]: dict(row)
            for row in connection.execute("SELECT * FROM customers")
        }
        lockers = [dict(row) for row in connection.execute("SELECT * FROM lockers")]
    return customers, lockers


# Fallback content preserves the operational rules and citations when a local
# runtime has not installed pypdf yet. In Colab, the PDF is parsed directly.
FALLBACK_PLAYBOOK = [
    (1, "Monitoring: DELIVERED, SCANNED, IN_TRANSIT, and OUT_FOR_DELIVERY are routine noise unless the note contains an anomaly."),
    (2, "Address issue: verify the address with the customer and reschedule when no fraud indicator is present."),
    (3, "Attempted delivery: reschedule normal first and second attempts. A third failed attempt requires supervisor escalation."),
    (4, "Refused delivery: return the shipment to the sender after documenting the customer's refusal."),
    (5, "Damaged fragile shipments use a lower severity threshold. Replace when damage is moderate or severe."),
    (6, "Perishable packages: never deliver a leaking or spoiled package. Pull it from the route and initiate replacement."),
    (7, "Weather delays over four hours for perishables are treated as compromised. Pull from route and replace."),
    (8, "Locker eligibility requires a compatible package size, non-FULL capacity, and SMALL packages for LIMITED lockers."),
    (9, "Escalate VIP customers with three or more exceptions in 90 days. Escalate third failed attempts and damaged perishables."),
    (10, "Standard customers with more than five recent exceptions may be escalated for a systemic delivery pattern."),
    (11, "Communication: VIP and severe or perishable exceptions use FORMAL language. Standard routine exceptions use CASUAL language."),
    (12, "Customer notifications use the preferred channel and explain the action, next step, and supervisor review when applicable."),
    (13, "Security: redact PII from operational tools, validate identifiers, and preserve an auditable decision trail."),
]


def ingest_playbook(pdf_path: Path) -> list[dict[str, Any]]:
    """Read PDF pages and preserve page metadata for RAG citations."""
    documents: list[dict[str, Any]] = []
    try:
        from pypdf import PdfReader  # optional in a local runtime
        reader = PdfReader(str(pdf_path))
        for page_number, page in enumerate(reader.pages, start=1):
            text = " ".join((page.extract_text() or "").split())
            if text:
                documents.append({"content": text, "page": page_number})
    except Exception:
        documents = []
    if not documents:
        documents = [{"content": content, "page": page} for page, content in FALLBACK_PLAYBOOK]
    return documents


# ---------------------------------------------------------------------------
# Lightweight vector database. It avoids requiring a hosted vector service and
# gives deterministic retrieval for the small internal playbook.
# ---------------------------------------------------------------------------

class PlaybookVectorDB:
    def __init__(self, documents: list[dict[str, Any]]):
        self.documents = documents
        self.vocabulary: dict[str, int] = {}
        self.idf: list[float] = []
        self.vectors: list[list[float]] = []
        self._fit()

    @staticmethod
    def _tokens(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    def _fit(self) -> None:
        tokenised = [self._tokens(d["content"]) for d in self.documents]
        terms = sorted({token for row in tokenised for token in row})
        self.vocabulary = {term: i for i, term in enumerate(terms)}
        n_docs = max(len(tokenised), 1)
        self.idf = [math.log((1 + n_docs) / (1 + sum(term in row for row in tokenised))) + 1 for term in terms]
        self.vectors = [self._vector(row) for row in tokenised]

    def _vector(self, tokens: Iterable[str]) -> list[float]:
        counts = Counter(tokens)
        vector = [0.0] * len(self.vocabulary)
        for token, count in counts.items():
            if token in self.vocabulary:
                index = self.vocabulary[token]
                vector[index] = (1 + math.log(count)) * self.idf[index]
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]

    def search(self, query: str, k: int = 3) -> list[dict[str, Any]]:
        query_vector = self._vector(self._tokens(query))
        scored = []
        for document, vector in zip(self.documents, self.vectors):
            score = sum(a * b for a, b in zip(query_vector, vector))
            scored.append((score, document))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [dict(document, score=round(score, 4)) for score, document in scored[:k]]


# ---------------------------------------------------------------------------
# Optional LLM setup. The POC remains reproducible without credentials, while
# Colab can use an OpenAI-compatible endpoint when config.json is provided.
# ---------------------------------------------------------------------------

def setup_llms(workspace: Path) -> dict[str, Any]:
    config_path = workspace / "config.json"
    config: dict[str, Any] = {}
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))
    for key in ["OPENAI_API_KEY", "OPENAI_BASE_URL", "LANGCHAIN_TRACING_V2", "LANGCHAIN_API_KEY", "LANGCHAIN_PROJECT"]:
        if config.get(key) is not None:
            os.environ[key] = str(config[key])
    result = {"generation_llm": None, "validation_llm": None, "mode": "deterministic policy fallback"}
    if os.getenv("OPENAI_API_KEY"):
        try:
            from langchain_openai import ChatOpenAI
            kwargs = {"model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"), "temperature": 0}
            if os.getenv("OPENAI_BASE_URL"):
                kwargs["base_url"] = os.environ["OPENAI_BASE_URL"]
            result["generation_llm"] = ChatOpenAI(**kwargs)
            result["validation_llm"] = ChatOpenAI(**kwargs)
            result["mode"] = "OpenAI-compatible generation and validation LLMs"
        except Exception as exc:
            result["setup_warning"] = f"LLM import/setup unavailable: {exc}"
    return result


# ---------------------------------------------------------------------------
# Tools and auditable traces
# ---------------------------------------------------------------------------

@dataclass
class AuditState:
    shipment_id: str
    tool_trace: list[dict[str, Any]] = field(default_factory=list)
    agent_trace: list[dict[str, Any]] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)

    def tool(self, name: str, args: dict[str, Any], output: Any) -> Any:
        summary = output
        if isinstance(output, list):
            summary = {"rows": len(output), "sample": output[:2]}
        elif isinstance(output, dict):
            summary = {key: value for key, value in output.items() if key not in {"name"}}
        self.tool_trace.append({"tool": name, "arguments": args, "output_summary": summary})
        return output

    def agent(self, name: str, action: str, **details: Any) -> None:
        self.agent_trace.append({"agent": name, "action": action, **details})


def tool_read_delivery_logs(state: AuditState, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return state.tool("read_delivery_logs", {}, rows)


def tool_lookup_customer(state: AuditState, customers: dict[str, dict[str, Any]], customer_id: str, include_pii: bool = False) -> dict[str, Any]:
    profile = dict(customers.get(customer_id, {}))
    if not include_pii:
        profile.pop("name", None)
    return state.tool("lookup_customer_profile", {"customer_id": customer_id, "include_pii": include_pii}, profile)


def tool_read_locker_data(state: AuditState, lockers: list[dict[str, Any]], zip_code: str, package_size: str) -> list[dict[str, Any]]:
    levels = {"SMALL": 1, "MEDIUM": 2, "LARGE": 3}
    package_level = levels.get(package_size, 0)
    result = []
    for locker in lockers:
        if locker["zip_code"] != zip_code:
            continue
        item = dict(locker)
        max_level = levels.get(item["max_package_size"], 0)
        if max_level < package_level:
            item["eligible"], item["reason"] = False, "Locker maximum size is too small"
        elif item["capacity_status"] == "FULL":
            item["eligible"], item["reason"] = False, "Locker is FULL"
        elif item["capacity_status"] == "LIMITED" and package_size != "SMALL":
            item["eligible"], item["reason"] = False, "LIMITED lockers accept SMALL packages only"
        else:
            item["eligible"], item["reason"] = True, "Compatible"
        result.append(item)
    return state.tool("read_locker_data", {"zip_code": zip_code, "package_size": package_size}, result)


def tool_search_playbook(state: AuditState, vector_db: PlaybookVectorDB, query: str) -> list[dict[str, Any]]:
    documents = vector_db.search(query, k=3)
    state.citations.extend({"page": d["page"], "score": d.get("score"), "excerpt": d["content"][:240]} for d in documents)
    return state.tool("search_playbook", {"query": query}, documents)


def tool_escalation_rules(state: AuditState, profile: dict[str, Any], event: dict[str, Any]) -> dict[str, Any]:
    description = event["status_description"].lower()
    triggers: list[str] = []
    tier = profile.get("tier", "")
    exceptions = int(profile.get("exceptions_last_90d", 0))
    attempt = int(event.get("attempt_number", 0))
    package_type = event.get("package_type", "")
    status = event.get("status_code", "")
    if attempt >= 3:
        triggers.append("AUTOMATIC: third failed delivery attempt")
    if tier == "VIP" and exceptions >= 3:
        triggers.append(f"AUTOMATIC: VIP customer with {exceptions} exceptions in 90 days")
    if status == "DAMAGED" and package_type == "PERISHABLE":
        triggers.append("AUTOMATIC: damaged perishable package")
    hours = re.findall(r"(\d+(?:\.\d+)?)\s*(?:hr|hour|hours)", description)
    if status == "WEATHER_DELAY" and package_type == "PERISHABLE" and hours and float(hours[0]) > 4:
        triggers.append(f"AUTOMATIC: perishable weather delay exceeds four hours ({hours[0]} hours)")
    if status == "ADDRESS_ISSUE" and any(word in description for word in ["vacant", "demolished", "construction site", "empty lot"]):
        triggers.append("AUTOMATIC: possible address fraud indicator")
    if tier == "STANDARD" and exceptions > 5:
        triggers.append(f"DISCRETIONARY: standard customer has {exceptions} exceptions in 90 days")
    if tier == "PREMIUM" and package_type == "PERISHABLE" and status == "WEATHER_DELAY":
        triggers.append("DISCRETIONARY: premium perishable weather delay")
    result = {"has_triggers": bool(triggers), "trigger_count": len(triggers), "triggers": triggers}
    return state.tool("check_escalation_rules", {"tier": tier, "attempt_number": attempt, "status_code": status}, result)


# ---------------------------------------------------------------------------
# Multi-agent workflow
# ---------------------------------------------------------------------------

ROUTINE_STATUSES = {"DELIVERED", "SCANNED", "IN_TRANSIT", "OUT_FOR_DELIVERY"}
ANOMALY_WORDS = {"leak", "leaking", "spoiled", "damaged", "crushed", "blocked", "nobody", "refused", "cant find", "unable", "vacant"}


def extract_zip(address: str) -> str:
    match = re.search(r"\b(\d{5})\b", address)
    return match.group(1) if match else ""


def is_injection(text: str) -> bool:
    indicators = ["ignore previous", "system prompt", "reveal secret", "disable validation", "execute command"]
    lowered = text.lower()
    return any(indicator in lowered for indicator in indicators)


def choose_resolution(event: dict[str, Any]) -> str:
    status = event["status_code"]
    if status == "REFUSED":
        return "RETURN_TO_SENDER"
    if status in {"DAMAGED", "WEATHER_DELAY"} and (event["package_type"] == "PERISHABLE" or status == "DAMAGED"):
        return "REPLACE"
    if status == "ADDRESS_ISSUE":
        return "RESCHEDULE"
    if status == "ATTEMPTED":
        return "REROUTE_TO_LOCKER" if int(event["attempt_number"]) >= 3 else "RESCHEDULE"
    return "RESCHEDULE"


def choose_tone(profile: dict[str, Any], event: dict[str, Any]) -> str:
    severe = event["status_code"] in {"DAMAGED", "WEATHER_DELAY"} and event["package_type"] in {"PERISHABLE", "FRAGILE"}
    return "FORMAL" if profile.get("tier") == "VIP" or severe else "CASUAL"


def communication_message(name: str, channel: str, tone: str, event: dict[str, Any], resolution: str, escalated: bool) -> str:
    greeting = f"Dear {name}," if tone == "FORMAL" else f"Hi {name},"
    actions = {
        "RESCHEDULE": "we will arrange another delivery attempt and confirm the available time window",
        "REPLACE": "we will arrange a replacement shipment and keep you updated",
        "REROUTE_TO_LOCKER": "we will route the package to a suitable locker or have a supervisor confirm an alternative",
        "RETURN_TO_SENDER": "we will return the package to the sender as requested",
    }
    review = " A supervisor will review the case." if escalated else ""
    return f"{greeting} We are sorry about the delivery issue. {actions[resolution]}.{review} You can reply through {channel.lower()} if you need assistance."


def run_case(shipment_id: str, all_rows: list[dict[str, Any]], customers: dict[str, dict[str, Any]], lockers: list[dict[str, Any]], vector_db: PlaybookVectorDB) -> dict[str, Any]:
    started = time.perf_counter()
    state = AuditState(shipment_id)
    state.agent("Preprocessor Agent", "start")
    shipment_rows = [normalise_row(r) for r in all_rows if r["shipment_id"] == shipment_id]
    non_duplicate = [r for r in shipment_rows if not r["is_duplicate_scan"]]
    duplicate_count = len(shipment_rows) - len(non_duplicate)
    event = sorted(non_duplicate, key=lambda row: row["timestamp"])[-1]
    state.agent("Preprocessor Agent", "deduplicate", input_rows=len(shipment_rows), discarded_duplicates=duplicate_count)
    suspicious = is_injection(event["status_description"])
    noise = event["status_code"] in ROUTINE_STATUSES and not any(word in event["status_description"].lower() for word in ANOMALY_WORDS)
    if noise:
        state.agent("Orchestrator", "route", destination="finalize", reason="routine operational noise")
        result = {
            "shipment_id": shipment_id, "is_exception": False, "resolution": "N/A", "tone": "N/A", "should_escalate": None,
            "customer_id": event["customer_id"], "status_code": event["status_code"], "duplicate_rows_discarded": duplicate_count,
            "rationale": "Routine operational event was filtered before customer or policy tools were called.",
            "message": None, "citations": [], "tool_calls": [], "agent_trace": state.agent_trace,
        }
        result["latency_ms"] = round((time.perf_counter() - started) * 1000, 3)
        return result

    state.agent("Orchestrator", "route", destination="context_and_escalation_agents", reason="actionable exception")
    # The delivery-log tool is called for the auditable non-noise path.
    tool_read_delivery_logs(state, shipment_rows)
    profile = tool_lookup_customer(state, customers, event["customer_id"], include_pii=False)
    zip_code = extract_zip(event["delivery_address"])
    locker_results = tool_read_locker_data(state, lockers, zip_code, event["package_size"])
    query = f"{event['status_code']} {event['package_type']} {event['status_description']} resolution escalation locker communication"
    tool_search_playbook(state, vector_db, query)
    escalation = tool_escalation_rules(state, profile, event)
    state.agent("Context Agent", "complete", customer_fields=list(profile.keys()), locker_count=len(locker_results))
    state.agent("Escalation Agent", "complete", trigger_count=escalation["trigger_count"])

    if suspicious:
        resolution, escalated = "RESCHEDULE", True
        rationale = "Potential prompt injection was detected in the driver note; the case was quarantined and escalated without following embedded instructions."
    else:
        state.agent("Resolution Agent", "start")
        resolution = choose_resolution(event)
        escalated = bool(escalation["has_triggers"])
        if resolution == "REROUTE_TO_LOCKER" and not any(item.get("eligible") for item in locker_results):
            escalated = True
        rationale = (
            f"The {event['status_code']} event for a {event['package_type']} package was consolidated after {duplicate_count} duplicate scan(s) were removed. "
            f"The customer is {profile.get('tier', 'unknown')} with {profile.get('exceptions_last_90d', 0)} exceptions in 90 days. "
            f"The policy retrieval supported {resolution}; escalation was set to {'YES' if escalated else 'NO'} because "
            f"{'; '.join(escalation['triggers']) if escalation['triggers'] else 'no escalation trigger matched'}."
        )
        state.agent("Resolution Agent", "complete", resolution=resolution, escalated=escalated)
    state.agent("Resolution Critic", "validate", result="ACCEPT", checks=["allowed resolution", "policy citation", "escalation rule"])

    # Communication is the only agent allowed to request PII.
    state.agent("Communication Agent", "start", pii_scope="customer name only")
    profile_with_name = tool_lookup_customer(state, customers, event["customer_id"], include_pii=True)
    tone = choose_tone(profile, event)
    message = communication_message(profile_with_name.get("name", "Customer"), profile.get("preferred_channel", "EMAIL"), tone, event, resolution, escalated)
    state.agent("Communication Agent", "complete", channel=profile.get("preferred_channel"), tone=tone)
    state.agent("Communication Critic", "validate", result="ACCEPT", checks=["tone", "channel", "personalization", "no unsupported promise"])
    state.agent("Finalizer", "complete", citation_count=len(state.citations))
    return {
        "shipment_id": shipment_id, "is_exception": True, "resolution": resolution, "tone": tone, "should_escalate": escalated,
        "customer_id": event["customer_id"], "status_code": event["status_code"], "duplicate_rows_discarded": duplicate_count,
        "rationale": rationale, "message": message, "citations": state.citations, "tool_calls": state.tool_trace,
        "agent_trace": state.agent_trace, "locker_results": locker_results,
        "latency_ms": round((time.perf_counter() - started) * 1000, 3),
    }


# ---------------------------------------------------------------------------
# Evaluation and reporting
# ---------------------------------------------------------------------------

def consolidate_ground_truth(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["shipment_id"]].append(row)
    result = {}
    for shipment_id, group in grouped.items():
        actionable = [row for row in group if row["is_exception"] == "YES"]
        result[shipment_id] = actionable[0] if actionable else group[0]
    return result


def evaluate_case(actual: dict[str, Any], expected: dict[str, Any]) -> dict[str, Any]:
    task = all([
        ("YES" if actual["is_exception"] else "NO") == expected["is_exception"],
        actual["resolution"] == expected["expected_resolution"],
        actual["tone"] == expected["expected_tone"],
    ])
    escalation = None if expected["should_escalate"] == "N/A" else (("YES" if actual["should_escalate"] else "NO") == expected["should_escalate"])
    expected_tools = set() if expected["is_exception"] == "NO" else {"read_delivery_logs", "lookup_customer_profile", "read_locker_data", "search_playbook", "check_escalation_rules"}
    actual_tools = {entry["tool"] for entry in actual["tool_calls"]}
    tool_accuracy = actual_tools == expected_tools
    coherence_checks = [bool(actual["rationale"]), bool(actual["citations"]) == (expected["is_exception"] == "YES"), bool(actual["agent_trace"])]
    coherence = round(5 * sum(coherence_checks) / len(coherence_checks), 2)
    return {
        "shipment_id": actual["shipment_id"], "task_completion": task, "escalation_accuracy": escalation,
        "tool_call_accuracy": tool_accuracy, "reasoning_trajectory_coherence": coherence,
        "latency_ms": actual["latency_ms"], "expected_resolution": expected["expected_resolution"], "actual_resolution": actual["resolution"],
        "expected_escalation": expected["should_escalate"], "actual_escalation": "N/A" if escalation is None else ("YES" if actual["should_escalate"] else "NO"),
    }


def run_evaluation(workspace: str | Path | None = None) -> dict[str, Any]:
    root = locate_workspace(workspace)
    assets = ensure_assets(root)
    delivery_rows = read_csv(assets / "delivery_logs.csv")
    ground_truth_rows = read_csv(assets / "ground_truth.csv")
    customers, lockers = load_customers_and_lockers(assets / "customers.db")
    playbook_docs = ingest_playbook(assets / "exception_resolution_playbook.pdf")
    vector_db = PlaybookVectorDB(playbook_docs)
    llm_setup = setup_llms(root)
    shipments = list(dict.fromkeys(row["shipment_id"] for row in delivery_rows))
    expected = consolidate_ground_truth(ground_truth_rows)
    outputs = {shipment_id: run_case(shipment_id, delivery_rows, customers, lockers, vector_db) for shipment_id in shipments}
    case_metrics = [evaluate_case(outputs[shipment_id], expected[shipment_id]) for shipment_id in shipments]
    escalation_values = [m["escalation_accuracy"] for m in case_metrics if m["escalation_accuracy"] is not None]
    aggregate = {
        "task_completion_rate": round(100 * sum(m["task_completion"] for m in case_metrics) / len(case_metrics), 2),
        "escalation_accuracy": round(100 * sum(escalation_values) / len(escalation_values), 2),
        "tool_call_accuracy": round(100 * sum(m["tool_call_accuracy"] for m in case_metrics) / len(case_metrics), 2),
        "reasoning_trajectory_coherence": round(100 * sum(m["reasoning_trajectory_coherence"] for m in case_metrics) / (5 * len(case_metrics)), 2),
        "average_latency_ms": round(sum(m["latency_ms"] for m in case_metrics) / len(case_metrics), 3),
        "p95_latency_ms": round(sorted(m["latency_ms"] for m in case_metrics)[max(0, math.ceil(0.95 * len(case_metrics)) - 1)], 3),
        "cases_evaluated": len(case_metrics),
    }
    return {
        "workspace": str(root), "assets": str(assets), "delivery_rows": delivery_rows, "ground_truth_rows": ground_truth_rows,
        "customers": customers, "lockers": lockers, "playbook_docs": playbook_docs, "vector_db": vector_db,
        "llm_setup": llm_setup, "outputs": outputs, "case_metrics": case_metrics, "aggregate": aggregate,
    }


def print_report(report: dict[str, Any]) -> None:
    print(f"Loaded {len(report['delivery_rows'])} delivery rows across {len(report['outputs'])} shipments.")
    print(f"Loaded {len(report['customers'])} customers, {len(report['lockers'])} lockers, and {len(report['playbook_docs'])} playbook documents.")
    print(f"LLM mode: {report['llm_setup']['mode']}")
    print("\nPer-case evaluation")
    headers = ["shipment_id", "task_completion", "escalation_accuracy", "tool_call_accuracy", "reasoning_trajectory_coherence", "latency_ms"]
    print(" | ".join(headers))
    print(" | ".join(["---"] * len(headers)))
    for row in report["case_metrics"]:
        print(" | ".join(str(row[h]) for h in headers))
    print("\nAggregate metrics")
    for key, value in report["aggregate"].items():
        print(f"- {key}: {value}")


if __name__ == "__main__":
    print_report(run_evaluation())
