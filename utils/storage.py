import json
import os
from functools import lru_cache
from typing import Any, Dict, List


DATA_DIR = os.path.join(os.getcwd(), "data")
STORAGE_DIR = os.path.join(os.getcwd(), "storage")


def _ensure_dirs():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(STORAGE_DIR, exist_ok=True)


@lru_cache(maxsize=1)
def _default_rules() -> Dict[str, str]:
    default_path = os.path.join(DATA_DIR, "rules.defaults.json")
    if os.path.exists(default_path):
        with open(default_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "Confirmation": "Send appreciation + mark outreach as successful",
        "Objection": "Escalate to sales with context",
        "Escalation": "Tag support lead and prioritize response",
        "New Information": "Update CRM notes and route to owner",
        "Uncategorized": "Review manually and label",
    }


def load_rules() -> Dict[str, str]:
    _ensure_dirs()
    custom = os.path.join(STORAGE_DIR, "rules.json")
    if os.path.exists(custom):
        with open(custom, "r", encoding="utf-8") as f:
            return json.load(f)
    return _default_rules()


def save_rules(rules: Dict[str, str]) -> None:
    _ensure_dirs()
    path = os.path.join(STORAGE_DIR, "rules.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rules, f, indent=2, ensure_ascii=False)


def load_threads() -> List[Dict[str, Any]]:
    _ensure_dirs()
    path = os.path.join(DATA_DIR, "threads.sample.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def load_results() -> Dict[str, Any]:
    _ensure_dirs()
    path = os.path.join(STORAGE_DIR, "results.json")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_results(results: Dict[str, Any]) -> None:
    _ensure_dirs()
    path = os.path.join(STORAGE_DIR, "results.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def load_decisions() -> List[Dict[str, Any]]:
    _ensure_dirs()
    path = os.path.join(STORAGE_DIR, "decisions.json")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []


def append_decision(record: Dict[str, Any]) -> None:
    _ensure_dirs()
    path = os.path.join(STORAGE_DIR, "decisions.json")
    data = load_decisions()
    data.append(record)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
