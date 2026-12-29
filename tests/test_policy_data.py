"""Offline tests for policy data loading and validation.

These tests do not require any API credentials.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from utils.validation import (
    is_valid_api_key,
    validate_policies,
    validate_policy,
)

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "policies.json"


def _load_raw_policies():
    raw = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    return raw["policies"]


# ---------------------------------------------------------------------------
# Dataset integrity
# ---------------------------------------------------------------------------
def test_policies_file_exists_and_is_valid_json():
    assert DATA_FILE.exists(), "data/policies.json must exist"
    raw = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    assert "policies" in raw
    assert isinstance(raw["policies"], list)


def test_dataset_has_at_least_20_policies():
    policies = _load_raw_policies()
    assert len(policies) >= 20


def test_all_required_categories_present():
    required = {
        "Refunds", "Returns", "Exchanges", "Damaged products",
        "Lost parcels", "Delivery delays", "Order cancellations",
        "Payment methods", "Warranty", "Customer support",
    }
    categories = {p["category"] for p in _load_raw_policies()}
    assert required.issubset(categories)


def test_policy_ids_are_unique():
    policies = _load_raw_policies()
    ids = [p["policy_id"] for p in policies]
    assert len(ids) == len(set(ids))


def test_each_policy_has_required_fields():
    for policy in _load_raw_policies():
        for field in ("policy_id", "title", "category", "content",
                      "last_updated"):
            assert field in policy
            assert isinstance(policy[field], str)
            assert policy[field].strip(), f"{field} must not be empty"


def test_disclaimer_marks_data_as_fictional():
    raw = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    disclaimer = (raw.get("_disclaimer", "") + json.dumps(raw)).lower()
    assert "fictional" in disclaimer


# ---------------------------------------------------------------------------
# Validation logic
# ---------------------------------------------------------------------------
def test_validate_policy_accepts_good_policy():
    good = {
        "policy_id": "REF-001",
        "title": "Refund",
        "category": "Refunds",
        "content": "Refund within 30 days.",
        "last_updated": "2025-01-01",
    }
    assert validate_policy(good) == []


def test_validate_policy_rejects_missing_field():
    bad = {"policy_id": "X-1", "title": "t", "category": "c",
           "content": "x"}
    errors = validate_policy(bad)
    assert any("last_updated" in e for e in errors)


def test_validate_policy_rejects_empty_field():
    bad = {
        "policy_id": "",
        "title": "t",
        "category": "c",
        "content": "x",
        "last_updated": "2025-01-01",
    }
    errors = validate_policy(bad)
    assert any("policy_id" in e for e in errors)


def test_validate_policy_rejects_bad_date():
    bad = {
        "policy_id": "X-1",
        "title": "t",
        "category": "c",
        "content": "x",
        "last_updated": "2025/01/01",
    }
    errors = validate_policy(bad)
    assert any("YYYY-MM-DD" in e for e in errors)


def test_validate_policies_detects_duplicate_ids():
    result = validate_policies([
        {
            "policy_id": "DUP-1", "title": "a", "category": "c",
            "content": "x", "last_updated": "2025-01-01",
        },
        {
            "policy_id": "DUP-1", "title": "b", "category": "c",
            "content": "y", "last_updated": "2025-01-02",
        },
    ])
    assert result["valid"] is False
    assert any("Duplicate" in e for e in result["errors"])
    # The first (valid) policy is kept; the duplicate is dropped.
    assert len(result["valid_policies"]) == 1


def test_validate_policies_accepts_dataset():
    result = validate_policies(_load_raw_policies())
    assert result["valid"] is True
    assert len(result["valid_policies"]) == len(_load_raw_policies())


def test_validate_policies_rejects_non_list():
    result = validate_policies("not a list")
    assert result["valid"] is False


# ---------------------------------------------------------------------------
# API key validation
# ---------------------------------------------------------------------------
def test_valid_api_key_accepted():
    assert is_valid_api_key("AIza" + "a" * 40) is True


def test_empty_api_key_rejected():
    assert is_valid_api_key("") is False
    assert is_valid_api_key("   ") is False


def test_short_api_key_rejected():
    assert is_valid_api_key("short") is False


def test_whitespace_api_key_rejected():
    assert is_valid_api_key("AIza aaaa bbbb cccc dddd") is False


def test_non_string_api_key_rejected():
    assert is_valid_api_key(None) is False
    assert is_valid_api_key(12345) is False
