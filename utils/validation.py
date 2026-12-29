"""Validation helpers for PolicyFinder.

These functions check that policy data, API keys, and search results are
well-formed *before* we send anything to an external service. Keeping the
validation in one place makes the rest of the code simpler and safer.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

# Required top-level fields for every policy document.
REQUIRED_POLICY_FIELDS = ("policy_id", "title", "category", "content", "last_updated")

# A very loose ISO date pattern (YYYY-MM-DD). Good enough for our demo data.
_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def validate_policy(policy: Any) -> List[str]:
    """Return a list of human-readable errors for a single policy.

    An empty list means the policy is valid.
    """
    errors: List[str] = []
    if not isinstance(policy, dict):
        return ["Policy must be a JSON object (dictionary)."]

    # Check each required field exists and is a non-empty string.
    for field in REQUIRED_POLICY_FIELDS:
        value = policy.get(field)
        if value is None:
            errors.append(f"Missing required field '{field}'.")
        elif not isinstance(value, str):
            errors.append(f"Field '{field}' must be a string.")
        elif not value.strip():
            errors.append(f"Field '{field}' must not be empty.")

    policy_id = policy.get("policy_id")
    if policy_id and not isinstance(policy_id, str):
        errors.append("'policy_id' must be a string.")

    last_updated = policy.get("last_updated")
    if isinstance(last_updated, str) and last_updated.strip():
        if not _DATE_PATTERN.match(last_updated.strip()):
            errors.append(
                f"'last_updated' should use YYYY-MM-DD format, got '{last_updated}'."
            )

    return errors


def validate_policies(policies: Any) -> Dict[str, Any]:
    """Validate a whole list of policies.

    Returns a dict with:
        valid (bool): True when every policy passed validation.
        errors (list[str]): A combined list of error messages.
        valid_policies (list[dict]): Only the policies with no errors.
    """
    if not isinstance(policies, list):
        return {
            "valid": False,
            "errors": ["Policies must be provided as a JSON list."],
            "valid_policies": [],
        }

    all_errors: List[str] = []
    valid_policies: List[dict] = []
    seen_ids = set()

    for index, policy in enumerate(policies):
        policy_errors = validate_policy(policy)
        if policy_errors:
            all_errors.append(f"Policy #{index + 1}: " + "; ".join(policy_errors))
            continue

        pid = policy["policy_id"]
        if pid in seen_ids:
            all_errors.append(f"Duplicate policy_id '{pid}' detected.")
            continue

        seen_ids.add(pid)
        valid_policies.append(policy)

    return {
        "valid": len(all_errors) == 0,
        "errors": all_errors,
        "valid_policies": valid_policies,
    }


def is_valid_api_key(api_key: Any) -> bool:
    """Basic sanity check for a Gemini API key.

    We do not verify the key against the API here (that would require a
    network call). We only check that it looks plausible: a non-empty
    string that is at least 20 characters and contains no whitespace.
    Gemini keys typically begin with "AIza" but we keep this check lenient
    so it works if Google changes the format later.
    """
    if not isinstance(api_key, str):
        return False
    key = api_key.strip()
    if len(key) < 20:
        return False
    if any(ch.isspace() for ch in key):
        return False
    return True


def validate_search_results(results: Any) -> bool:
    """Ensure a search result payload is a list of dicts with id/doc/score."""
    if not isinstance(results, list):
        return False
    for item in results:
        if not isinstance(item, dict):
            return False
        if "policy_id" not in item or "similarity" not in item:
            return False
    return True
