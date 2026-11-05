"""Privacy Filter and PII Redaction Module.

Identifies and masks personally identifiable information (PII) including emails,
phone numbers (focusing on Indian telecom patterns), social handles, and URLs.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import re
from typing import Any, Dict, List, Tuple
from datetime import datetime, timezone

logger = logging.getLogger(__name__)


class PrivacyFilter:
    """Detects and redacts personal identifiers from code-mixed messages."""

    # Robust regex patterns
    EMAIL_PATTERN = re.compile(
        r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", re.IGNORECASE
    )
    # Indian phone numbers: +91 or 0 prefix, optional spaces/hyphens, followed by 10-digit mobile
    INDIAN_PHONE_PATTERN = re.compile(
        r"(?:(?:\+|0{0,2})91[\s-]?)?[6789]\d{9}\b|(?:(?:\+|0{0,2})91[\s-]?)?[6789]\d{4}[\s-]?\d{5}\b"
    )
    # Social media mentions and usernames
    USERNAME_PATTERN = re.compile(r"(?<!\w)@[a-zA-Z0-9_]{3,25}\b")
    # URLs and web links
    URL_PATTERN = re.compile(
        r"https?://(?:www\.)?[-a-zA-Z0-9@:%._+~#=]{1,256}\.[a-zA-Z0-9()]{1,6}\b(?:[-a-zA-Z0-9()@:%_+.~#?&/=]*)"
    )
    # IPv4 Addresses
    IPV4_PATTERN = re.compile(
        r"\b(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\b"
    )

    def __init__(self, mask_token: str = "[REDACTED]") -> None:
        self.mask_token = mask_token
        self.audit_log: List[Dict[str, Any]] = []

    def detect_pii(self, text: str) -> Dict[str, List[str]]:
        """Identify any PII entities present within the text string."""
        if not text or not isinstance(text, str):
            return {}

        detections: Dict[str, List[str]] = {
            "emails": self.EMAIL_PATTERN.findall(text),
            "phone_numbers": self.INDIAN_PHONE_PATTERN.findall(text),
            "usernames": self.USERNAME_PATTERN.findall(text),
            "urls": self.URL_PATTERN.findall(text),
            "ips": self.IPV4_PATTERN.findall(text),
        }
        # Filter empty categories
        return {k: v for k, v in detections.items() if v}

    def redact_pii(self, text: str) -> Tuple[str, List[str]]:
        """Mask PII entities with standard tokens and return sanitized text and applied tags."""
        if not text or not isinstance(text, str):
            return text, []

        sanitized = text
        applied_flags: List[str] = []

        if self.EMAIL_PATTERN.search(sanitized):
            sanitized = self.EMAIL_PATTERN.sub("[EMAIL]", sanitized)
            applied_flags.append("PII_EMAIL_REDACTED")

        if self.INDIAN_PHONE_PATTERN.search(sanitized):
            sanitized = self.INDIAN_PHONE_PATTERN.sub("[PHONE]", sanitized)
            applied_flags.append("PII_PHONE_REDACTED")

        if self.USERNAME_PATTERN.search(sanitized):
            sanitized = self.USERNAME_PATTERN.sub("[USERNAME]", sanitized)
            applied_flags.append("PII_USERNAME_REDACTED")

        if self.URL_PATTERN.search(sanitized):
            sanitized = self.URL_PATTERN.sub("[URL]", sanitized)
            applied_flags.append("URL_REDACTED")

        if self.IPV4_PATTERN.search(sanitized):
            sanitized = self.IPV4_PATTERN.sub("[IP]", sanitized)
            applied_flags.append("PII_IP_REDACTED")

        return sanitized, applied_flags

    def filter_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Apply PII inspection and redaction to a dataset record with audit logging."""
        updated = dict(record)
        raw_text = updated.get("original_text", "")
        msg_id = updated.get("message_id", "unknown_id")

        pii_detections = self.detect_pii(raw_text)
        if pii_detections:
            sanitized_text, flags = self.redact_pii(raw_text)
            existing_flags = list(updated.get("quality_flags", []))
            for f in flags:
                if f not in existing_flags:
                    existing_flags.append(f)
            updated["quality_flags"] = existing_flags
            # Update normalized_text if it's identical to original or not yet set
            if not updated.get("normalized_text") or updated.get("normalized_text") == raw_text:
                updated["normalized_text"] = sanitized_text

            # Record auditable entry WITHOUT exposing raw sensitive data
            audit_entry = {
                "message_id": msg_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "redactions": {k: len(v) for k, v in pii_detections.items()},
                "flags_applied": flags,
            }
            self.audit_log.append(audit_entry)

        return updated

    def filter_batch(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Filter a collection of records and maintain aggregated privacy audit trails."""
        return [self.filter_record(r) for r in records]

    def export_audit_log(self, output_path: Path | str) -> None:
        """Export privacy audit entries to JSON for compliance auditing."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.audit_log, f, indent=2)
        logger.info("Exported %d privacy audit records to %s", len(self.audit_log), path)
