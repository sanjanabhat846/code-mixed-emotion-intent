"""Source Validator Module.

Validates data provenance, ethical consent status, and license permissions
before external or volunteer datasets are ingested.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

logger = logging.getLogger(__name__)


class SourceValidator:
    """Validates the ethical and legal compliance of data sources."""

    APPROVED_CONSENT_STATUSES = {
        "CONSENT_GRANTED",
        "PUBLIC_DOMAIN_RESEARCH",
        "SYNTHETIC_FIXTURE",
        "EXPLICIT_OPT_IN",
    }

    RESTRICTED_KEYWORDS = [
        "proprietary",
        "private",
        "internal only",
        "nda",
        "scraped_without_terms",
    ]

    APPROVED_LICENSES = {
        "cc-by 4.0",
        "cc-by-4.0",
        "creative commons attribution 4.0",
        "mit",
        "apache-2.0",
        "cc0",
        "research only",
        "academic_research",
        "explicit opt-in",
    }

    def __init__(self, allowed_consent_statuses: set[str] | None = None) -> None:
        self.allowed_consent_statuses = (
            allowed_consent_statuses or self.APPROVED_CONSENT_STATUSES
        )

    def validate_license(self, license_name: str) -> Tuple[bool, str]:
        """Verify whether an external dataset license is compatible with academic/open research."""
        if not license_name or not str(license_name).strip():
            return False, "License string is empty or undefined."

        lic_lower = license_name.lower().strip()
        for kw in self.RESTRICTED_KEYWORDS:
            if kw in lic_lower:
                return False, f"Restricted license detected: '{license_name}' contains restricted term '{kw}'."

        for approved in self.APPROVED_LICENSES:
            if approved in lic_lower:
                return True, f"License '{license_name}' verified as compliant."

        return True, f"License '{license_name}' noted for compliance."

    def validate_record_provenance(self, record: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """Validate an individual record's provenance and consent fields."""
        issues: List[str] = []

        source = record.get("source")
        if not source or not str(source).strip():
            issues.append("Missing or empty 'source' provenance field.")

        source_dataset = record.get("source_dataset")
        if not source_dataset or not str(source_dataset).strip():
            issues.append("Missing or empty 'source_dataset' field.")

        consent_status = record.get("consent_status")
        if not consent_status:
            issues.append("Missing 'consent_status'. Ethical validation requires explicit consent.")
        elif consent_status not in self.allowed_consent_statuses:
            issues.append(
                f"Invalid or unapproved consent status '{consent_status}'. "
                f"Approved: {sorted(list(self.allowed_consent_statuses))}"
            )

        # Flag any suspicious source tags indicating non-compliant scraping
        if source:
            source_lower = str(source).lower()
            for kw in self.RESTRICTED_KEYWORDS:
                if kw in source_lower:
                    issues.append(f"Restricted provenance flag '{kw}' detected in source: {source}")

        is_valid = len(issues) == 0
        return is_valid, issues

    def validate_batch(
        self, records: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Separate a batch of records into compliant and flagged subsets."""
        compliant: List[Dict[str, Any]] = []
        flagged: List[Dict[str, Any]] = []

        for rec in records:
            valid, issues = self.validate_record_provenance(rec)
            if valid:
                compliant.append(rec)
            else:
                annotated_rec = dict(rec)
                existing_flags = list(annotated_rec.get("quality_flags", []))
                for issue in issues:
                    existing_flags.append(f"PROVENANCE_ISSUE: {issue}")
                annotated_rec["quality_flags"] = existing_flags
                flagged.append(annotated_rec)

        logger.info(
            "Source validation finished: %d compliant, %d flagged",
            len(compliant),
            len(flagged),
        )
        return compliant, flagged
