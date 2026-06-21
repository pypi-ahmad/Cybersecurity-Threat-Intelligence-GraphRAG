"""Dataset ingestion utilities for MITRE ATT&CK STIX data."""

from __future__ import annotations

import copy
import json
import logging
import subprocess
from pathlib import Path
from typing import Any

from .settings import SETTINGS
from .utils import (
    ATTACK_DOMAIN_TO_BUNDLE_PATH,
    MITRE_CTI_DIR,
    SUPPORTED_STIX_TYPES,
    ensure_dirs,
    validate_attack_domains,
)

logger = logging.getLogger(__name__)


class MITRECTIIngestor:
    """Download, refresh, and load MITRE ATT&CK STIX bundle data."""

    def __init__(
        self,
        repo_url: str = "https://github.com/mitre/cti.git",
        cti_dir: Path = MITRE_CTI_DIR,
        attack_domains: list[str] | None = None,
    ) -> None:
        self.repo_url = repo_url
        self.cti_dir = cti_dir
        self.attack_domains = validate_attack_domains(attack_domains or SETTINGS.attack_domain_list)

    def _selected_domains(self, domains: list[str] | None = None) -> list[str]:
        """Return validated domains for the current operation."""
        return validate_attack_domains(domains or self.attack_domains)

    def ensure_domain_paths(
        self,
        force_update: bool = False,
        domains: list[str] | None = None,
    ) -> dict[str, Path]:
        """Ensure selected ATT&CK bundle files are available locally."""
        ensure_dirs()

        selected_domains = self._selected_domains(domains)
        domain_paths = {domain: ATTACK_DOMAIN_TO_BUNDLE_PATH[domain] for domain in selected_domains}

        all_available = all(path.exists() for path in domain_paths.values())
        if all_available and not force_update:
            logger.info("Using existing ATT&CK bundles for domains=%s", selected_domains)
            return domain_paths

        self.cti_dir.parent.mkdir(parents=True, exist_ok=True)
        if (self.cti_dir / ".git").exists():
            logger.info("Refreshing MITRE CTI repository in %s", self.cti_dir)
            subprocess.run(
                ["git", "-C", str(self.cti_dir), "pull", "--ff-only"],
                check=True,
                capture_output=True,
                text=True,
            )
        else:
            logger.info("Cloning MITRE CTI repository into %s", self.cti_dir)
            subprocess.run(
                ["git", "clone", "--depth", "1", self.repo_url, str(self.cti_dir)],
                check=True,
                capture_output=True,
                text=True,
            )

        missing = [str(path) for path in domain_paths.values() if not path.exists()]
        if missing:
            raise FileNotFoundError(
                "One or more ATT&CK bundle files are missing after clone/pull: "
                f"{missing}"
            )

        logger.info("ATT&CK bundle files ready for domains=%s", selected_domains)
        return domain_paths

    def ensure_dataset(self, force_update: bool = False) -> Path:
        """Backward-compatible dataset check returning a primary bundle path."""
        domain_paths = self.ensure_domain_paths(force_update=force_update)
        if "enterprise" in domain_paths:
            return domain_paths["enterprise"]
        return next(iter(domain_paths.values()))

    def load_bundle(self, bundle_path: Path) -> dict[str, Any]:
        """Load a STIX bundle JSON file from disk."""
        if not bundle_path.exists():
            raise FileNotFoundError(f"Bundle file not found: {bundle_path}. Run ensure_dataset() first.")

        with open(bundle_path, "r", encoding="utf-8") as file_handle:
            bundle = json.load(file_handle)

        if "objects" not in bundle:
            raise ValueError(f"Unexpected STIX bundle format: missing 'objects' key in {bundle_path}")
        return bundle

    def _load_domain_objects(self, domain: str, bundle_path: Path) -> list[dict[str, Any]]:
        """Load and annotate STIX objects from one domain."""
        bundle = self.load_bundle(bundle_path)
        annotated: list[dict[str, Any]] = []

        for obj in bundle.get("objects", []):
            entry = copy.deepcopy(obj)
            entry["_source_domains"] = [domain]
            entry["_source_domain"] = domain
            annotated.append(entry)

        logger.info("Loaded %d STIX objects from domain=%s", len(annotated), domain)
        return annotated

    @staticmethod
    def deduplicate_objects(objects: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Deduplicate STIX objects by ID and merge provenance metadata."""
        merged: dict[str, dict[str, Any]] = {}

        for obj in objects:
            stix_id = obj.get("id", "")
            if not stix_id:
                continue

            if stix_id not in merged:
                merged[stix_id] = copy.deepcopy(obj)
                continue

            existing = merged[stix_id]

            existing_domains = set(existing.get("_source_domains", []))
            current_domains = set(obj.get("_source_domains", []))
            all_domains = sorted(existing_domains | current_domains)
            existing["_source_domains"] = all_domains
            existing["_source_domain"] = ",".join(all_domains)

            # Keep richer textual description when duplicates differ.
            existing_desc = str(existing.get("description", ""))
            current_desc = str(obj.get("description", ""))
            if len(current_desc) > len(existing_desc):
                existing["description"] = current_desc

            # Merge external references by source_name + external_id + url key.
            refs: list[dict[str, Any]] = []
            seen_refs: set[tuple[str, str, str]] = set()
            for ref in [*(existing.get("external_references", []) or []), *(obj.get("external_references", []) or [])]:
                key = (
                    str(ref.get("source_name", "")),
                    str(ref.get("external_id", "")),
                    str(ref.get("url", "")),
                )
                if key in seen_refs:
                    continue
                seen_refs.add(key)
                refs.append(ref)
            if refs:
                existing["external_references"] = refs

        deduped = list(merged.values())
        logger.info("Deduplicated STIX objects from %d to %d", len(objects), len(deduped))
        return deduped

    def load_objects(
        self,
        bundle_path: Path | None = None,
        domains: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Load STIX objects from selected domains and deduplicate by ID.

        If `bundle_path` is provided, only that bundle is loaded and no cross-domain merge is applied.
        """
        if bundle_path is not None:
            bundle = self.load_bundle(bundle_path)
            objects = bundle.get("objects", [])
            logger.info("Loaded %d STIX objects from explicit path=%s", len(objects), bundle_path)
            return objects

        domain_paths = self.ensure_domain_paths(force_update=False, domains=domains)
        merged_objects: list[dict[str, Any]] = []

        for domain, path in domain_paths.items():
            merged_objects.extend(self._load_domain_objects(domain, path))

        return self.deduplicate_objects(merged_objects)

    def filter_supported_objects(self, objects: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Filter STIX objects to supported types for this project."""
        filtered = [obj for obj in objects if obj.get("type") in SUPPORTED_STIX_TYPES]
        logger.info("Filtered to %d supported STIX objects", len(filtered))
        return filtered



def load_mitre_cti_bundle(path: Path | None = None, domains: list[str] | None = None) -> list[dict[str, Any]]:
    """Backwards-compatible helper used by notebooks/scripts."""
    ingestor = MITRECTIIngestor()
    if path is None:
        ingestor.ensure_domain_paths(force_update=False, domains=domains)
    return ingestor.load_objects(bundle_path=path, domains=domains)
