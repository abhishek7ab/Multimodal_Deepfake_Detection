"""Shared application limits and upload identity helpers (no ML dependencies)."""

from __future__ import annotations

MIB = 1024 * 1024
MAX_UPLOAD_BYTES = {"image": 10 * MIB, "audio": 25 * MIB, "video": 100 * MIB}


def validate_upload_size(modality: str, size: int) -> None:
    if size <= 0:
        raise ValueError("Uploaded file is empty.")
    limit = MAX_UPLOAD_BYTES[modality.lower()]
    if size > limit:
        raise ValueError(f"{modality.title()} upload exceeds the {limit // MIB} MiB limit.")


def result_matches_upload(stored: dict | None, filename: str, digest: str | None) -> bool:
    """Never present a result for a removed or replaced upload."""
    return bool(stored and digest and stored.get("filename") == filename
                and stored.get("sha256") == digest)
