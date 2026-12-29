"""Shared safe upload boundary for the unified and standalone HTTP services."""

from __future__ import annotations

import logging
from collections.abc import Callable

from fastapi import HTTPException, UploadFile

from media_validation import MAX_UPLOAD_BYTES, validate_upload_size

logger = logging.getLogger(__name__)
CHUNK_BYTES = 64 * 1024


def run_prediction(file: UploadFile, modality: str, predictor: Callable[..., dict]) -> dict:
    """Bound the application copy and call a blocking detector from a sync route."""
    limit = MAX_UPLOAD_BYTES[modality]
    payload = bytearray()
    try:
        while chunk := file.file.read(CHUNK_BYTES):
            if len(payload) + len(chunk) > limit:
                raise HTTPException(
                    status_code=413, detail=f"{modality.title()} upload exceeds the {limit // (1024 * 1024)} MiB limit."
                )
            payload.extend(chunk)
        try:
            validate_upload_size(modality, len(payload))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        return predictor(bytes(payload), filename=file.filename)
    except HTTPException:
        raise
    except Exception:
        logger.exception("Deepfake %s analysis failed", modality)
        raise HTTPException(status_code=500, detail="Analysis failed. Check the media and try again.") from None
