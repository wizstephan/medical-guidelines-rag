"""Optional Langfuse tracing. If the Langfuse keys are not set this does nothing."""

from __future__ import annotations

import logging

from .config import Settings

log = logging.getLogger(__name__)


def langfuse_callbacks(settings: Settings) -> list:
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        return []
    try:
        import os

        os.environ.setdefault("LANGFUSE_PUBLIC_KEY", settings.langfuse_public_key)
        os.environ.setdefault("LANGFUSE_SECRET_KEY", settings.langfuse_secret_key)
        os.environ.setdefault("LANGFUSE_HOST", settings.langfuse_host)
        from langfuse.langchain import CallbackHandler

        return [CallbackHandler()]
    except Exception as exc:  # tracing must never break answering
        log.warning("Langfuse tracing disabled: %s", exc)
        return []
