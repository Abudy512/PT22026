"""Shared HTTP response and JSON request helpers for the web server."""

from __future__ import annotations

import json
import traceback
from typing import Any

from voiceforge.app_core import AppError

MAX_BODY_BYTES = 15 * 1024 * 1024


class VoiceForgeHttpMixin:
    """Response helpers used by the VoiceForge HTTP request handler."""

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")

        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)

        try:
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _send_error_json(
        self,
        status: int,
        message: str,
        code: str = "bad_request",
    ) -> None:
        self._send_json(status, {"ok": False, "error": message, "code": code})

    def _send_app_error(self, error: AppError) -> None:
        self._send_error_json(error.status, error.message, error.code)

    def _log_internal_error(self) -> None:
        print("[web] internal error:", flush=True)
        traceback.print_exc()

    def _send_internal_error(self) -> None:
        try:
            self._send_error_json(
                500,
                "The server could not complete the request. "
                "Please try again.",
                "internal_error",
            )
        except Exception:
            pass

    def _read_json_body(self) -> dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            raise AppError("Invalid request length.") from None

        if length <= 0:
            raise AppError("The request was empty.")

        if length > MAX_BODY_BYTES:
            raise AppError(
                "The request is too large.",
                code="request_too_large",
                status=413,
            )

        raw = self.rfile.read(length)

        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise AppError("The request was not valid JSON.") from None

        if not isinstance(payload, dict):
            raise AppError("The request was not valid JSON.")

        return payload
