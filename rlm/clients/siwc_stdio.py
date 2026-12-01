"""Bridge the existing SIWC JSON-line exchange to the configured inference proxy."""

import http.client
import json
import ssl
import time
from queue import Empty, Queue
from threading import Lock, Thread
from typing import Any, TextIO
from uuid import uuid4

from rlm.clients.siwc import SiwcError, SiwcReply

HOST = "api.openai.com"
TERMINAL = {"response.completed", "response.failed", "response.incomplete", "error"}
TRANSIENT_HTTP = {502, 503, 504}
MAX_RESPONSE_BYTES = 32 * 1024 * 1024


def read_events(
    response: http.client.HTTPResponse, deadline: float
) -> tuple[str, dict[str, Any] | None]:
    lines: list[bytes] = []
    data: list[bytes] = []
    size = 0
    while time.monotonic() < deadline:
        line = response.readline(MAX_RESPONSE_BYTES + 1)
        if line:
            size += len(line)
            if size > MAX_RESPONSE_BYTES:
                raise ValueError("Responses stream is too large")
            lines.append(line)
        field = line.rstrip(b"\r\n")
        if field.startswith(b"data:"):
            data.append(field[5:].removeprefix(b" "))
        elif not field and data:
            event = json.loads(b"\n".join(data))
            data.clear()
            if isinstance(event, dict) and event.get("type") in TERMINAL:
                if not lines[-1].endswith(b"\n"):
                    lines.append(b"\n")
                if not line:
                    lines.append(b"\n")
                return b"".join(lines).decode(), event
        if not line:
            raise http.client.IncompleteRead(b"")
    raise TimeoutError("SIWC transport deadline reached")


class SiwcProxy:
    def __init__(self, host: str, port: int, *, max_attempts: int = 3):
        self.host = host
        self.port = port
        if max_attempts < 1:
            raise ValueError("SIWC proxy requires at least one transport attempt")
        self.max_attempts = max_attempts
        self.tls = ssl.create_default_context()

    def forward(
        self, payload: dict[str, Any], authorization: str, timeout: float
    ) -> dict[str, Any]:
        deadline = time.monotonic() + min(170, timeout)
        failures: list[str] = []
        for attempt in range(1, self.max_attempts + 1):
            try:
                reply = self.request(payload, authorization, deadline)
                if reply["status"] not in TRANSIENT_HTTP or attempt == self.max_attempts:
                    return reply | {"attempts": attempt, "failures": failures}
                failures.append(f"HTTP{reply['status']}")
            except (ssl.SSLCertVerificationError, ValueError) as exc:
                failures.append(type(exc).__name__)
                break
            except (OSError, http.client.HTTPException) as exc:
                failures.append(type(exc).__name__)
            if attempt == self.max_attempts or time.monotonic() + attempt >= deadline:
                break
            time.sleep(attempt)
        return {
            "transportError": failures[-1],
            "attempts": len(failures),
            "failures": failures,
        }

    def request(
        self, payload: dict[str, Any], authorization: str, deadline: float
    ) -> dict[str, Any]:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("SIWC transport deadline reached")
        connection = http.client.HTTPSConnection(
            self.host, self.port, timeout=min(15, remaining), context=self.tls
        )
        connection.set_tunnel(HOST, 443)
        try:
            connection.connect()
            if connection.sock is None:
                raise ConnectionError("SIWC proxy did not open a socket")
            connection.sock.settimeout(min(55, max(0.1, deadline - time.monotonic())))
            connection.request(
                "POST",
                "/v1/responses",
                body=json.dumps(payload, ensure_ascii=False).encode(),
                headers={
                    "Authorization": authorization,
                    "Content-Type": "application/json",
                    "Accept": "text/event-stream",
                },
            )
            response = connection.getresponse()
            content_type = response.getheader("content-type")
            completed_response = {}
            if response.status == 200 and (
                content_type is None
                or content_type.split(";", 1)[0].strip().lower() == "text/event-stream"
            ):
                body, terminal = read_events(response, deadline)
                completed_response = (terminal or {}).get("response") or {}
            else:
                binary = response.read(MAX_RESPONSE_BYTES + 1)
                if len(binary) > MAX_RESPONSE_BYTES:
                    raise ValueError("Responses body is too large")
                body = binary.decode()
            return {
                "status": response.status,
                "contentType": content_type,
                "requestId": response.getheader("x-request-id"),
                "body": body,
                "requestedReasoning": payload.get("reasoning"),
                "effectiveReasoning": completed_response.get("reasoning"),
                "reportedUsage": completed_response.get("usage"),
            }
        finally:
            connection.close()


class StdioSiwcTransport:
    """Match broker replies by request ID while preserving the caller's concurrency."""

    def __init__(
        self, outgoing: TextIO, incoming: TextIO, proxy: SiwcProxy, *, quota_fallback: bool = False
    ):
        self.outgoing = outgoing
        self.incoming = incoming
        self.proxy = proxy
        self.quota_fallback = quota_fallback
        self.write_lock = Lock()
        self.state_lock = Lock()
        self.pending: dict[str, Queue[dict[str, Any] | SiwcError]] = {}
        self.reader: Thread | None = None
        self.closed: SiwcError | None = None

    def send(self, message: dict[str, Any]) -> None:
        with self.write_lock:
            print(json.dumps(message, ensure_ascii=False), file=self.outgoing, flush=True)

    def read_replies(self) -> None:
        terminal = SiwcError("broker_closed", "SIWC broker closed its input channel")
        try:
            for line in self.incoming:
                reply = json.loads(line)
                if not isinstance(reply, dict) or not isinstance(reply.get("id"), str):
                    raise ValueError("missing reply ID")
                with self.state_lock:
                    if waiter := self.pending.get(reply["id"]):
                        waiter.put_nowait(reply)
        except (ValueError, OSError):
            terminal = SiwcError("broker_protocol", "SIWC broker returned an invalid reply")
        finally:
            with self.state_lock:
                self.closed = terminal
                for waiter in self.pending.values():
                    waiter.put_nowait(terminal)

    def receive(self, waiter: Queue[dict[str, Any] | SiwcError], deadline: float) -> dict[str, Any]:
        try:
            reply = waiter.get(timeout=max(0, deadline - time.monotonic()))
        except Empty:
            raise SiwcError(
                "broker_timeout", "SIWC broker did not reply before the deadline"
            ) from None
        if isinstance(reply, SiwcError):
            raise reply
        return reply

    def __call__(self, payload: dict[str, Any], timeout: float, /) -> SiwcReply:
        request_id = uuid4().hex
        waiter: Queue[dict[str, Any] | SiwcError] = Queue()
        deadline = time.monotonic() + min(timeout, 180) + 5
        with self.state_lock:
            if self.closed is not None:
                raise self.closed
            self.pending[request_id] = waiter
            if self.reader is None:
                self.reader = Thread(target=self.read_replies, daemon=True)
                self.reader.start()
        try:
            request = {
                "type": "inference",
                "id": request_id,
                "payload": payload,
                "timeout": timeout,
            }
            if self.quota_fallback:
                request["quota_fallback"] = True
            self.send(request)
            reply = self.receive(waiter, deadline)
            for _ in range(2 if self.quota_fallback else 1):
                if reply.get("type") != "wire_request":
                    break
                authorization = reply.pop("authorization", None)
                if not isinstance(authorization, str) or not authorization.startswith("Bearer "):
                    raise SiwcError("broker_protocol", "SIWC broker omitted authorization")
                response = self.proxy.forward(
                    payload, authorization, max(0, deadline - time.monotonic() - 5)
                )
                self.send({"type": "wire_response", "id": request_id, **response})
                reply = self.receive(waiter, deadline)
            if reply.get("type") == "wire_request":
                raise SiwcError("broker_protocol", "Unexpected additional SIWC wire request")
            if "error" in reply:
                detail = reply["error"]
                raise SiwcError(
                    detail.get("code", "broker_error"),
                    detail.get("message", "SIWC request failed"),
                    status=detail.get("status"),
                    usage=reply.get("usage"),
                    upstream=reply.get("upstream"),
                )
            if not isinstance(reply.get("text"), str):
                raise SiwcError("broker_protocol", "SIWC broker omitted completion text")
            return SiwcReply(reply["text"], reply.get("usage"), reply.get("upstream"))
        finally:
            with self.state_lock:
                self.pending.pop(request_id, None)
