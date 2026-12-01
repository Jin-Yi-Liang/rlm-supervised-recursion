"""Bridge the existing SIWC JSON-line exchange to the configured inference proxy."""

import http.client
import json
import ssl
import time
from threading import Lock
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
    """Use one in-flight exchange over the broker channel."""

    def __init__(self, outgoing: TextIO, incoming: TextIO, proxy: SiwcProxy):
        self.outgoing = outgoing
        self.incoming = incoming
        self.proxy = proxy
        self.lock = Lock()

    def send(self, message: dict[str, Any]) -> None:
        print(json.dumps(message, ensure_ascii=False), file=self.outgoing, flush=True)

    def receive(self, request_id: str) -> dict[str, Any]:
        line = self.incoming.readline()
        if not line:
            raise SiwcError("broker_closed", "SIWC broker closed its input channel")
        try:
            reply = json.loads(line)
        except ValueError:
            raise SiwcError("broker_protocol", "SIWC broker returned invalid JSON") from None
        if not isinstance(reply, dict) or reply.get("id") != request_id:
            raise SiwcError("broker_protocol", "SIWC broker replied to another request")
        return reply

    def __call__(self, payload: dict[str, Any], timeout: float, /) -> SiwcReply:
        with self.lock:
            request_id = uuid4().hex
            self.send(
                {"type": "inference", "id": request_id, "payload": payload, "timeout": timeout}
            )
            reply = self.receive(request_id)
            if reply.get("type") == "wire_request":
                authorization = reply.pop("authorization", None)
                if not isinstance(authorization, str) or not authorization.startswith("Bearer "):
                    raise SiwcError("broker_protocol", "SIWC broker omitted authorization")
                response = self.proxy.forward(payload, authorization, timeout)
                self.send({"type": "wire_response", "id": request_id, **response})
                reply = self.receive(request_id)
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
