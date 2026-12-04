"""Standalone Python worker. It receives JSON and exposes only role-scoped RPC."""

import builtins
import collections
import contextlib
import ctypes
import datetime
import decimal
import errno
import fractions
import functools
import heapq
import io
import itertools
import json
import math
import operator
import re
import resource
import statistics
import string
import sys

MODULES = {
    module.__name__: module
    for module in (
        collections,
        datetime,
        decimal,
        fractions,
        functools,
        heapq,
        itertools,
        json,
        math,
        operator,
        re,
        statistics,
        string,
    )
}
INPUT = sys.stdin
OUTPUT = sys.stdout
MAX_MESSAGE = 48 * 1024 * 1024
MAX_STDIO = 64 * 1024
MAX_SNAPSHOT = 24 * 1024 * 1024
MAX_TRACEBACK_FRAMES = 8


def restrict_process():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024**2, 512 * 1024**2))
    library = ctypes.CDLL("libseccomp.so.2")
    library.seccomp_init.argtypes = [ctypes.c_uint32]
    library.seccomp_init.restype = ctypes.c_void_p
    library.seccomp_rule_add.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint,
    ]
    library.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    library.seccomp_load.argtypes = library.seccomp_release.argtypes = [ctypes.c_void_p]
    filt = library.seccomp_init(0x00050000 | errno.EPERM)
    if not filt:
        raise RuntimeError("Could not create Linux syscall filter")
    try:
        for name in (
            "read",
            "write",
            "close",
            "fstat",
            "lseek",
            "mmap",
            "mprotect",
            "munmap",
            "mremap",
            "brk",
            "madvise",
            "futex",
            "clock_gettime",
            "clock_getres",
            "gettimeofday",
            "getrandom",
            "getpid",
            "gettid",
            "rt_sigreturn",
            "rt_sigaction",
            "rt_sigprocmask",
            "sigaltstack",
            "exit",
            "exit_group",
        ):
            number = library.seccomp_syscall_resolve_name(name.encode())
            if number < 0 or library.seccomp_rule_add(filt, 0x7FFF0000, number, 0):
                raise RuntimeError(f"Could not allow worker syscall {name}")
        if library.seccomp_load(filt):
            raise RuntimeError("Could not activate Linux syscall filter")
    finally:
        library.seccomp_release(filt)


class View(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def is_accepted(self):
        return self.get("status") == "ACCEPTED"


class BoundedOutput(io.StringIO):
    def write(self, value):
        remaining = MAX_STDIO - self.tell()
        if remaining > 0:
            super().write(value[:remaining])
        return len(value)


class ToolError(ValueError):
    pass


def send(message):
    OUTPUT.write(json.dumps(message, ensure_ascii=False, allow_nan=False) + "\n")
    OUTPUT.flush()


def receive():
    line = INPUT.readline(MAX_MESSAGE + 1)
    if not line:
        return None
    if not line.endswith("\n"):
        raise ValueError("Oversized worker message")
    return json.loads(line)


def view(value):
    if isinstance(value, dict):
        return View((key, view(item)) for key, item in value.items())
    if isinstance(value, list):
        return [view(item) for item in value]
    return value


def proxy(name):
    def call(*args, **kwargs):
        send({"kind": "tool", "tool": name, "args": args, "kwargs": kwargs})
        response = receive()
        if not response["ok"]:
            raise ToolError(response["message"])
        return view(response["data"])

    return call


def import_module(name, globals=None, locals=None, fromlist=(), level=0):
    if not level and name in MODULES:
        return MODULES[name]
    raise ImportError(f"Module {name!r} is unavailable in the restricted REPL")


def freeze_submission(namespace, protected, names):
    values = []
    used = 0
    for name in names:
        if name not in namespace or (name in protected and name != "context"):
            continue
        try:
            encoded = json.dumps(namespace[name], ensure_ascii=False, allow_nan=False).encode()
        except (TypeError, ValueError, RecursionError):
            values.append({"name": name, "available": False})
            continue
        size = len(encoded)
        available = size <= 16 * 1024 * 1024 and used + size <= MAX_SNAPSHOT
        entry = {"name": name, "available": available}
        if available:
            entry["value"] = json.loads(encoded)
            used += size
        values.append(entry)
    return values


def capture_error_frames(error, cell_names):
    """Keep the innermost REPL frames without collecting host paths or frame locals."""
    frames = collections.deque(maxlen=MAX_TRACEBACK_FRAMES)
    count = 0
    trace = error.__traceback__
    while trace is not None:
        code = trace.tb_frame.f_code
        if code.co_filename in cell_names:
            frames.append(
                {
                    "source_name": code.co_filename,
                    "line_number": trace.tb_lineno,
                    "function_name": code.co_name[:120],
                }
            )
            count += 1
        trace = trace.tb_next
    if not frames and isinstance(error, SyntaxError):
        if error.filename in cell_names and error.lineno is not None:
            frames.append(
                {
                    "source_name": error.filename,
                    "line_number": error.lineno,
                    "function_name": "<module>",
                }
            )
            count = 1
    return list(frames), count - len(frames)


def main():
    INPUT.reconfigure(encoding="utf-8")
    OUTPUT.reconfigure(encoding="utf-8")
    restrict_process()
    send({"kind": "ready"})
    config = receive()
    protected = {name: proxy(name) for name in config["tools"]}
    allowed = vars(builtins).copy()
    for name in ("open", "exit", "quit", "help", "breakpoint", "input"):
        allowed.pop(name, None)
    allowed["__import__"] = import_module
    protected.update(context=config["context"], __builtins__=allowed)
    if config["context_ref"] is not None:
        protected["context_ref"] = config["context_ref"]
    namespace = protected.copy()
    cell_names = set()
    while (message := receive()) is not None:
        out, err = BoundedOutput(), BoundedOutput()
        error_type = error_message = None
        error_frames, omitted_frames = [], 0
        source_name = message["source_name"]
        cell_names.add(source_name)
        snapshot = None
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                exec(compile(message["code"], source_name, "exec"), namespace)
                names = proxy("pending_submission_variables")()
                if names:
                    snapshot = freeze_submission(namespace, protected, names)
        except BaseException as error:
            error_type, error_message = type(error).__name__, str(error)[:4096]
            error_frames, omitted_frames = capture_error_frames(error, cell_names)
        finally:
            namespace.update(protected)
        send(
            {
                "kind": "execution",
                "execution_id": message["execution_id"],
                "success": error_type is None,
                "stdout": out.getvalue(),
                "stderr": err.getvalue(),
                "error_type": error_type,
                "error_message": error_message,
                "error_frames": error_frames,
                "omitted_frames": omitted_frames,
                "snapshot": snapshot,
            }
        )


if __name__ == "__main__":
    main()
