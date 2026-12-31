"""Single-response transport shared by the model and dispersion commands."""

import argparse
import json
import os
import sys
from contextlib import contextmanager, redirect_stdout


def json_option(sub):
    sub.add_argument("--json", action="store_true", help="return a mosaic.cli/1 JSON response")


class JsonParser(argparse.ArgumentParser):
    def error(self, message):
        raise argparse.ArgumentError(None, message)


def _flush_native():
    # A native library may have buffered stdout even when Python has flushed it.
    import ctypes

    try:
        flush = ctypes.CDLL(None).fflush
    except (AttributeError, OSError):
        return
    flush(None)


@contextmanager
def _diagnostics():
    """Separate both Python and file descriptor 1 from the reply stream."""
    fd = None
    if sys.stdout is sys.__stdout__ and sys.stderr is sys.__stderr__:
        sys.stdout.flush()
        fd = os.dup(1)
        os.dup2(2, 1)
    try:
        with redirect_stdout(sys.stderr):
            yield
    finally:
        if fd is not None:
            try:
                sys.__stdout__.flush()
                _flush_native()
            finally:
                os.dup2(fd, 1)
                os.close(fd)


def respond(argv, parser, run, describe_error, prepare=None):
    command = argv[0]
    if command == "models" and argv[1] in ("list", "info"):
        command += " " + argv[1]
    reply = {"schema": "mosaic.cli/1", "command": command}
    try:
        try:
            with _diagnostics():
                args = parser.parse_args(argv)
        except SystemExit as exc:
            if exc.code:
                raise
            result = {"help": True}
        else:
            # A process switch must inherit the original stdout pipe.
            if prepare:
                prepare(args)
            with _diagnostics():
                result = run(args)
        payload = json.dumps(dict(reply, ok=True, result=result, error=None), allow_nan=False)
    except Exception as exc:  # noqa: BLE001 - JSON boundary for third-party errors
        error = describe_error(exc, command)
        payload = json.dumps(dict(reply, ok=False, result=None, error=error), allow_nan=False)
        failed = True
    else:
        failed = False
    # json.dumps escapes non-ASCII (including surrogate escapes in filesystem paths).
    if sys.stdout is sys.__stdout__ and hasattr(sys.stdout, "buffer"):
        sys.stdout.buffer.write((payload + "\n").encode("utf-8"))
        sys.stdout.buffer.flush()
    else:
        print(payload)
    if failed:
        raise SystemExit(2)
