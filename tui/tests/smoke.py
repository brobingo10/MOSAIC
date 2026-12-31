#!/usr/bin/env python3
"""Exercise the real program in a pseudo-terminal. Only the test needs pyte."""

import argparse
import csv
import fcntl
import os
import pty
import select
import signal
import struct
import subprocess
import tempfile
import termios
import time
from pathlib import Path

import pyte

UP, DOWN, LEFT, RIGHT, TAB, ESC, ENTER = "\033[A", "\033[B", "\033[D", "\033[C", "\t", "\033", "\r"


class Session:
    def __init__(self, cmd, directory, cols=80, rows=24, *, env=None):
        self.fd, child = pty.openpty()
        self.screen = pyte.Screen(cols, rows)
        self.stream = pyte.ByteStream(self.screen)
        self.size(cols, rows)
        self.attrs = termios.tcgetattr(child)
        self.process = subprocess.Popen(
            cmd,
            cwd=directory,
            env=env if env is not None else dict(os.environ, TERM="xterm-256color"),
            stdin=child,
            stdout=child,
            stderr=child,
            start_new_session=True,
            close_fds=False,
        )
        os.close(child)

    def size(self, cols, rows, *, signal_resize=True):
        self.screen.resize(lines=rows, columns=cols)
        fcntl.ioctl(self.fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
        if signal_resize and hasattr(self, "process"):
            self.process.send_signal(signal.SIGWINCH)

    def send(self, keys):
        os.write(self.fd, keys.encode())

    def pump(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if not select.select([self.fd], [], [], max(0, end - time.monotonic()))[0]:
                break
            try:
                data = os.read(self.fd, 65536)
            except OSError:
                break
            if not data:
                break
            self.feed(data)

    def feed(self, data):
        self.stream.feed(data)

    def content(self):
        return "\n".join(s.rstrip() for s in self.screen.display)

    def wait(self, snippet, timeout=15):
        until = time.monotonic() + timeout
        while time.monotonic() < until:
            self.pump(0.06)
            if snippet in self.content():
                return
            if self.process.poll() is not None:
                break
        raise AssertionError(f"Expected {snippet!r}\n{self.content()}")

    def press(self):
        time.sleep(0.62)  # release between distinct operations in a legacy PTY
        self.send(ENTER)

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
        self.pump(0.25)
        self.process.wait(timeout=5)
        assert termios.tcgetattr(self.fd) == self.attrs
        os.close(self.fd)
        assert self.process.returncode == 0


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def smoke(binary, mosaic, folder, reference, verbose):
    out = folder / "saved results"
    t = Session(
        [binary, "--mosaic", mosaic, "--output-dir", out, "--example", "--no-images"], folder
    )

    def inspect(phrase):
        t.wait(phrase)
        if verbose:
            print(t.content(), flush=True)

    try:
        inspect("Enter Calculate bands")
        assert not list(out.glob("*.csv"))
        t.press()
        inspect("Row 1 of 287")
        rows = table(out / "demo.csv")
        assert len(rows) == 287 and len({r["segment"] for r in rows}) == 7
        assert sum(int(r["break_before"]) for r in rows) == 3
        assert len([k for k in rows[0] if k.startswith("nu_")]) == 12
        assert "<svg" in (out / "demo.svg").read_text()
        if reference:
            assert (out / "demo.csv").read_bytes() == reference.read_bytes()
        t.send("g41" + ENTER)
        inspect("Row 41 of 287")
        t.send(RIGHT)
        inspect("Jump from X to Y")
        t.send(ENTER)
        inspect(rows[41]["nu_1_THz"])
        assert rows[40]["qx"] != rows[41]["qx"]
        assert rows[40]["distance_A^-1"] == rows[41]["distance_A^-1"]
        t.size(112, 34)
        inspect("Full precision")
        t.send("f")
        inspect("File paths and execution details")
        t.send(ESC)
        t.pump(0.25)
        t.send("p")
        inspect("Enter Apply")
        t.send("GAMMA:0,0,0 X:.5,0,0 | Y:0,.5,-.5 GAMMA:0,0,0" + ENTER)
        inspect("Manual")
        t.send("3")
        inspect("Previous result")
        t.send("2")
        inspect("Enter Calculate bands")
        t.press()
        inspect("Row 1 of 82")
        assert sum(int(r["break_before"]) for r in table(out / "demo-02.csv")) == 1
        t.send("2" + TAB + DOWN + ENTER)
        inspect("Enter Calculate frequencies")
        t.press()
        inspect("Row 1 of 1")
        assert len(table(out / "demo-q.csv")) == 1
        t.send("2" + TAB + DOWN + ENTER)
        inspect("Enter Calculate mesh frequencies")
        t.press()
        inspect("Row 1 of 512")
        assert len(table(out / "demo-mesh.csv")) == 512
        t.send("q")
        t.pump(0.2)
    finally:
        t.close()
    assert len(list(out.glob("*.npz"))) == 1
    print("Passed example, manual jump, one q, mesh, precision, resize and terminal restoration.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("mosaic", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="mosaic test ") as work:
        smoke(
            args.binary.resolve(), args.mosaic.absolute(), Path(work), args.reference, args.verbose
        )
