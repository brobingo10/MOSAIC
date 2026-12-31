#!/usr/bin/env python3
"""Exercise SSH plot viewing, graphics negotiation and offline PNG export in real PTYs."""

import base64
import os
import struct
import sys
import tempfile
import time
from pathlib import Path

from smoke import ENTER, ESC, RIGHT, Session

SVG = b"""<svg xmlns="http://www.w3.org/2000/svg" width="200" height="100">
<rect width="200" height="100" fill="white"/>
<path d="M0 75 L100 35 M125 85 L200 10" stroke="navy" fill="none"/>
</svg>"""


def dimensions(png):
    assert png.startswith(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR")
    assert png.endswith(b"IEND\xaeB\x60\x82")
    return struct.unpack(">II", png[16:24])


class Terminal(Session):
    """The slave reports zero pixel sizes, as when SSH only passes character counts."""

    def __init__(self, cmd, folder, *, term="xterm-kitty", reply="yes", **extra):
        env = dict(os.environ)
        for key in ("STY", "TMUX", "DISPLAY", "WAYLAND_DISPLAY", "TERM_PROGRAM", "KITTY_WINDOW_ID"):
            env.pop(key, None)
        env.update(TERM=term, SSH_CONNECTION="client 5000 host 22", **extra)
        env["PATH"] = str(folder) + os.pathsep + env["PATH"]
        super().__init__(cmd, folder, env=env)
        self.reply = reply
        self.pending = self.png = b""
        self.queries = self.deletes = 0
        self.images = []
        self.params = {}
        self.shown = set()
        self.upload = None
        self.after_placement = b""

    def feed(self, data):
        if self.shown:
            self.after_placement += data
        self.pending += data
        while self.pending:
            before, marker, tail = self.pending.partition(b"\x1b_G")
            if not marker:
                keep = 2 if before.endswith(b"\x1b_") else int(before.endswith(b"\x1b"))
                super().feed(before[: len(before) - keep])
                self.pending = before[len(before) - keep :]
                return
            super().feed(before)
            command, end, rest = tail.partition(b"\x1b\\")
            if not end:
                self.pending = marker + tail
                return
            self.pending = rest
            header, _, content = command.partition(b";")
            params = dict(s.split("=", 1) for s in header.decode().split(","))
            action = params.get("a")
            if action == "q":
                self.queries += 1
                if self.reply == "silent":
                    continue
                ident = int(params["i"])
                if self.reply == "wrong":
                    ident += 1
                if self.reply == "slow":
                    time.sleep(0.30)
                    self.send("\033[6;20;10t")
                self.send(f"\033_Gi={ident};OK\033\\")
            elif action == "d":
                assert params["d"] == "I" and params["i"] in self.shown
                assert not self.png and self.upload is None, "old image cleared during transfer"
                self.shown.remove(params["i"])
                self.deletes += 1
            elif action == "p":
                assert params["i"] == self.params["i"]
                assert params["C"] == "1" and params["q"] == "2"
                assert self.upload is not None
                self.params.update(params)
                self.images.append(self.upload)
                self.upload = None
                self.shown.add(params["i"])
                self.after_placement = rest
                assert len(self.shown) <= 2
            else:
                if action == "t":
                    self.params = params
                    assert params["t"] == "d" and params["f"] == "100"
                    assert params["q"] == "2" and self.upload is None
                    assert not self.png and params["i"] not in self.shown
                else:
                    assert set(params) == {"q", "m"} and params["q"] == "2"
                assert 0 < len(content) <= 4096
                self.png += content
                if params["m"] == "0":
                    self.upload = base64.b64decode(self.png, validate=True)
                    assert int(self.params["S"]) == len(self.upload)
                    self.png = b""

    def picture(self, index):
        until = time.monotonic() + 10
        while len(self.images) <= index and time.monotonic() < until:
            self.pump(0.06)
        assert len(self.images) > index, self.content()
        return dimensions(self.images[index])


def direct(app, folder):
    plot = folder / "測定 with spaces.SVG"
    plot.write_bytes(SVG)
    args = [app, "--mosaic", folder / "no-backend", plot]
    t = Terminal(args, folder)
    try:
        t.wait("Save PNG")
        assert t.picture(0) == (960, 480)
        assert t.queries == 1 and t.params["c"] == "80" and t.params["r"] == "20"
        # An idle client must receive one repaint after the last chunk.
        t.pump(0.65)
        assert t.after_placement.count(b"\033[?25l") == 1
        assert not t.deletes and len(t.images) == 1
        t.send("0")
        t.pump(0.15)
        assert len(t.images) == 1
        t.send("+")
        t.wait("150%")
        assert t.picture(1) == (960, 528)
        t.send(RIGHT)
        t.picture(2)
        assert t.images[1] != t.images[2]
        t.send("0")
        t.picture(3)
        assert t.images[3] == t.images[0]
        # When the wrapper is the foreground process, SIGWINCH can be lost.
        t.size(112, 34, signal_resize=False)
        assert t.picture(4) == (1344, 672)
        t.send("f")
        t.wait("File paths")
        assert t.deletes == 5
        t.send(ESC)
        t.picture(5)
        t.send("n")
        t.wait("PNG saved on server")
        assert dimensions(plot.with_suffix(".png").read_bytes()) == (1920, 960)
        t.send(ESC)
        t.picture(6)
        t.send(ESC)
        t.wait("Choose an IFC file")
        assert t.deletes == len(t.images)
    finally:
        t.close()
    t = Terminal([app, plot.with_suffix(".png")], folder, term="xterm-256color", reply="slow")
    try:
        assert t.picture(0) == (800, 400)
        assert "c" not in t.params and "r" not in t.params
        assert "Save PNG" not in t.content()
    finally:
        t.close()
    # An SSH client can close the PTY without sending a key or a signal.
    t = Terminal(args, folder)
    try:
        t.picture(0)
        t.pump(0.4)
        os.close(t.fd)
        t.fd = None
        assert t.process.wait(timeout=4) == 0
    finally:
        if t.fd is not None:
            os.close(t.fd)
        if t.process.poll() is None:
            t.process.kill()
            t.process.wait(timeout=4)
    for options, config, queries in [
        (["--no-images"], {}, 0),
        ([], {"TMUX": "yes"}, 0),
        ([], {"term": "screen"}, 0),
        ([], {"term": "dumb"}, 0),
        ([], {"reply": "wrong"}, 1),
        ([], {"reply": "silent"}, 1),
    ]:
        t = Terminal(args + options, folder, **config)
        try:
            t.wait("Inline images unavailable")
            assert t.queries == queries and not t.images and not t.deletes
            if options:
                t.send("n")
                t.wait("PNG saved on server")
                assert (folder / "測定 with spaces-02.png").read_bytes() == plot.with_suffix(
                    ".png"
                ).read_bytes()
        finally:
            t.close()
    assert plot.read_bytes() == SVG
    print(
        "Passed direct SVG and PNG, zoom, pan, resize, caching, delayed SSH, disconnect, disabled and unconfirmed graphics."
    )


def recovery(app, folder):
    plot = folder / "invalid.svg"
    plot.write_text('<svg xmlns="http://www.w3.org/2000/svg"><text>THz</text></svg>')
    t = Terminal([app, plot], folder)
    try:
        t.wait("Cannot display image")
        t.wait("labels as paths")
        assert not t.images
        t.send(ESC)
        t.wait("Choose an IFC file")
        # A parse error on one plot must leave the negotiated protocol usable.
        good = folder / "valid.svg"
        good.write_bytes(SVG)
        t.send("o" + str(good) + ENTER)
        t.picture(0)
        t.send("f")
        t.wait("File paths")
        good.write_bytes(SVG.replace(b"navy", b"red"))
        t.send(ESC)
        t.picture(1)
        assert t.images[0] != t.images[1]
    finally:
        t.close()
    t = Terminal([app, plot, "--no-images"], folder)
    try:
        t.wait("Save PNG")
        t.send("n")
        t.wait("Cannot save PNG")
        assert "Change environment" not in t.content()
        assert not plot.with_suffix(".png").exists()
    finally:
        t.close()
    assert not (folder / "desktop-called").exists()
    t = Terminal([app, good], folder, DISPLAY=":test")
    try:
        t.picture(0)
        t.send("x")
        t.wait("Open on the remote host?")
        assert not (folder / "desktop-called").exists()
        t.send(RIGHT + ENTER)
        t.wait("Cannot open desktop viewer")
        assert "Change environment" not in t.content() and "Save PNG" in t.content()
        assert (folder / "desktop-called").is_file()
        (folder / "desktop-called").unlink()
    finally:
        t.close()
    if sys.platform.startswith("linux"):
        # The host may provide GIO without xdg-utils. Use only this stub in PATH.
        gio_only = folder / "gio only"
        gio_only.mkdir()
        gio = gio_only / "gio"
        gio.write_text('#!/bin/sh\nprintf "%s\\n" "$@" >viewer-arguments\n')
        gio.chmod(0o700)
        t = Terminal([app, good, "--no-images"], gio_only, DISPLAY=":test", PATH=str(gio_only))
        try:
            t.wait("Inline images unavailable")
            t.send("x")
            t.wait("Open on the remote host?")
            t.send(RIGHT + ENTER)
            t.wait("Inline images unavailable")
            assert (gio_only / "viewer-arguments").read_text().splitlines() == ["open", str(good)]
        finally:
            t.close()
    print(
        "Passed malformed SVG, refreshed source, failed export and explicit desktop launch recovery."
    )


def results(app, mosaic, folder):
    for inline in (True, False):
        dest = folder / ("inline" if inline else "plain")
        args = [app, "--mosaic", mosaic, "--example", "--output-dir", dest]
        if not inline:
            args.append("--no-images")
        t = Terminal(args, folder)
        try:
            t.wait("Enter Calculate bands")
            t.press()
            if inline:
                t.wait("Open image")
                preview = t.picture(0)
                t.send("o")
                t.wait("Arrows pan")
                full = t.picture(1)
                assert full[0] > preview[0] and full[1] > preview[1]
                t.send(ESC)
                t.picture(2)
                t.send("s")
            t.wait("Row 1 of 287")
            t.send("g42" + ENTER)
            t.wait("Jump from X to Y")
            before = {p: p.read_bytes() for p in dest.iterdir()}
            assert len(before) == 3
            t.send("o")
            if inline:
                t.picture(3)
                t.send("++")
                t.wait("200%")
                t.send("n")
            t.wait("PNG saved on server")
            assert dimensions((dest / "demo.png").read_bytes()) == (1920, 1363)
            assert all(p.read_bytes() == data for p, data in before.items())
            t.send(ESC)
            if inline:
                t.wait("200%")
                t.send(ESC)
            else:
                assert not t.queries and not t.images
            t.wait("Jump from X to Y")
            t.send("f")
            t.wait("demo.png")
            assert not (folder / "desktop-called").exists()
        finally:
            t.close()
    assert (folder / "inline/demo.png").read_bytes() == (folder / "plain/demo.png").read_bytes()
    print(
        "Passed inline and headless results. PNG export preserves the full chart, CSV, SVG, IFC and selected row."
    )


if __name__ == "__main__":
    binary = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory(prefix="mosaic graphics ") as temp:
        root = Path(temp)
        for cmd in ("xdg-open", "open"):
            fake = root / cmd
            fake.write_text("#!/bin/sh\necho unexpected >desktop-called\nexit 1\n")
            fake.chmod(0o700)
        direct(binary, root)
        recovery(binary, root)
        if len(sys.argv) > 2:
            results(binary, Path(sys.argv[2]).absolute(), root)
        assert not (root / "desktop-called").exists()
