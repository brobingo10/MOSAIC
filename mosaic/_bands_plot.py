"""Matplotlib rendering, loaded only for a requested band plot."""

try:
    from matplotlib import rc_context
    from matplotlib.figure import Figure
except ImportError as exc:
    raise ImportError(
        "Band plots require Matplotlib. Run 'python -m pip install mosaic-ifc' or omit --plot."
    ) from exc


_SIZE = (3.45, 2.45)  # single journal column, inches
_GREEK = {"GAMMA": "Γ", "DELTA": "Δ", "LAMBDA": "Λ", "SIGMA": "Σ"}
_SUBSCRIPT = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def _symbol(label):
    name, _, suffix = label.partition("_")
    if suffix and suffix.isdecimal():
        return _GREEK.get(name, name) + suffix.translate(_SUBSCRIPT)
    return _GREEK.get(label, label)


def plot(bands, ax):
    if ax is None:
        from matplotlib import pyplot

        _, ax = pyplot.subplots(figsize=_SIZE, layout="constrained")
    for s in bands.segments:
        if s.start:
            ax.axvline(
                bands.distances[s.start],
                color="#849099" if s.break_before else "#ccd3d8",
                linestyle="--" if s.break_before else "-",
                linewidth=0.55,
                zorder=0,
            )
        rows = slice(s.start, s.stop)
        ax.plot(
            bands.distances[rows],
            bands.frequencies[rows],
            color="#145477",
            linewidth=0.8,
            solid_capstyle="butt",
        )
    ax.axhline(0, color="#a14c28", linewidth=0.65, linestyle=(0, (4, 3)), zorder=3)
    x, labels = zip(*bands.ticks)
    labels = ["|".join(_symbol(p) for p in text.split("|")) for text in labels]
    ax.set_xticks(x, labels)
    ax.set_xlim(0, x[-1])
    ax.set_ylabel("Frequency (THz)", fontsize=9)
    if bands.metadata.get("is_supercell"):
        ax.set_xlabel("Folded bands · primitive path labels", fontsize=8)
    ax.tick_params(labelsize=8, width=0.6, length=3)
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
    # Short segments can crowd multiple compound labels into a few points.
    # Stagger only colliding ticks, keeping the reciprocal metric unchanged.
    ax.figure.draw_without_rendering()
    margin = 2 * ax.figure.dpi / 72
    right_edges = []
    for tick in ax.xaxis.get_major_ticks():
        box = tick.label1.get_window_extent()
        for row, right in enumerate(right_edges):
            if box.x0 > right + margin:
                right_edges[row] = box.x1
                break
        else:
            row = len(right_edges)
            right_edges.append(box.x1)
        if row:
            tick.set_pad(tick.get_pad() + row * 11)
    return ax


def save_plot(bands, stream, suffix):
    if suffix not in (".pdf", ".svg"):
        raise ValueError("choose a .pdf or .svg file for the band plot")
    # No pyplot figure manager, GUI, or persistent rcParams changes for file export.
    with rc_context({"pdf.fonttype": 42, "path.simplify": False}):
        figure = Figure(figsize=_SIZE, layout="constrained")
        plot(bands, figure.subplots())
        figure.savefig(stream, format=suffix[1:])
