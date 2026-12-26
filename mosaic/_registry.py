"""Public choices and adapter defaults. Keep discovery independent of torch."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Adapter:
    class_name: str
    options: tuple[str, ...] = ()
    # Explicitly named legacy adapters retain their original engine.
    default_engine: str = "auto"
    extra: str | None = None


ADAPTERS = {
    "tace": Adapter("TACE", ("convention",)),
    "mace": Adapter("MACE", ("head", "mace_fast"), "projected"),
    "nequip": Adapter("NequIP", ("model_key", "species_map"), "projected"),
    "sevennet": Adapter("SevenNet", ("modal",), "projected"),
    "chgnet": Adapter("CHGNet"),
    "mattersim": Adapter("MatterSim"),
    "tece": Adapter("TECE", extra="tace"),
    "prophet": Adapter("Prophet"),
    "schnet": Adapter("SchNet"),
    "graph": Adapter("GraphModel", ("spec",)),
}
BACKENDS = tuple(ADAPTERS)
OPTION_OWNER = {key: name for name, adapter in ADAPTERS.items() for key in adapter.options}
ENGINES = ("auto", "projected", "grouped", "graph", "edge", "product", "fields")
