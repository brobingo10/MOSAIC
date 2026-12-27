"""Public choices and adapter defaults. Keep discovery independent of torch."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Adapter:
    class_name: str
    options: tuple[str, ...] = ()
    # Historical constructor defaults. Normal public loads request auto.
    default_engine: str = "auto"
    extra: str | None = None
    package: str | None = None


ADAPTERS = {
    "tace": Adapter("TACE", ("convention",)),
    "mace": Adapter("MACE", ("head", "mace_fast"), "projected", package="mace-torch"),
    "nequip": Adapter("NequIP", ("model_key", "species_map"), "projected"),
    "sevennet": Adapter("SevenNet", ("modal",), "projected", package="sevenn"),
    "chgnet": Adapter("CHGNet"),
    "mattersim": Adapter("MatterSim"),
    "tece": Adapter("TECE", extra="tace"),
    "prophet": Adapter("Prophet", package="prophet-mlip"),
    "schnet": Adapter("SchNet", package="torch-geometric"),
    "graph": Adapter("GraphModel", ("spec",), package="torch"),
}
BACKENDS = tuple(ADAPTERS)
OPTION_OWNER = {key: name for name, adapter in ADAPTERS.items() for key in adapter.options}
ENGINES = ("auto", "projected", "grouped", "graph", "edge", "product", "fields")

ACCELERATION = (
    "auto",
    "off",
    "cover",
    "rows",
    "joint",
    "packed",
    "point",
    "invariant",
    "paired",
    "cuda",
)
