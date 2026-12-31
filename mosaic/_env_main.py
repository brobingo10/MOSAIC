"""Run this installation of MOSAIC with a selected interpreter's dependencies.

Launched as python -I /absolute/path/to/_env_main.py. Expose just this package,
never its containing site-packages directory or the current working directory.
"""

if __name__ == "__main__":
    import importlib.util
    import os
    import sys
    from pathlib import Path

    os.environ["MOSAIC_ENV"] = "current"
    os.environ["VIRTUAL_ENV"] = sys.prefix
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    os.environ.pop("PYTHONPATH", None)
    os.environ.pop("PYTHONHOME", None)
    spec = importlib.util.spec_from_file_location("mosaic", Path(__file__).with_name("__init__.py"))
    package = sys.modules["mosaic"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(package)
    from mosaic.cli import main

    main()
