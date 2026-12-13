"""Load the user's separately cloned, pinned DB dependency."""
from functools import lru_cache
import importlib
from pathlib import Path
import subprocess
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "third_party/DB"
REVISION = "65ca77a0bcfbd7114b916cf8a1e9ca85114286ce"


@lru_cache(maxsize=None)
def module(path):
    if not (DB / ".git").exists():
        raise RuntimeError("Run scripts/setup_upstream.sh or scripts/setup_upstream.ps1")
    actual = subprocess.check_output(["git","-C",str(DB),"rev-parse","HEAD"],text=True).strip()
    if actual != REVISION:
        raise RuntimeError("The external DB checkout has an unexpected revision")
    # Namespace packages avoid importing unrelated optional training dependencies.
    for name,folder in (("mtg_external",DB),("mtg_external.decoders",DB/"decoders"),
                        ("mtg_external.data",DB/"data"),("mtg_external.data.processes",DB/"data/processes"),
                        ("mtg_external.structure",DB/"structure"),
                        ("mtg_external.structure.representers",DB/"structure/representers"),
                        ("concern",DB/"concern")):
        if name not in sys.modules:
            package=types.ModuleType(name)
            package.__path__=[str(folder)]
            sys.modules[name]=package
    return importlib.import_module("mtg_external."+path)


@lru_cache(maxsize=1)
def representer():
    return module("structure.representers.seg_detector_representer").SegDetectorRepresenter(cmd={})
