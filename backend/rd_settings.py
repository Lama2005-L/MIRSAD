import os
from pathlib import Path
from tempfile import TemporaryDirectory
from functools import lru_cache

ROOT = Path(os.environ.get("ROAD_TEAM_DIR", "/content/drive/MyDrive/Road Damage - Team Workspace")).expanduser()
JOUD, HODA, LAMA = [ROOT / (name+"_Final_Project_Models") for name in ("Joud","Hoda","Lama")]
_tmp = TemporaryDirectory(prefix="road_")
CACHE = Path(_tmp.name)

@lru_cache(None)
def find(name, folder=ROOT):
    paths = [p for p in folder.rglob(name) if p.is_file() and "__MACOSX" not in p.parts]
    if len(paths)!=1:
        raise FileNotFoundError(f"Expected one {name} under {folder}, found {paths}")
    return paths[0]
