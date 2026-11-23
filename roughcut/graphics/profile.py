"""Load a client style profile (TOML). The profile lives with the client's material, never in the repo."""
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib


def load_profile(path) -> dict:
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise SystemExit(f"Style profile not found: {path}")
    p = tomllib.loads(path.read_text())
    p["_dir"] = path.parent
    p["_path"] = path
    for key in ("video", "fonts", "colors", "layout", "type", "scrims", "animation", "plan"):
        p.setdefault(key, {})
    p["video"].setdefault("width", 1920)
    p["video"].setdefault("height", 1080)
    p["video"].setdefault("fps", "24000/1001")
    return p


def font_files(p: dict) -> list[Path]:
    return [p["_dir"] / f["file"] for f in p["fonts"].get("files", [])]
