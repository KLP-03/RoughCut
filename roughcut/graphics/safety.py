"""Where graphics mode may write. Everything it creates goes under a Projects folder; source footage,
decks and references are read only."""
from pathlib import Path


def check_output(out: Path, *sources: Path) -> Path:
    """Refuse to write outside a 'Projects' folder or inside any source folder."""
    out = Path(out).expanduser().resolve()
    if "Projects" not in out.parts:
        raise SystemExit(f"Refusing to write to {out}: graphics mode only writes inside a 'Projects' folder.")
    for src in sources:
        src = Path(src).expanduser().resolve()
        if out == src or src in out.parents:
            raise SystemExit(f"Refusing to write inside the source folder {src}.")
    return out
