from pathlib import Path

SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
LABEL = (
    "Valid part images of FabriD_final, from capture groups not used to train YOLOv8m-seg or "
    "FabriMSSA-Net"
)


def listing(reference: Path) -> list[Path]:
    chosen: dict[str, Path] = {}
    for path in sorted(Path(reference).glob("*/images/*")):
        if path.is_file() and path.suffix.lower() in SUFFIXES:
            chosen.setdefault(path.name, path)
    return [chosen[name] for name in sorted(chosen)]
