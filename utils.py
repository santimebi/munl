from pathlib import Path


def ensure_parent_dir(file_path: str | Path) -> Path:
    p = Path(file_path)
    p.parent.mkdir(parents=True, exist_ok=True)  # crea todas las subcarpetas si faltan
    return p