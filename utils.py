from pathlib import Path
from typing import Union


def ensure_parent_dir(file_path: Union[str, Path]) -> Path:
    p = Path(file_path)
    p.parent.mkdir(parents=True, exist_ok=True)  # crea todas las subcarpetas si faltan
    return p