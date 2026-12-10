"""Chargement du module à tester pour chaque exercice.

Tous les exercices ont un fichier `exercice.py` : on les charge par chemin
pour éviter les collisions de noms entre dossiers.

Variable d'environnement SOLUTION=1 : charge la solution de référence
(`solutions/<dossier>.py`) au lieu de `exercice.py`. Sert uniquement à
vérifier que les tests sont corrects.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parent


def load_exercise(test_file: str) -> ModuleType:
    """Charge `exercice.py` (ou la solution si SOLUTION=1) voisin de `test_file`."""
    folder = Path(test_file).resolve().parent
    if os.environ.get("SOLUTION") == "1":
        path = ROOT / "solutions" / f"{folder.name}.py"
    else:
        path = folder / "exercice.py"
    spec = importlib.util.spec_from_file_location(f"{folder.name}__module", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Impossible de charger {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
