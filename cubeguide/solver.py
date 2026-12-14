"""Validated Python cube solving with bounded, reusable solver tables."""
import os
import threading
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("RUBIK_SOLVER_CACHE_DIR", str(Path(__file__).resolve().parents[1] / ".cache" / "solver"))

from rubik_solver import Cube, init_solver, solve

ORDER = "URFDLB"
_lock = threading.Lock()


def validate_cube(facelets: str) -> Cube:
    if len(facelets) != 54 or any(f not in ORDER for f in facelets):
        raise ValueError("The cube must contain 54 stickers using U, R, F, D, L and B.")
    if any(facelets.count(f) != 9 for f in ORDER):
        raise ValueError("Each color must appear exactly nine times. Review the sticker colors.")
    if any(facelets[i * 9 + 4] != f for i, f in enumerate(ORDER)):
        raise ValueError("The six centers must match the instructed holding orientation.")
    try:
        cube = Cube.from_string(facelets)
        result = cube.verify()
        if result is not True:
            raise ValueError(str(result))
        if cube.as_string() != facelets:
            raise ValueError("Some sticker combinations are impossible. Check the scan orientation and colors.")
        return cube
    except (IndexError, KeyError, OverflowError) as exc:
        raise ValueError("Some pieces have impossible colors. Review the scans.") from exc


@lru_cache(maxsize=1)
def _initialize() -> bool:
    init_solver()
    return True


def solve_cube(facelets: str) -> dict:
    cube = validate_cube(facelets)
    if cube.is_solved():
        return {"moves": [], "states": [facelets]}
    with _lock:
        _initialize()
        algorithm = solve(cube.clone())
    if algorithm is None:
        raise ValueError("No solution found within the solver's move limit. Recheck the cube.")
    moves = algorithm.split()
    if any(move[0] not in ORDER or move[1:] not in ("", "'", "2") for move in moves):
        raise ValueError("The solution contains unsupported whole-cube or slice moves.")
    states = [facelets]
    for move in moves:
        cube.move(move)
        states.append(cube.as_string())
    if not cube.is_solved():
        raise RuntimeError("The calculated solution failed verification.")
    return {"moves": moves, "states": states}


def demo_state() -> str:
    return "URFDUUDDURFDDRLURLRFFBFRRLLUDFUDFBBDLBBULLDLBRBBFBRFUL"
