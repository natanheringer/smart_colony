import os
import ctypes
from array import array
from typing import Tuple

from config import PHEROMONE_CELL, PHEROMONE_DIFFUSE, PHEROMONE_EVAP
from utils import Vec2


# Optional C acceleration -----------------------------------------------------
_HAVE_C = False
_c_evap_diffuse = None

_DLL_CANDIDATES = ["cpheromones.dll", "cpheromones.so", "cpheromones.dylib"]
_base_dir = os.path.dirname(__file__)
for _name in _DLL_CANDIDATES:
    _path = os.path.join(_base_dir, _name)
    if os.path.exists(_path):
        try:
            _lib = ctypes.CDLL(_path)
            _fn = _lib.evap_diffuse
            _fn.argtypes = [
                ctypes.POINTER(ctypes.c_float),  # to_food
                ctypes.POINTER(ctypes.c_float),  # to_nest
                ctypes.POINTER(ctypes.c_float),  # danger
                ctypes.c_int,  # rows
                ctypes.c_int,  # cols
                ctypes.c_float,  # evap
                ctypes.c_float,  # diffuse
            ]
            _fn.restype = None
            _c_evap_diffuse = _fn
            _HAVE_C = True
            break
        except OSError:
            continue


class PheromoneGrid:
    """Three-layer pheromone field stored in flat float arrays (row-major).

    - to_food: attracts searching ants outward toward food sources.
    - to_nest: attracts returning ants back to the nest.
    - danger: repels searching ants from recent deaths / enemy activity.
    """

    def __init__(self, width: int, height: int, cell: int = PHEROMONE_CELL):
        self.cell = cell
        self.cols = (width + cell - 1) // cell
        self.rows = (height + cell - 1) // cell
        size = self.rows * self.cols
        # flat, contiguous arrays of float32 – ideal for C/ctypes
        self.to_food = array("f", [0.0] * size)
        self.to_nest = array("f", [0.0] * size)
        self.danger = array("f", [0.0] * size)

    def _index(self, pos: Vec2) -> Tuple[int, int]:
        return int(pos.y // self.cell), int(pos.x // self.cell)

    def _flat_index(self, r: int, c: int) -> int:
        return r * self.cols + c

    def deposit(self, pos: Vec2, amount: float, to_food: bool):
        r, c = self._index(pos)
        if 0 <= r < self.rows and 0 <= c < self.cols:
            idx = self._flat_index(r, c)
            if to_food:
                self.to_food[idx] += amount
            else:
                self.to_nest[idx] += amount

    def deposit_danger(self, pos: Vec2, amount: float):
        r, c = self._index(pos)
        if 0 <= r < self.rows and 0 <= c < self.cols:
            idx = self._flat_index(r, c)
            self.danger[idx] += amount

    def evaporate_and_diffuse(self):
        """Evaporation + diffusion, optionally using C acceleration."""
        if _HAVE_C:
            size = self.rows * self.cols
            food_ptr = (ctypes.c_float * size).from_buffer(self.to_food)
            nest_ptr = (ctypes.c_float * size).from_buffer(self.to_nest)
            danger_ptr = (ctypes.c_float * size).from_buffer(self.danger)
            _c_evap_diffuse(
                food_ptr,
                nest_ptr,
                danger_ptr,
                self.rows,
                self.cols,
                ctypes.c_float(PHEROMONE_EVAP),
                ctypes.c_float(PHEROMONE_DIFFUSE),
            )
            return

        # pure Python fallback
        for r in range(self.rows):
            for c in range(self.cols):
                idx = self._flat_index(r, c)
                self.to_food[idx] *= PHEROMONE_EVAP
                self.to_nest[idx] *= PHEROMONE_EVAP
                self.danger[idx] *= (PHEROMONE_EVAP - 0.01)

        # simple 4-neighbour diffusion
        for grid in (self.to_food, self.to_nest, self.danger):
            for r in range(self.rows):
                for c in range(self.cols):
                    idx = self._flat_index(r, c)
                    v = grid[idx] * PHEROMONE_DIFFUSE
                    if v <= 0.01:
                        continue
                    share = v / 4
                    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < self.rows and 0 <= nc < self.cols:
                            nidx = self._flat_index(nr, nc)
                            grid[nidx] += share
                    grid[idx] -= v

    def _sample_layer(self, pos: Vec2, layer: array) -> float:
        r, c = self._index(pos)
        if 0 <= r < self.rows and 0 <= c < self.cols:
            return layer[self._flat_index(r, c)]
        return 0.0

    def sample(self, pos: Vec2, to_food: bool) -> float:
        layer = self.to_food if to_food else self.to_nest
        return self._sample_layer(pos, layer)

    def sample_danger(self, pos: Vec2) -> float:
        return self._sample_layer(pos, self.danger)

    # helpers for drawing without exposing internal layout
    def food_at_rc(self, r: int, c: int) -> float:
        return self.to_food[self._flat_index(r, c)]

    def nest_at_rc(self, r: int, c: int) -> float:
        return self.to_nest[self._flat_index(r, c)]

    def danger_at_rc(self, r: int, c: int) -> float:
        return self.danger[self._flat_index(r, c)]


