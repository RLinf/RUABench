"""Packed-array CPU acceleration of the unchanged reference equations."""

import ast
import hashlib
from pathlib import Path

import numpy as np

from . import pickle_iron_oxygen_process as reference
from .pickle_iron_oxygen_kernel import (
    CELL_FIELDS,
    CONFIG_NAMES,
    GENERATED_AST_SHA256,
    SOURCE_AST_SHA256,
    STATE_NAMES,
    _kernel,
    _weighted_sum,
)

HERE = Path(__file__).parent
SOURCE = Path(reference.__file__)
Base = reference.PickleIronOxygenProcess


def _ast_hash(path, *, generated=False):
    tree = ast.parse(path.read_text())
    if generated:
        tree.body = [
            node
            for node in tree.body
            if not (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "GENERATED_AST_SHA256"
            )
        ]
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()


if _ast_hash(SOURCE) != SOURCE_AST_SHA256:
    raise RuntimeError("reference process changed; regenerate and validate its numerical kernel")
if _ast_hash(HERE / "pickle_iron_oxygen_kernel.py", generated=True) != GENERATED_AST_SHA256:
    raise RuntimeError("generated numerical kernel changed; regenerate and validate it")
FIELDS = CELL_FIELDS
STATES = STATE_NAMES
CONFIG = CONFIG_NAMES
BOOLS = {
    "in_flame",
    "in_jar",
    "lid_open",
    "on_gauze",
    "success",
    "current_reaction_success",
    "preparation_qualified_once",
}
_KERNEL_WARMED = False


def _warmup_numba_kernels(proc):
    global _KERNEL_WARMED
    if _KERNEL_WARMED:
        return
    # Pre-compile / load cached Numba kernels during reset before timed stepping
    # starts so worker step 1 never stalls waiting for JIT compilation.
    cells = proc._cells.copy()
    chem = np.empty_like(cells)
    proposed = np.empty_like(proc._proposed)
    state = proc._state_array.copy()
    for i, key in enumerate(STATES):
        state[i] = getattr(proc, key, 0.0)
    _weighted_sum(cells, proc._counts, 0)
    _kernel(
        1e-6,
        proc._config_array,
        state,
        cells,
        chem,
        proposed,
        proc._counts,
        proc._acid,
        proc._rinse,
        proc._starts,
        proc._section_ids,
        proc._section_counts,
        proc._metal_sections.copy(),
        proc._solid_sections.copy(),
    )
    _KERNEL_WARMED = True


class AcceleratedPickleProcess(Base):
    """Arrays are authoritative for group material; metadata stays in Base.

    Exact original subgroup ordering and shared-bath recurrence are preserved.
    _groups' cell payload is synchronized only for regroup/details/snapshots.
    Public scalar attributes and320 section lists remain current each substep.
    """

    def __init__(self, config=None):
        super().__init__(config)
        self._packed_ready = False
        self._config_array = np.asarray([self.config[k] for k in CONFIG], dtype=np.float64)
        self._state_array = np.zeros(len(STATES), dtype=np.float64)
        self._metal_sections = np.asarray(self._metal_section_fe, dtype=np.float64)
        self._solid_sections = np.asarray(self._solid_section_fe, dtype=np.float64)
        self._pack_groups()
        _warmup_numba_kernels(self)

    def _pack_groups(self):
        self._cells = np.asarray(
            [[getattr(cell, k) for k in FIELDS] for cell, _, _, _ in self._groups], dtype=np.float64
        )
        self._chem = np.empty_like(self._cells)
        self._proposed = np.empty(len(self._groups), dtype=np.float64)
        self._counts = np.asarray([len(ii) for _, ii, _, _ in self._groups], dtype=np.int64)
        self._acid = np.asarray([a for _, _, a, _ in self._groups], dtype=np.float64)
        self._rinse = np.asarray([r for _, _, _, r in self._groups], dtype=np.float64)
        starts = [0]
        ids = []
        counts = []
        for _, indices, _, _ in self._groups:
            sections = {}
            for index in indices:
                key = index // reference.CIRCUMFERENTIAL_SAMPLES
                sections[key] = sections.get(key, 0) + 1
            for key, value in sections.items():
                ids.append(key)
                counts.append(value)
            starts.append(len(ids))
        self._starts = np.asarray(starts, dtype=np.int64)
        self._section_ids = np.asarray(ids, dtype=np.int64)
        self._section_counts = np.asarray(counts, dtype=np.int64)
        self._packed_ready = True

    def _sync_groups(self):
        if not self._packed_ready:
            return
        self._groups = [
            (reference._Cell(*(float(x) for x in self._cells[g])), ii, a, r)
            for g, (_, ii, a, r) in enumerate(self._groups)
        ]

    def _regroup(self, acid, rinse):
        if (acid, rinse) == self._last_masks:
            return
        self._sync_groups()
        super()._regroup(acid, rinse)
        self._pack_groups()

    def _sum(self, name):
        if not getattr(self, "_packed_ready", False):
            return super()._sum(name)
        idx = FIELDS.index(name)
        if len(self._counts) == 1:
            return float(self._cells[0, idx] * self._counts[0])
        return _weighted_sum(self._cells, self._counts, idx)

    def _advance(self, h):
        for i, key in enumerate(STATES):
            self._state_array[i] = getattr(self, key, 0.0)
        prev_diss = (
            self.dissolved_metal_iron_g
            + self.dissolved_new_oxide_iron_g
            + self.jar_reacted_iron_g
            + self.outside_reacted_iron_g
        )
        _kernel(
            h,
            self._config_array,
            self._state_array,
            self._cells,
            self._chem,
            self._proposed,
            self._counts,
            self._acid,
            self._rinse,
            self._starts,
            self._section_ids,
            self._section_counts,
            self._metal_sections,
            self._solid_sections,
        )
        for i, key in enumerate(STATES):
            setattr(
                self,
                key,
                bool(self._state_array[i]) if key in BOOLS else float(self._state_array[i]),
            )
        cur_diss = (
            self.dissolved_metal_iron_g
            + self.dissolved_new_oxide_iron_g
            + self.jar_reacted_iron_g
            + self.outside_reacted_iron_g
        )
        if cur_diss != prev_diss:
            self._metal_section_fe[:] = self._metal_sections.tolist()
            self._solid_section_fe[:] = self._solid_sections.tolist()

    def observe(self, *, include_segments=True):
        if include_segments and self._segment_cache is None:
            self._sync_groups()
        return super().observe(include_segments=include_segments)

    def snapshot_patches(self, segment_index=None):
        self._sync_groups()
        return super().snapshot_patches(segment_index)
