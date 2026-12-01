from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


SCHEMA_VERSION = 3
NAME_TABLES = ("particle", "process", "volume", "material")
ELECTRON_OUTPUT_MODE = "primary+electrons"
OUTPUT_MODES = ("primary", "all", ELECTRON_OUTPUT_MODE)

SECONDARY_ELECTRON_DTYPE = np.dtype(
    [
        ("event_id", "<i4"),
        ("track_id", "<i4"),
        ("parent_id", "<i4"),
        ("primary_track_id", "<i4"),
        ("creator_process_id", "<i2"),
        ("kinetic_energy_keV", "<f8"),
    ]
)

STEP_DTYPE = np.dtype(
    [
        ("run_id", "<i4"),
        ("event_id", "<i4"),
        ("track_id", "<i4"),
        ("parent_id", "<i4"),
        ("lineage_id", "<i4"),
        ("step_number", "<i4"),
        ("pdg_id", "<i4"),
        ("particle_id", "<i2"),
        ("process_id", "<i2"),
        ("creator_process_id", "<i2"),
        ("pre_volume_id", "<i2"),
        ("post_volume_id", "<i2"),
        ("pre_material_id", "<i2"),
        ("post_material_id", "<i2"),
        ("pre_step_status", "i1"),
        ("post_step_status", "i1"),
        ("track_status", "i1"),
        ("pre_x_um", "<f4"),
        ("pre_y_um", "<f4"),
        ("pre_z_um", "<f4"),
        ("post_x_um", "<f4"),
        ("post_y_um", "<f4"),
        ("post_z_um", "<f4"),
        ("global_time_ps", "<f8"),
        ("pre_kinetic_energy_keV", "<f8"),
        ("post_kinetic_energy_keV", "<f8"),
        ("energy_deposit_keV", "<f4"),
        ("nonionizing_deposit_keV", "<f4"),
        ("step_length_um", "<f4"),
        ("track_length_um", "<f4"),
    ]
)

EVENT_STATS_DTYPE = np.dtype(
    [
        ("event_id", "<i4"),
        ("total_tracks", "<i4"),
        ("primary_lineage_tracks", "<i4"),
        ("stored_steps", "<i8"),
    ]
)


def is_charge_exchange(process_name: str) -> bool:
    return "G4DNAChargeIncrease" in process_name or "G4DNAChargeDecrease" in process_name


def same_projectile_family(first: str, second: str) -> bool:
    if not first or not second:
        return False
    families = (
        {"alpha", "alpha+", "helium"},
        {"proton", "hydrogen"},
    )
    return first == second or any(first in family and second in family for family in families)


@dataclass(frozen=True)
class TrackDataset:
    steps: np.ndarray
    names: dict[str, tuple[str, ...]]
    metadata: dict
    legacy: bool = False
    event_stats: np.ndarray | None = None
    secondary_electrons: np.ndarray | None = None

    def name(self, table: str, value: int) -> str:
        values = self.names[table]
        return values[value] if 0 <= value < len(values) else ""

    def resolve(self, table: str, values: np.ndarray) -> np.ndarray:
        lookup = np.asarray(self.names[table], dtype=str)
        result = np.full(np.shape(values), "", dtype=lookup.dtype if len(lookup) else "U1")
        valid = (values >= 0) & (values < len(lookup))
        result[valid] = lookup[values[valid]]
        return result

    @property
    def event_ids(self) -> np.ndarray:
        if self.event_stats is not None:
            return np.unique(self.event_stats["event_id"])
        return np.unique(self.steps["event_id"])

    def primary_roots(self, event_id: int) -> np.ndarray:
        rows = self.steps[
            (self.steps["event_id"] == event_id) & (self.steps["parent_id"] == 0)
        ]
        return np.unique(rows["track_id"])

    def track(self, event_id: int, track_id: int) -> np.ndarray:
        rows = self.steps[
            (self.steps["event_id"] == event_id) & (self.steps["track_id"] == track_id)
        ]
        return rows[np.argsort(rows["step_number"], kind="stable")]

    def lineage(self, event_id: int, lineage_id: int) -> np.ndarray:
        if not self.legacy and lineage_id in self.primary_roots(event_id):
            track_ids = self._projectile_lineage_track_ids(event_id, lineage_id)
            rows = self.steps[
                (self.steps["event_id"] == event_id)
                & np.isin(self.steps["track_id"], track_ids)
            ]
            return _order_lineage(rows, lineage_id)
        rows = self.steps[
            (self.steps["event_id"] == event_id)
            & (self.steps["lineage_id"] == lineage_id)
        ]
        if not len(rows):
            return rows
        return _order_lineage(rows, lineage_id)

    def primary_lineage(self, event_id: int, root_track_id: int | None = None) -> np.ndarray:
        roots = self.primary_roots(event_id)
        if not len(roots):
            return np.empty(0, dtype=STEP_DTYPE)
        if root_track_id is None:
            root_track_id = int(roots[0])
        if root_track_id not in roots:
            raise ValueError(f"track {root_track_id} is not primary in event {event_id}")
        if self.legacy:
            return self.lineage(event_id, root_track_id)
        track_ids = self._projectile_lineage_track_ids(event_id, root_track_id)
        rows = self.steps[
            (self.steps["event_id"] == event_id)
            & np.isin(self.steps["track_id"], track_ids)
        ]
        return _order_lineage(rows, root_track_id)

    def _projectile_lineage_track_ids(self, event_id: int, root_track_id: int) -> list[int]:
        event_rows = self.steps[self.steps["event_id"] == event_id]
        tracks = _group_indices(event_rows["track_id"])
        if root_track_id not in tracks:
            return []
        root_indices = tracks[root_track_id]
        root_particle = self.name(
            "particle", int(event_rows["particle_id"][root_indices[0]])
        )
        children: dict[int, list[int]] = {}
        for track_id, indices in tracks.items():
            parent_id = int(event_rows["parent_id"][indices[0]])
            children.setdefault(parent_id, []).append(track_id)

        result = [root_track_id]
        current_id = root_track_id
        while True:
            candidates = []
            for child_id in children.get(current_id, ()):
                indices = tracks[child_id]
                first = indices[np.argmin(event_rows["step_number"][indices])]
                particle = self.name(
                    "particle", int(event_rows["particle_id"][first])
                )
                creator = self.name(
                    "process", int(event_rows["creator_process_id"][first])
                )
                if is_charge_exchange(creator) and same_projectile_family(
                    root_particle, particle
                ):
                    candidates.append((float(event_rows["global_time_ps"][first]), child_id))
            if not candidates:
                break
            _, current_id = min(candidates)
            result.append(current_id)
        return result

    def event_stat(self, event_id: int):
        if self.event_stats is None:
            return None
        rows = self.event_stats[self.event_stats["event_id"] == event_id]
        if not len(rows):
            return None
        result = rows[0].copy()
        if not self.legacy:
            primary_tracks = set()
            for root_track_id in self.primary_roots(event_id):
                primary_tracks.update(
                    self._projectile_lineage_track_ids(event_id, int(root_track_id))
                )
            result["primary_lineage_tracks"] = len(primary_tracks)
        return result

    def summary(self) -> dict:
        return {
            "schema_version": self.metadata.get("schema_version", 1),
            "legacy": self.legacy,
            "steps": len(self.steps),
            "events": len(self.event_ids),
            "tracks": int(np.sum(self.event_stats["total_tracks"]))
            if self.event_stats is not None
            else len(np.unique(self.steps[["event_id", "track_id"]])),
            "lineages": len(np.unique(self.steps[["event_id", "lineage_id"]])),
        }


def load_dataset(path: str | Path) -> TrackDataset:
    path = Path(path)
    if path.suffix.lower() in (".h5", ".hdf5"):
        return _load_hdf5(path)
    if path.suffix.lower() == ".root":
        return _load_root(path)
    with np.load(path, allow_pickle=False) as archive:
        if "schema_version" not in archive:
            return _upgrade_legacy(archive["steps"], path)

        schema_version = int(archive["schema_version"].item())
        if schema_version != SCHEMA_VERSION:
            raise ValueError(
                f"unsupported schema version {schema_version}; expected {SCHEMA_VERSION}"
            )
        lengths = archive["chunk_lengths"].astype(np.int64, copy=False)
        steps = np.empty(int(np.sum(lengths)), dtype=STEP_DTYPE)
        offset = 0
        for chunk_index, length in enumerate(lengths):
            target = slice(offset, offset + int(length))
            for field in STEP_DTYPE.names:
                key = f"steps_{chunk_index:06d}__{field}"
                if key not in archive:
                    raise ValueError(f"missing column {key}")
                values = archive[key]
                if len(values) != length:
                    raise ValueError(f"invalid length for column {key}")
                steps[field][target] = values
            offset += int(length)

        names = {
            table: tuple(str(value) for value in archive[f"{table}_names"])
            for table in NAME_TABLES
        }
        metadata = json.loads(str(archive["metadata_json"].item()))
        metadata["path"] = str(path)
        metadata["schema_version"] = schema_version
        event_stats = (
            np.asarray(archive["event_stats"], dtype=EVENT_STATS_DTYPE)
            if "event_stats" in archive
            else _derive_event_stats(steps)
        )
        electrons = (
            np.asarray(archive["secondary_electrons"], dtype=SECONDARY_ELECTRON_DTYPE)
            if "secondary_electrons" in archive
            else None
        )
    return TrackDataset(
        steps=steps, names=names, metadata=metadata, event_stats=event_stats,
        secondary_electrons=electrons,
    )


def cumulative_path_um(rows: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    lengths = np.nan_to_num(rows["step_length_um"], nan=0.0)
    if mask is not None:
        lengths = np.where(mask, lengths, 0.0)
    return np.cumsum(lengths, dtype=np.float64)


def volume_mask(dataset: TrackDataset, rows: np.ndarray, volume_name: str) -> np.ndarray:
    try:
        volume_id = dataset.names["volume"].index(volume_name)
    except ValueError:
        return np.zeros(len(rows), dtype=bool)
    return rows["pre_volume_id"] == volume_id


def average_stopping_power(
    rows: np.ndarray,
    mask: np.ndarray | None = None,
    observable: str = "kinetic_loss",
) -> float:
    selected = (
        np.ones(len(rows), dtype=bool)
        if mask is None
        else np.array(mask, dtype=bool, copy=True)
    )
    lengths = rows["step_length_um"]
    if observable == "kinetic_loss":
        _, _, energy, unknown_transition = _lineage_energy_components(rows)
        if unknown_transition:
            return float("nan")
        selected &= np.isfinite(lengths) & (lengths > 0) & np.isfinite(energy)
        energy_loss = np.sum(energy[selected], dtype=np.float64)
    elif observable == "deposited":
        energy = rows["energy_deposit_keV"]
        selected &= np.isfinite(lengths) & (lengths > 0) & np.isfinite(energy)
        energy_loss = np.sum(
            rows["energy_deposit_keV"][selected], dtype=np.float64
        )
    else:
        raise ValueError("observable must be 'kinetic_loss' or 'deposited'")
    path_length = np.sum(lengths[selected], dtype=np.float64)
    if path_length == 0:
        return float("nan")
    return float(energy_loss / path_length)


def local_stopping_power(rows: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    selected = (
        np.ones(len(rows), dtype=bool)
        if mask is None
        else np.array(mask, dtype=bool, copy=True)
    )
    lengths = rows["step_length_um"]
    pre_energy, post_energy, loss, _ = _lineage_energy_components(rows)
    energy = 0.5 * (pre_energy + post_energy)
    selected &= np.isfinite(lengths) & (lengths > 0) & np.isfinite(loss)
    return energy[selected], loss[selected] / lengths[selected]


def lineage_energy_profile(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return continuous monotonic pre/post energies and per-step losses."""
    pre_energy, post_energy, loss, _ = _lineage_energy_components(rows)
    return pre_energy, post_energy, loss


def process_counts(dataset: TrackDataset, rows: np.ndarray) -> Counter:
    return Counter(dataset.resolve("process", rows["process_id"]))


def _lineage_energy_components(
    rows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    raw_loss = (
        rows["pre_kinetic_energy_keV"] - rows["post_kinetic_energy_keV"]
    ).copy()
    if not len(rows):
        empty = np.empty(0, dtype=np.float64)
        return empty, empty.copy(), empty.copy(), False

    tracks = _group_indices(rows["track_id"])
    unknown_transition = False
    for child_id, child_indices in tracks.items():
        child_first = child_indices[np.argmin(rows["step_number"][child_indices])]
        parent_id = int(rows["parent_id"][child_first])
        if parent_id == 0 or parent_id not in tracks:
            continue
        parent_indices = tracks[parent_id]
        parent_last = parent_indices[np.argmax(rows["step_number"][parent_indices])]
        continuation_energy = rows["pre_kinetic_energy_keV"][child_first]
        if not np.isfinite(continuation_energy):
            raw_loss[parent_last] = 0.0
            unknown_transition = True
            continue
        raw_loss[parent_last] = max(
            rows["pre_kinetic_energy_keV"][parent_last] - continuation_energy,
            0.0,
        )

    finite_initial = rows["pre_kinetic_energy_keV"][
        np.isfinite(rows["pre_kinetic_energy_keV"])
    ]
    if len(finite_initial):
        initial_energy = float(finite_initial[0])
    else:
        finite_post = rows["post_kinetic_energy_keV"][
            np.isfinite(rows["post_kinetic_energy_keV"])
        ]
        initial_energy = float(finite_post[0]) if len(finite_post) else float("nan")

    loss = np.zeros(len(rows), dtype=np.float64)
    pre_energy = np.empty(len(rows), dtype=np.float64)
    post_energy = np.empty(len(rows), dtype=np.float64)
    remaining = initial_energy
    for index, value in enumerate(raw_loss):
        pre_energy[index] = remaining
        candidate = max(float(value), 0.0) if np.isfinite(value) else 0.0
        applied = min(candidate, remaining) if np.isfinite(remaining) else float("nan")
        loss[index] = applied
        remaining = max(remaining - applied, 0.0) if np.isfinite(remaining) else float("nan")
        post_energy[index] = remaining
    if unknown_transition:
        pre_energy[:] = np.nan
        post_energy[:] = np.nan
        loss[:] = np.nan
    return pre_energy, post_energy, loss, unknown_transition


def _upgrade_legacy(raw_steps: np.ndarray, path: Path) -> TrackDataset:
    old = np.asarray(raw_steps).reshape(-1)
    steps = np.zeros(len(old), dtype=STEP_DTYPE)
    for field in (
        "particle_id",
        "process_id",
        "creator_process_id",
        "pre_volume_id",
        "post_volume_id",
        "pre_material_id",
        "post_material_id",
    ):
        steps[field] = -1
    for field in (
        "pre_x_um",
        "pre_y_um",
        "pre_z_um",
        "pre_kinetic_energy_keV",
        "step_length_um",
    ):
        steps[field] = np.nan

    particle_names, particle_ids = np.unique(old["part_name"], return_inverse=True)
    process_names, process_ids = np.unique(old["proc_name"], return_inverse=True)
    steps["event_id"] = 0
    steps["track_id"] = old["g4id"]
    steps["parent_id"] = old["parent_id"]
    steps["lineage_id"] = old["g4id"]
    steps["pdg_id"] = old["pdgid"]
    steps["particle_id"] = particle_ids
    steps["process_id"] = process_ids
    steps["post_x_um"] = old["x_um"]
    steps["post_y_um"] = old["y_um"]
    steps["post_z_um"] = old["z_um"]
    steps["global_time_ps"] = old["t_ps"]
    steps["post_kinetic_energy_keV"] = old["Ekin_keV"]
    steps["energy_deposit_keV"] = old["Edep_keV"]

    tracks = _group_indices(steps["track_id"])
    for indices in tracks.values():
        steps["step_number"][indices] = np.arange(1, len(indices) + 1)
        if len(indices) > 1:
            previous = indices[:-1]
            current = indices[1:]
            for pre_name, post_name in (
                ("pre_x_um", "post_x_um"),
                ("pre_y_um", "post_y_um"),
                ("pre_z_um", "post_z_um"),
                ("pre_kinetic_energy_keV", "post_kinetic_energy_keV"),
            ):
                steps[pre_name][current] = steps[post_name][previous]
            delta = np.column_stack(
                [
                    steps["post_x_um"][current] - steps["pre_x_um"][current],
                    steps["post_y_um"][current] - steps["pre_y_um"][current],
                    steps["post_z_um"][current] - steps["pre_z_um"][current],
                ]
            )
            steps["step_length_um"][current] = np.linalg.norm(delta, axis=1)

    names = {
        "particle": tuple(str(value) for value in particle_names),
        "process": tuple(str(value) for value in process_names),
        "volume": (),
        "material": (),
    }
    _infer_legacy_lineages(steps, names, tracks)
    metadata = {
        "path": str(path),
        "schema_version": 1,
        "limitations": (
            "event_id, first-step length, volumes, materials, statuses and creator processes "
            "were not recorded; charge-exchange lineages are inferred"
        ),
    }
    return TrackDataset(
        steps=steps,
        names=names,
        metadata=metadata,
        legacy=True,
        event_stats=_derive_event_stats(steps),
    )


def _infer_legacy_lineages(
    steps: np.ndarray,
    names: dict[str, tuple[str, ...]],
    tracks: dict[int, np.ndarray],
) -> None:
    particle_names = names["particle"]
    process_names = names["process"]
    children: dict[int, list[int]] = {}
    for track_id, indices in tracks.items():
        parent_id = int(steps["parent_id"][indices[0]])
        children.setdefault(parent_id, []).append(track_id)

    for root_id in sorted(children.get(0, [])):
        root_indices = tracks[root_id]
        root_particle = particle_names[int(steps["particle_id"][root_indices[0]])]
        current_id = root_id
        while True:
            current_indices = tracks[current_id]
            terminal_process = process_names[int(steps["process_id"][current_indices[-1]])]
            if "G4DNAC" not in terminal_process:
                break
            candidates = []
            for child_id in children.get(current_id, []):
                child_indices = tracks[child_id]
                child_particle = particle_names[int(steps["particle_id"][child_indices[0]])]
                if same_projectile_family(root_particle, child_particle):
                    candidates.append(child_id)
            if not candidates:
                break
            current_id = min(
                candidates,
                key=lambda child_id: abs(
                    steps["global_time_ps"][tracks[child_id][0]]
                    - steps["global_time_ps"][current_indices[-1]]
                ),
            )
            steps["lineage_id"][tracks[current_id]] = root_id


def _order_lineage(rows: np.ndarray, lineage_id: int) -> np.ndarray:
    tracks = _group_indices(rows["track_id"])
    parent_by_track = {
        track_id: int(rows["parent_id"][indices[0]])
        for track_id, indices in tracks.items()
    }
    children: dict[int, list[int]] = {}
    for track_id, parent_id in parent_by_track.items():
        children.setdefault(parent_id, []).append(track_id)

    def first_time(track_id):
        return float(np.min(rows["global_time_ps"][tracks[track_id]]))

    roots = [
        track_id
        for track_id, parent_id in parent_by_track.items()
        if track_id == lineage_id or parent_id not in tracks
    ]
    ordered_tracks = []
    visited = set()

    def visit(root_id):
        stack = [root_id]
        while stack:
            track_id = stack.pop()
            if track_id in visited:
                continue
            visited.add(track_id)
            ordered_tracks.append(track_id)
            child_ids = sorted(children.get(track_id, ()), key=first_time, reverse=True)
            stack.extend(child_ids)

    for root_id in sorted(roots, key=first_time):
        visit(root_id)
    for track_id in sorted(set(tracks) - visited, key=first_time):
        visit(track_id)

    indices = np.concatenate(
        [
            track_indices[np.argsort(rows["step_number"][track_indices], kind="stable")]
            for track_id in ordered_tracks
            for track_indices in (tracks[track_id],)
        ]
    )
    return rows[indices]


def _group_indices(values: np.ndarray) -> dict[int, np.ndarray]:
    if not len(values):
        return {}
    order = np.argsort(values, kind="stable")
    boundaries = np.flatnonzero(np.diff(values[order])) + 1
    groups = np.split(order, boundaries)
    return {int(values[group[0]]): group for group in groups}


def _derive_event_stats(steps: np.ndarray) -> np.ndarray:
    event_ids = np.unique(steps["event_id"])
    result = np.empty(len(event_ids), dtype=EVENT_STATS_DTYPE)
    for index, event_id in enumerate(event_ids):
        rows = steps[steps["event_id"] == event_id]
        primary_roots = np.unique(rows["track_id"][rows["parent_id"] == 0])
        primary_tracks = np.isin(rows["lineage_id"], primary_roots)
        result[index] = (
            event_id,
            len(np.unique(rows["track_id"])),
            len(np.unique(rows["track_id"][primary_tracks])),
            len(rows),
        )
    return result


def _load_hdf5(path: Path) -> TrackDataset:
    try:
        import h5py
    except ImportError as error:
        raise RuntimeError("HDF5 input requires: conda install h5py") from error
    with h5py.File(path, "r") as source:
        version = int(source.attrs["schema_version"])
        if version != SCHEMA_VERSION:
            raise ValueError(f"unsupported HDF5 schema version {version}")
        length = len(source["steps"][STEP_DTYPE.names[0]])
        steps = np.empty(length, dtype=STEP_DTYPE)
        for field in STEP_DTYPE.names:
            steps[field] = source["steps"][field][:]
        names = {
            table: tuple(
                value.decode() if isinstance(value, bytes) else str(value)
                for value in source["names"][table][:]
            )
            for table in NAME_TABLES
        }
        metadata = json.loads(source.attrs["metadata_json"])
        event_stats = np.asarray(source["event_stats"][:], dtype=EVENT_STATS_DTYPE)
        electrons = (
            np.asarray(source["secondary_electrons"][:], dtype=SECONDARY_ELECTRON_DTYPE)
            if "secondary_electrons" in source
            else None
        )
    metadata.update(path=str(path), schema_version=version)
    return TrackDataset(steps, names, metadata, event_stats=event_stats,
                        secondary_electrons=electrons)


def _load_root(path: Path) -> TrackDataset:
    try:
        import uproot
    except ImportError as error:
        raise RuntimeError("ROOT input requires: conda install -c conda-forge uproot") from error
    with uproot.open(path) as source:
        metadata = json.loads(str(source["metadata"]))
        version = int(metadata["schema_version"])
        if version != SCHEMA_VERSION:
            raise ValueError(f"unsupported ROOT schema version {version}")
        arrays = source["steps"].arrays(list(STEP_DTYPE.names), library="np")
        length = len(next(iter(arrays.values()))) if isinstance(arrays, dict) else len(arrays)
        steps = np.empty(length, dtype=STEP_DTYPE)
        for field in STEP_DTYPE.names:
            steps[field] = arrays[field]
        stats_arrays = source["event_stats"].arrays(library="np")
        if isinstance(stats_arrays, dict):
            event_stats = np.empty(
                len(next(iter(stats_arrays.values()))), dtype=EVENT_STATS_DTYPE
            )
            for field in EVENT_STATS_DTYPE.names:
                event_stats[field] = stats_arrays[field]
        else:
            event_stats = np.asarray(stats_arrays, dtype=EVENT_STATS_DTYPE)
        names = {table: tuple(metadata["names"][table]) for table in NAME_TABLES}
        electrons = None
        if "secondary_electrons" in source:
            tree = source["secondary_electrons"]
            arrays = tree.arrays(library="np")
            electrons = np.empty(tree.num_entries, dtype=SECONDARY_ELECTRON_DTYPE)
            for field in SECONDARY_ELECTRON_DTYPE.names:
                electrons[field] = arrays[field]
    metadata.update(path=str(path), schema_version=version)
    return TrackDataset(steps, names, metadata, event_stats=event_stats,
                        secondary_electrons=electrons)
