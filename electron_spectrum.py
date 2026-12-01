"""Energy spectra of electrons produced directly by the primary lineage."""

from itertools import chain

import numpy as np

from track_data import load_dataset


def electron_birth_energies(dataset, *, event_id=None, primary_track_id=None,
                            creator_processes=None):
    """Return one birth energy (keV) per selected electron.

    Creator processes, when provided, are matched by exact Geant4 names.
    Files without a birth table raise rather than returning a false empty spectrum.
    """
    rows = dataset.secondary_electrons
    if rows is None:
        path = dataset.metadata.get("path", "dataset")
        raise ValueError(f"{path}: no electron birth table; use mode='primary+electrons'")
    selected = np.ones(len(rows), dtype=bool)
    if event_id is not None:
        selected &= rows["event_id"] == event_id
    if primary_track_id is not None:
        selected &= rows["primary_track_id"] == primary_track_id
    if creator_processes is not None:
        if isinstance(creator_processes, str):
            creator_processes = (creator_processes,)
        selected &= np.isin(
            dataset.resolve("process", rows["creator_process_id"]), creator_processes
        )
    return rows["kinetic_energy_keV"][selected]


def electron_spectrum(paths, bins_keV, *, creator_processes=None):
    """Sum electron counts across files and return (counts, bin edges in keV).

    Use explicit bin edges; energies outside those edges are not counted.
    For a spectrum at one projectile energy, pass only that energy's files.
    """
    edges = np.asarray(bins_keV, dtype=float)
    if (edges.ndim != 1 or len(edges) < 2
            or not np.all(np.isfinite(edges)) or not np.all(np.diff(edges) > 0)):
        raise ValueError("bins_keV must contain at least two finite, increasing edges")
    counts = np.zeros(len(edges) - 1, dtype=np.int64)
    paths = iter(paths)
    first_path = next(paths, None)
    if first_path is None:
        raise ValueError("no simulation files supplied")
    for path in chain((first_path,), paths):
        energies = electron_birth_energies(
            load_dataset(path), creator_processes=creator_processes
        )
        counts += np.histogram(energies, bins=edges)[0]
    return counts, edges
