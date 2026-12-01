from __future__ import annotations

import argparse
import csv
from pathlib import Path
import subprocess
import sys

import numpy as np

from track_data import OUTPUT_MODES, average_stopping_power, load_dataset, volume_mask


def analyze_file(path, energy_MeV=np.nan, target_volume="physicIce"):
    dataset = load_dataset(path)
    results = []
    for event_id in dataset.event_ids:
        event_rows = dataset.steps[dataset.steps["event_id"] == event_id]
        roots = dataset.primary_roots(int(event_id))
        primary_track_ids = set()
        for root_track_id in roots:
            primary_track_ids.update(
                int(track_id)
                for track_id in np.unique(
                    dataset.primary_lineage(int(event_id), int(root_track_id))["track_id"]
                )
            )
        event_stat = dataset.event_stat(int(event_id))
        total_tracks = (
            int(event_stat["total_tracks"])
            if event_stat is not None
            else len(np.unique(event_rows["track_id"]))
        )
        secondary_tracks = total_tracks - len(primary_track_ids)
        for root_track_id in roots:
            lineage = dataset.primary_lineage(int(event_id), int(root_track_id))
            if target_volume and not dataset.legacy:
                selected = volume_mask(dataset, lineage, target_volume)
            else:
                selected = np.ones(len(lineage), dtype=bool)
            path_um = float(
                np.nansum(lineage["step_length_um"][selected], dtype=np.float64)
            )
            lineage_tracks = np.unique(lineage["track_id"])
            results.append(
                {
                    "file": str(path),
                    "energy_MeV": float(energy_MeV),
                    "event_id": int(event_id),
                    "root_track_id": int(root_track_id),
                    "lineage_tracks": len(lineage_tracks),
                    "secondary_tracks": secondary_tracks,
                    "path_um": path_um,
                    "stopping_power_keV_per_um": average_stopping_power(
                        lineage, selected, observable="kinetic_loss"
                    ),
                    "deposited_keV_per_um": average_stopping_power(
                        lineage, selected, observable="deposited"
                    ),
                    "legacy": dataset.legacy,
                }
            )
    return results


def analyze_outputs(paths, energies_MeV=None, target_volume="physicIce"):
    paths = [Path(path) for path in paths]
    if energies_MeV is None:
        energies_MeV = np.full(len(paths), np.nan)
    if len(paths) != len(energies_MeV):
        raise ValueError("paths and energies_MeV must have equal lengths")
    rows = []
    for path, energy in zip(paths, energies_MeV):
        rows.extend(analyze_file(path, energy, target_volume))
    return rows


def render_macro(particle, energy_MeV, output_paths, seeds=(100, 200), mode="primary"):
    commands = [
        "/run/initialize",
        f"/random/setSeeds {seeds[0]} {seeds[1]}",
        "/control/verbose 0",
        "/run/verbose 0",
        "/event/verbose 0",
        "/tracking/verbose 0",
        "/run/setCut 1 nm",
        f"/gun/particle {particle}",
        f"/gun/energy {energy_MeV:.12g} MeV",
        f"/output/mode {mode}",
    ]
    for path in output_paths:
        commands.extend((f"/output/path {Path(path).resolve()}", "/run/beamOn 1"))
    commands.append("/run/dumpCouples")
    return "\n".join(commands) + "\n"


def render_sweep_macro(particle, energy_outputs, seeds=(100, 200), mode="primary"):
    commands = [
        "/run/initialize",
        f"/random/setSeeds {seeds[0]} {seeds[1]}",
        "/control/verbose 0",
        "/run/verbose 0",
        "/event/verbose 0",
        "/tracking/verbose 0",
        "/run/setCut 1 nm",
        f"/gun/particle {particle}",
        f"/output/mode {mode}",
    ]
    for energy_MeV, output_paths in energy_outputs:
        commands.append(f"/gun/energy {energy_MeV:.12g} MeV")
        for path in output_paths:
            commands.extend((f"/output/path {Path(path).resolve()}", "/run/beamOn 1"))
    commands.append("/run/dumpCouples")
    return "\n".join(commands) + "\n"


def run_energy(
    particle,
    energy_MeV,
    replicates,
    output_dir,
    seeds=(100, 200),
    output_format="trackz",
    mode="primary",
):
    print(output_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths = [
        output_dir / f"output{replicate:03d}.{output_format}"
        for replicate in range(1, replicates + 1)
    ]
    macro_path = output_dir / "run.mac"
    log_path = output_dir / "run.log"
    macro_path.write_text(
        render_macro(particle, energy_MeV, output_paths, seeds, mode), encoding="ascii"
    )
    previous = {path: _output_signature(path) for path in output_paths}
    project_root = Path(__file__).resolve().parent
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(
            [sys.executable, str(project_root / "run.py"), str(macro_path.resolve())],
            cwd=project_root,
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    _verify_outputs(output_paths, previous)
    return output_paths


def run_sweep(
    particle,
    energies_MeV,
    replicates,
    output_root,
    seeds=(100, 200),
    output_format="trackz",
    mode="primary",
):
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    energy_outputs = []
    for energy_index, energy_MeV in enumerate(energies_MeV):
        directory = output_root / f"energy_{energy_index:04d}"
        directory.mkdir(parents=True, exist_ok=True)
        paths = [
            directory / f"output{replicate:03d}.{output_format}"
            for replicate in range(1, replicates + 1)
        ]
        energy_outputs.append((float(energy_MeV), paths))

    macro_path = output_root / "run.mac"
    log_path = output_root / "run.log"
    macro_path.write_text(
        render_sweep_macro(particle, energy_outputs, seeds, mode), encoding="ascii"
    )
    expected_paths = [path for _, paths in energy_outputs for path in paths]
    previous = {path: _output_signature(path) for path in expected_paths}
    project_root = Path(__file__).resolve().parent
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(
            [sys.executable, str(project_root / "run.py"), str(macro_path.resolve())],
            cwd=project_root,
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    _verify_outputs(expected_paths, previous)
    return energy_outputs


def _output_signature(path):
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_ino, stat.st_mtime_ns, stat.st_size


def _verify_outputs(paths, previous):
    missing = [path for path in paths if not path.exists()]
    unchanged = [
        path
        for path in paths
        if path.exists()
        and previous[path] is not None
        and _output_signature(path) == previous[path]
    ]
    if missing or unchanged:
        raise RuntimeError(
            f"simulation outputs missing: {len(missing)}, unchanged: {len(unchanged)}"
        )


def write_csv(rows, path):
    if not rows:
        raise ValueError("no analysis rows to write")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Run and analyze stopping-power simulations")
    parser.add_argument("--particle", default="e-")
    parser.add_argument("--energy", type=float, required=True, help="incident energy in MeV")
    parser.add_argument("--replicates", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=Path("temp"))
    parser.add_argument("--output-csv", type=Path, default=Path("stopping_power.csv"))
    parser.add_argument("--target-volume", default="physicIce")
    parser.add_argument(
        "--format", choices=("trackz", "npz", "h5", "root"), default="trackz"
    )
    parser.add_argument("--mode", choices=OUTPUT_MODES, default="primary")
    parser.add_argument("--run", action="store_true", help="run Geant4 before analysis")
    args = parser.parse_args()

    if args.run:
        paths = run_energy(
            args.particle,
            args.energy,
            args.replicates,
            args.output_dir,
            output_format=args.format,
            mode=args.mode,
        )
    else:
        paths = sorted(args.output_dir.glob(f"output*.{args.format}"))
        if not paths:
            parser.error(f"no output*.{args.format} files in {args.output_dir}")
    rows = analyze_outputs(paths, [args.energy] * len(paths), args.target_volume)
    write_csv(rows, args.output_csv)
    print(f"wrote {len(rows)} rows to {args.output_csv}")


if __name__ == "__main__":
    main()
