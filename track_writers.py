from __future__ import annotations

import io
import json
import os
from pathlib import Path
import zipfile

import numpy as np

from track_data import NAME_TABLES, SCHEMA_VERSION, SECONDARY_ELECTRON_DTYPE, STEP_DTYPE


def create_writer(path):
    suffix = Path(path).suffix.lower()
    if suffix in (".h5", ".hdf5"):
        return Hdf5TrackWriter(path)
    if suffix == ".root":
        return RootTrackWriter(path)
    if suffix == ".trackz":
        return ArchiveTrackWriter(path, zipfile.ZIP_LZMA)
    if suffix == ".npz":
        return ArchiveTrackWriter(path, zipfile.ZIP_DEFLATED, compresslevel=6)
    raise ValueError("output extension must be .npz, .trackz, .h5, .hdf5 or .root")


class AtomicWriter:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.temporary_path = self.path.with_name(self.path.name + ".tmp")
        self.temporary_path.unlink(missing_ok=True)

    def commit(self):
        os.replace(self.temporary_path, self.path)

    def abort(self):
        self._close()
        self.temporary_path.unlink(missing_ok=True)

    def _close(self):
        pass


class ArchiveTrackWriter(AtomicWriter):
    def __init__(self, path, compression, compresslevel=None):
        super().__init__(path)
        self.archive = zipfile.ZipFile(
            self.temporary_path,
            "w",
            compression=compression,
            compresslevel=compresslevel,
        )
        self.chunk_lengths = []

    def append(self, chunk):
        chunk_index = len(self.chunk_lengths)
        for field in STEP_DTYPE.names:
            self._write_array(f"steps_{chunk_index:06d}__{field}", chunk[field])
        self.chunk_lengths.append(len(chunk))

    def finish(self, metadata, names, event_stats, secondary_electrons=None):
        self._write_array("schema_version", np.asarray(SCHEMA_VERSION))
        self._write_array("metadata_json", np.asarray(json.dumps(metadata)))
        self._write_array("chunk_lengths", np.asarray(self.chunk_lengths, dtype=np.int64))
        self._write_array("event_stats", event_stats)
        if secondary_electrons is not None:
            self._write_array("secondary_electrons", secondary_electrons)
        for table in NAME_TABLES:
            self._write_array(f"{table}_names", np.asarray(names[table], dtype=str))
        self.archive.close()
        self.archive = None
        self.commit()

    def _write_array(self, name, array):
        output = io.BytesIO()
        np.save(output, array, allow_pickle=False)
        self.archive.writestr(f"{name}.npy", output.getvalue())

    def _close(self):
        if self.archive is not None:
            self.archive.close()
            self.archive = None


class Hdf5TrackWriter(AtomicWriter):
    def __init__(self, path):
        try:
            import h5py
        except ImportError as error:
            raise RuntimeError("HDF5 output requires: conda install h5py") from error
        super().__init__(path)
        self.h5py = h5py
        self.file = h5py.File(self.temporary_path, "w")
        self.steps = self.file.create_group("steps")
        self.length = 0
        for field in STEP_DTYPE.names:
            self.steps.create_dataset(
                field,
                shape=(0,),
                maxshape=(None,),
                dtype=STEP_DTYPE[field],
                chunks=True,
                compression="gzip",
                compression_opts=6,
                shuffle=True,
            )

    def append(self, chunk):
        end = self.length + len(chunk)
        for field in STEP_DTYPE.names:
            dataset = self.steps[field]
            dataset.resize((end,))
            dataset[self.length : end] = chunk[field]
        self.length = end

    def finish(self, metadata, names, event_stats, secondary_electrons=None):
        self.file.attrs["schema_version"] = SCHEMA_VERSION
        self.file.attrs["metadata_json"] = json.dumps(metadata)
        self.file.create_dataset("event_stats", data=event_stats)
        if secondary_electrons is not None:
            self.file.create_dataset(
                "secondary_electrons", data=secondary_electrons,
                compression="gzip", shuffle=True,
            )
        string_dtype = self.h5py.string_dtype(encoding="utf-8")
        name_group = self.file.create_group("names")
        for table in NAME_TABLES:
            name_group.create_dataset(table, data=np.asarray(names[table], dtype=string_dtype))
        self.file.close()
        self.file = None
        self.commit()

    def _close(self):
        if self.file is not None:
            self.file.close()
            self.file = None


class RootTrackWriter(AtomicWriter):
    def __init__(self, path):
        try:
            import uproot
        except ImportError as error:
            raise RuntimeError("ROOT output requires: conda install -c conda-forge uproot") from error
        super().__init__(path)
        self.uproot = uproot
        self.file = uproot.recreate(self.temporary_path, compression=uproot.ZSTD(9))
        branches = {field: STEP_DTYPE[field] for field in STEP_DTYPE.names}
        self.tree = self.file.mktree("steps", branches)

    def append(self, chunk):
        self.tree.extend({field: chunk[field] for field in STEP_DTYPE.names})

    def finish(self, metadata, names, event_stats, secondary_electrons=None):
        payload = dict(metadata)
        payload["schema_version"] = SCHEMA_VERSION
        payload["names"] = names
        self.file["metadata"] = json.dumps(payload)
        self.file["event_stats"] = {
            field: event_stats[field] for field in event_stats.dtype.names
        }
        if secondary_electrons is not None:
            branches = {field: SECONDARY_ELECTRON_DTYPE[field]
                        for field in SECONDARY_ELECTRON_DTYPE.names}
            tree = self.file.mktree("secondary_electrons", branches)
            if len(secondary_electrons):
                tree.extend({field: secondary_electrons[field] for field in branches})
        self.file.close()
        self.file = None
        self.commit()

    def _close(self):
        if self.file is not None:
            self.file.close()
            self.file = None
