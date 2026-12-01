import os
from pathlib import Path

from geant4_pybind import *
import numpy as np

from track_data import (
    ELECTRON_OUTPUT_MODE,
    EVENT_STATS_DTYPE,
    NAME_TABLES,
    OUTPUT_MODES,
    SCHEMA_VERSION,
    SECONDARY_ELECTRON_DTYPE,
    STEP_DTYPE,
    is_charge_exchange,
    same_projectile_family,
)
from track_writers import create_writer


EVENT_INDEX = STEP_DTYPE.names.index("event_id")
LINEAGE_INDEX = STEP_DTYPE.names.index("lineage_id")


class EventDataMessenger(G4UImessenger):

    def __init__(self, evt_data):
        super().__init__()
        self.evt_data = evt_data
        self.directory = G4UIdirectory("/output/")
        self.directory.SetGuidance("Particle-track output control")
        self.path_cmd = G4UIcmdWithAString("/output/path", self)
        self.path_cmd.SetGuidance("Output path: .npz, .trackz, .h5 or .root")
        self.path_cmd.SetParameterName("path", False)
        self.path_cmd.AvailableForStates(G4State_PreInit, G4State_Idle)
        self.mode_cmd = G4UIcmdWithAString("/output/mode", self)
        self.mode_cmd.SetGuidance("Output mode: " + " | ".join(OUTPUT_MODES))
        self.mode_cmd.SetParameterName("mode", False)
        self.mode_cmd.AvailableForStates(G4State_PreInit, G4State_Idle)

    def SetNewValue(self, command, new_value):
        if command == self.path_cmd:
            self.evt_data.SetOutputPath(new_value)
        elif command == self.mode_cmd:
            self.evt_data.SetOutputMode(new_value)


class EventData:
    CHUNK_SIZE = 100_000

    def __init__(self):
        self.path = "output.trackz"
        self.mode = "all"
        self._writer = None
        self.messenger = EventDataMessenger(self)
        self.Reset()

    def Reset(self, run_id=-1):
        if self._writer is not None:
            self._writer.abort()
        self._writer = None
        self.run_id = run_id
        self._records = []
        self._secondary_electrons = []
        self._track_lineages = {}
        self._track_particles = {}
        self._primary_lineages = set()
        self._event_tracks = {}
        self._event_primary_tracks = {}
        self._stored_steps = {}
        self._name_to_id = {table: {} for table in NAME_TABLES}
        self._id_to_name = {table: [] for table in NAME_TABLES}

    def SetOutputPath(self, path):
        create_writer(path).abort()
        self.path = path
        if os.path.exists(path):
            print(f"WARNING: '{path}' will be replaced after a successful run")
        else:
            print(path)

    def SetOutputMode(self, mode):
        mode = mode.strip().lower()
        if mode not in OUTPUT_MODES:
            raise ValueError("output mode must be one of: " + ", ".join(OUTPUT_MODES))
        self.mode = mode
        print(f"output mode: {mode}")

    def RegisterName(self, table, name):
        if not name:
            return -1
        mapping = self._name_to_id[table]
        if name not in mapping:
            if len(mapping) >= np.iinfo(np.int16).max:
                raise OverflowError(f"too many values in {table} name table")
            mapping[name] = len(mapping)
            self._id_to_name[table].append(name)
        return mapping[name]

    def RegisterTrack(
        self, event_id, track_id, parent_id, creator_process_name, particle_name="",
        birth_energy_keV=None,
    ):
        key = (event_id, track_id)
        if key in self._track_lineages:
            return self._track_lineages[key]
        parent_key = (event_id, parent_id)
        if parent_id == 0:
            lineage_id = track_id
            self._primary_lineages.add((event_id, lineage_id))
        elif (
            is_charge_exchange(creator_process_name)
            and parent_key in self._track_lineages
            and same_projectile_family(
                self._track_particles.get(parent_key, ""), particle_name
            )
        ):
            lineage_id = self._track_lineages[parent_key]
        else:
            lineage_id = track_id
        if (self.mode == ELECTRON_OUTPUT_MODE and particle_name == "e-"
                and parent_id > 0 and birth_energy_keV is not None):
            parent_lineage = self._track_lineages.get(parent_key)
            if (event_id, parent_lineage) in self._primary_lineages:
                self._secondary_electrons.append((
                    event_id, track_id, parent_id, parent_lineage,
                    self.RegisterName("process", creator_process_name), birth_energy_keV,
                ))
        self._track_lineages[key] = lineage_id
        self._track_particles[key] = particle_name
        self._event_tracks.setdefault(event_id, set()).add(track_id)
        if (event_id, lineage_id) in self._primary_lineages:
            self._event_primary_tracks.setdefault(event_id, set()).add(track_id)
        return lineage_id

    def GetLineage(self, event_id, track_id):
        return self._track_lineages.get((event_id, track_id), track_id)

    def KeepStepData(self, data):
        event_id = data[EVENT_INDEX]
        lineage_id = data[LINEAGE_INDEX]
        if self.mode != "all" and (event_id, lineage_id) not in self._primary_lineages:
            return
        self._records.append(data)
        self._stored_steps[event_id] = self._stored_steps.get(event_id, 0) + 1
        if len(self._records) >= self.CHUNK_SIZE:
            self._flush_chunk()

    def DumpRunData(self, number_of_events=0):
        self._flush_chunk()
        if self._writer is None:
            self._writer = create_writer(self.path)
            self._writer.append(np.empty(0, dtype=STEP_DTYPE))
        metadata = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "number_of_events": number_of_events,
            "output_mode": self.mode,
            "format": Path(self.path).suffix.lower().lstrip("."),
            "units": {"length": "um", "time": "ps", "energy": "keV"},
        }
        event_ids = sorted(set(range(number_of_events)) | set(self._event_tracks))
        event_stats = np.empty(len(event_ids), dtype=EVENT_STATS_DTYPE)
        for index, event_id in enumerate(event_ids):
            event_stats[index] = (
                event_id,
                len(self._event_tracks.get(event_id, ())),
                len(self._event_primary_tracks.get(event_id, ())),
                self._stored_steps.get(event_id, 0),
            )
        names = {table: self._id_to_name[table] for table in NAME_TABLES}
        try:
            electrons = (
                np.asarray(self._secondary_electrons, dtype=SECONDARY_ELECTRON_DTYPE)
                if self.mode == ELECTRON_OUTPUT_MODE else None
            )
            self._writer.finish(metadata, names, event_stats, electrons)
        except Exception:
            self._writer.abort()
            raise
        finally:
            self._writer = None

    def _flush_chunk(self):
        if not self._records:
            return
        if self._writer is None:
            self._writer = create_writer(self.path)
        self._writer.append(np.asarray(self._records, dtype=STEP_DTYPE))
        self._records.clear()
