from geant4_pybind import *

from track_data import ELECTRON_OUTPUT_MODE

class StackingAction(G4UserStackingAction):

    def __init__(self, evt_data):
        super().__init__()
        self.evt_data = evt_data
        self.run_manager = G4RunManager.GetRunManager()

    def ClassifyNewTrack(self, track):
        # Вызывается при классификации нового трека перед его транспортом.
        event = self.run_manager.GetCurrentEvent()
        event_id = event.GetEventID() if event is not None else -1
        creator_process = track.GetCreatorProcess()
        creator_process_name = (
            creator_process.GetProcessName() if creator_process is not None else ""
        )
        particle_name = track.GetParticleDefinition().GetParticleName()
        birth_energy_keV = (
            track.GetKineticEnergy() / keV
            if self.evt_data.mode == ELECTRON_OUTPUT_MODE and particle_name == "e-"
            else None
        )
        self.evt_data.RegisterTrack(
            event_id,
            track.GetTrackID(),
            track.GetParentID(),
            creator_process_name,
            particle_name,
            birth_energy_keV=birth_energy_keV,
        )
        return G4ClassificationOfNewTrack.fUrgent
