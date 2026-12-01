from geant4_pybind import *


def _volume(point):
    touchable = point.GetTouchable()
    return touchable.GetVolume() if touchable is not None else None


class SteppingAction(G4UserSteppingAction):

    def __init__(self, evt_data):
        super().__init__()
        self.evt_data = evt_data
        self.run_manager = G4RunManager.GetRunManager()

    def UserSteppingAction(self, step):
        track = step.GetTrack()
        pre = step.GetPreStepPoint()
        post = step.GetPostStepPoint()
        event = self.run_manager.GetCurrentEvent()
        event_id = event.GetEventID() if event is not None else -1

        process = post.GetProcessDefinedStep()
        creator_process = track.GetCreatorProcess()
        process_name = process.GetProcessName() if process is not None else ""
        creator_process_name = (
            creator_process.GetProcessName() if creator_process is not None else ""
        )
        particle_name = track.GetParticleDefinition().GetParticleName()

        pre_volume = _volume(pre)
        post_volume = _volume(post)
        pre_material = pre.GetMaterial()
        post_material = post.GetMaterial()
        pre_position = pre.GetPosition()
        post_position = post.GetPosition()

        track_id = track.GetTrackID()
        parent_id = track.GetParentID()
        lineage_id = self.evt_data.RegisterTrack(
            event_id, track_id, parent_id, creator_process_name, particle_name
        )
        record = (
            self.evt_data.run_id,
            event_id,
            track_id,
            parent_id,
            lineage_id,
            track.GetCurrentStepNumber(),
            track.GetDefinition().GetPDGEncoding(),
            self.evt_data.RegisterName("particle", particle_name),
            self.evt_data.RegisterName("process", process_name),
            self.evt_data.RegisterName("process", creator_process_name),
            self.evt_data.RegisterName(
                "volume", pre_volume.GetName() if pre_volume is not None else ""
            ),
            self.evt_data.RegisterName(
                "volume", post_volume.GetName() if post_volume is not None else ""
            ),
            self.evt_data.RegisterName(
                "material", pre_material.GetName() if pre_material is not None else ""
            ),
            self.evt_data.RegisterName(
                "material", post_material.GetName() if post_material is not None else ""
            ),
            int(pre.GetStepStatus()),
            int(post.GetStepStatus()),
            int(track.GetTrackStatus()),
            pre_position.x / um,
            pre_position.y / um,
            pre_position.z / um,
            post_position.x / um,
            post_position.y / um,
            post_position.z / um,
            post.GetGlobalTime() / ps,
            pre.GetKineticEnergy() / keV,
            post.GetKineticEnergy() / keV,
            step.GetTotalEnergyDeposit() / keV,
            step.GetNonIonizingEnergyDeposit() / keV,
            step.GetStepLength() / um,
            track.GetTrackLength() / um,
        )
        self.evt_data.KeepStepData(record)
