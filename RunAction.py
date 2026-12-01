from geant4_pybind import *

class RunAction(G4UserRunAction):

    def __init__(self, evt_data):
        super().__init__()
        self.evt_data = evt_data

    def BeginOfRunAction(self, aRun):
        # Вызывается в начале каждого рана
        print("RUN START ")
        self.evt_data.Reset(aRun.GetRunID())

    def EndOfRunAction(self, aRun):
        # Вызывается в конце каждого рана
        self.evt_data.DumpRunData(aRun.GetNumberOfEvent())
        print(f" Number of events: {aRun.GetNumberOfEvent()}")
        print("RUN END ")
