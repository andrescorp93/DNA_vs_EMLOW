from geant4_pybind import *

class PhysicsList(G4VModularPhysicsList):

    def __init__(self):
        super().__init__()
        self.defaultCutValue = 10.*nm
        self.SetVerboseLevel(1)
        self.RegisterPhysics(G4DecayPhysics())
        self.RegisterPhysics(G4EmDNAPhysics_option5())
        # self.RegisterPhysics(G4EmDNAChemistry())
        self.RegisterPhysics(G4RadioactiveDecayPhysics())
        self.RegisterPhysics(G4OpticalPhysics())

    def SetCutsWithDefault(self):
        self.SetDefaultCutValue(self.defaultCutValue)
        self.SetCuts()


class QBBCEM4(G4VModularPhysicsList):
    """QBBC с Standard EM option4 и настройками микронного переноса."""

    def __init__(self, range_cut=1 * nm, final_range=10 * nm,
                 cut_energy_min=100 * eV):
        super().__init__()
        self.SetDefaultCutValue(range_cut)
        self.SetVerboseLevel(1)
        # Состав QBBC из Geant4 11.4; EM-конструктор выбран сразу при сборке.
        self.RegisterPhysics(G4EmStandardPhysics_option4())
        self.RegisterPhysics(G4EmExtraPhysics())
        self.RegisterPhysics(G4DecayPhysics())
        self.RegisterPhysics(G4HadronElasticPhysicsXS())
        self.RegisterPhysics(G4StoppingPhysics())
        self.RegisterPhysics(G4IonPhysicsXS())
        self.RegisterPhysics(G4IonElasticPhysics())
        self.RegisterPhysics(G4HadronInelasticQBBC())
        self.RegisterPhysics(G4ChargeExchangePhysics())
        self.RegisterPhysics(G4NeutronTrackingCut())
        self.RegisterPhysics(G4StepLimiterPhysics())

        # Настраивать после EM-конструктора: он устанавливает свои defaults.
        # final_range — параметр ограничения шага по остаточному пробегу,
        # а не production cut. Не допускать остановки на одном шаге в микронах.
        em = G4EmParameters.Instance()
        em.SetStepFunction(0.1, final_range)
        em.SetStepFunctionMuHad(0.05, final_range)
        em.SetStepFunctionLightIons(0.05, final_range)
        em.SetStepFunctionIons(0.05, final_range)

        # Range cut в 1 нм иначе упирается в стандартную границу 990 эВ.
        cuts = G4ProductionCutsTable.GetProductionCutsTable()
        cuts.SetEnergyRange(cut_energy_min, cuts.GetHighEdgeEnergy())
