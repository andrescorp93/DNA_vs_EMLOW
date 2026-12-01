# Track output formats

The output backend is selected by `/output/path` extension:

| Extension | Backend | Use case |
| --- | --- | --- |
| `.trackz` | columnar NumPy arrays, LZMA | smallest files, energy sweeps |
| `.npz` | columnar NumPy arrays, DEFLATE | faster general-purpose output |
| `.h5`, `.hdf5` | chunked HDF5, gzip + shuffle | interoperability and partial reads |
| `.root` | ROOT TTree, ZSTD | ROOT-based analysis |

HDF5 and ROOT are optional because they are not installed in the base `geant`
environment:

```bash
conda install -n geant h5py
conda install -n geant -c conda-forge uproot
```

For stopping-power sweeps, store only the primary lineage:

```text
/output/mode primary
/output/path results/output001.trackz
```

The event metadata still contains total track and primary-lineage track counts,
so secondary multiplicity remains available without storing secondary steps.
Use `/output/mode all` when full cascade visualization is required.

Run one energy:

```bash
conda run -n geant python sp_calc.py \
  --particle proton --energy 10 --replicates 20 \
  --format trackz --mode primary --output-dir sweep/10MeV --run
```

`run_sweep()` writes all energy points in one Geant4 process. This avoids repeated
physics initialization and is the preferred API for dense energy grids.

## Secondary-electron energy spectrum

Set `OUTPUT_MODE = "primary+electrons"` in `macros_run.ipynb` (or use
`--mode primary+electrons` in the CLI, `/output/mode primary+electrons` in a
Geant4 macro). Use a new output directory to keep your previous results.
The file contains the complete primary lineage and a `secondary_electrons`
table with one row per electron track created directly by that lineage,
including after charge exchange. Electron cascade descendants and electron
transport steps are excluded. The energy is sampled when Geant4 classifies
the new track, before transport. The spectrum includes only electrons that
Geant4 explicitly creates under the selected physics and production cuts.

```python
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from electron_spectrum import electron_spectrum

paths = sorted(Path("sweep_with_electrons/energy_0052").glob("output*.h5"))
counts, edges = electron_spectrum(paths, np.geomspace(1e-3, 1e3, 101))
plt.stairs(counts, edges)
plt.xscale("log")
plt.xlabel("Electron birth energy (keV)")
plt.ylabel("Electrons per bin")
```

Choose bin edges to cover the energy range of interest. Pass
`creator_processes=("alpha_G4DNAIonisation", "alpha+_G4DNAIonisation", "helium_G4DNAIonisation")`
to count only ionisation electrons in a Geant4-DNA alpha run. For raw records,
use `load_dataset(path).secondary_electrons`; `None` means that no birth table
was stored, whereas an empty array means that recording was enabled but no
direct electrons were created. Old files recorded with `primary` must be rerun
to obtain the spectrum.
