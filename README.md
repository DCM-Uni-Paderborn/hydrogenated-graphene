# Collective origin of local magnetic correlations in hydrogenated graphene

The periodic calculations give singlet density matrices for two hydrogen patterns on graphene. The lattice calculations vary the other defects around the fixed pair 5,9. The analysis separates regional spin cumulants from full spin products. Distances are in angstroms. Electronic energies are in hartree for the periodic calculations and eV for the lattice models.

## Reproduce the figures and tables

Use Python 3.12 (tested with 3.12.13) in a fresh environment. Start at the repository root. No electronic-structure calculation or external data download is needed for this analysis. Use new output directory names for a second run.

```sh
python -m pip install -r requirements.txt
cd analysis/embedding
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -B periodic_figures.py periodic
python -B embedding_cycle.py cycle
python -B collective.py collective --periodic periodic
```

The first analysis verifies the periodic records and reconstructs the regional spin matrices. The three output directories contain 14 figures and the numerical tables. Host labels are one-based. First-shell regions in the embedding include hydrogen and its host. The population per neighbor and the lattice spin product use only nonhost carbon neighbors.

| Result | Data and check |
| --- | --- |
| Fig. 1 and Fig. S7 | `collective/{environment,spectral}.pdf`. The 10H geometry fixes the graph. The records in `reference/environment/{uniform,twists,mesh}.csv` give the interacting cases and the noninteracting spectra. See `boundary_mean.csv`, `walks.csv` and `spectral.csv` in `collective/`. |
| Fig. 2 and Fig. S1 | `cycle/{embedding_cycle,convergence}.pdf` show the update and the histories from `reference/{4H,10H,10H_20_20}/periodic.txt`. The inputs are `inputs/{4H_restart,10H_restart,10H_20_20}.inp`. Plot the magnitude of the signed changes in `cycle/steps.csv` from the second embedding step onward. |
| Fig. 3 | `collective/frontier.pdf` and `collective/orbitals.csv`. Divide the difference in `central_per_C` between sites 9 and 5 by the corresponding difference in `per_C`. |
| Fig. 4 and Table S5 | `collective/nonadditivity.pdf` uses `boundary_mean.csv` and `nonadditivity.csv`. Each change is the signed value at B host 10 minus that at 7 for the same A host and twist. The figure uses a factor of 1000. The table uses `collective/response_controls.csv`, including `reference/environment/{weak,wide}.csv`. |
| Fig. 5 and Table S2 | `collective/orbital_projection.pdf`, `projections.csv` and `frontier_shares.csv`. For each pair, `Kff`, `mixed` and `remainder` sum to the signed cumulant `K`. Project the regional matrices before contraction with the same many-electron state. The frontier share is `Kff/K`, not the outcome of a two-orbital calculation. Panel (b) uses `10H` (FCI) and `10H_20_20_tight` (SCI, 5e-6 at fixed potential). Table S2 also includes `10H_20_20` (self-consistent SCI at 5e-5). The suffix `_C` restricts both regions to nonhost carbon neighbors. |
| Fig. 6 | `collective/spin_channels.pdf` uses the occupied core, active orbitals and both densities in `spin_analysis/model_data/10H.npz` to obtain `collective/model_spin.csv`. |
| Fig. 7 and Table S3 | `periodic/defect_pairs.pdf`. In `periodic/10H/` see `pairs.csv` and the `nearest` rows of `metrics.csv` (multiply MAE by 1000). The tests in `double_holdout.csv` and `equal_shell.csv` omit both sites or keep equal-size shells. See `periodic/transfer.csv` for transfer from 4H to 10H. |
| Figs. S2 to S4 and Table S1 | `periodic/{occupations,populations,extent}.pdf` and `periodic/populations.csv`. Normalize each region by the cell total. The reference spin polarizations are in `pbe.csv`. |
| Figs. S5 and S6 and Table S4 | `collective/cancellation.pdf` uses `periodic/{4H,10H}/spatial_terms.csv`. See `periodic/domains.pdf`, `periodic/domain_pairs.csv` and `periodic/4H/{domains,pairs}.csv`. The restricted and unrestricted nearest-host rows are called `corrected` and `spatial`. The `archived` masks check the original assignments. |
| Table S6 | `window_control.py` combines `reference/10H` and `reference/10H_20_20`. Use `windows/window_states.csv` and the `nearest` rows of `windows/window_pairs.csv`. |


For Fig. 2, the two-electron integrals are fixed. CP2K sends the updated one-electron matrix and offset at each step. The PySCF client returns only the active energy and the one-particle density. It uses the two-particle density locally to check the energy and evaluate spin correlations. The socket exchange is defined by `TWOBODY`, `ONEBODY` and `GETDENSITY` in the pinned `embedding.py` below. CP2K mixes 80% of that density with 20% of the previous iterate. In `state.npz`, use `inactive` and `energy` for the two terms in the total energy, `h1` and `eri` for the integrals and `rdm1` and `rdm2` for the unmixed solver densities. The SCI spin blocks are in `rdm1s` and `rdm2s`. The first logged change uses the initial reference, so it is not a difference of two embedded energies.

For Fig. 4, the mean of `delta_4_minus_3` is 0.00041253. It is positive at all four boundaries, including when the interaction and the window are changed separately. To test all 16 arrangements, `collective.py` subtracts the row and column means from the boundary-averaged matrix and adds back the grand mean. The squared residuals account for 13.3% of the total sum of squares in the reference calculation. The wider window covers only four arrangements and cannot give this fraction.

## Independent numerical checks

Run these commands from `analysis/embedding` in the same environment. The two principal states are in `reference/4H` and `reference/10H`. Each `state.npz` contains the Hamiltonian and inactive energy at the last solver call. The corresponding `active.fcidump` includes the subsequent potential update. Use the matching energy and Hamiltonian, not a combination of the two records. The checks use `domains.npz`, `orbitals.csv`, the numerical convergence excerpt `periodic.txt` and source digests. The main records also include independent diagonalizations in `roots.npz`.

```sh
python -B site_sensitivity.py reference/10H periodic/site_sensitivity.csv
python -B pair_controls.py reference/4H controls4
python -B pair_controls.py reference/10H controls10 --cutoff reference/10H_12A
python -B verify_state.py reference/4H_pre6427 original4
python -B verify_state.py reference/10H_pre6427 original10
python -B window_control.py windows
```

The first command removes one defect before refitting. The next two compare the fixed-Hamiltonian selected configuration interaction (SCI) states with full configuration interaction (FCI). For 10H, `controls10/states.csv` gives 1,435,204 and 8,305,924 retained determinants out of 11,778,624. The 12 angstrom calculation is a separate self-consistent FCI control. The two `_pre6427` directories test the earlier exchange contraction using 4H FCI and 10H SCI.

The last command checks the five rows of Table S6, including the final potential update, density contractions and all nine partitions. The two `fixed14` rows use the converged FCI potential. For `fixed20_5e-6` only the CI selection changes relative to `SCI20`, without a new potential update. Subtract the `SCI20` energy from `fixed20_5e-6` to get -3.68246 mHa. The `delta_mHa` column instead uses `FCI14` as the common reference. The column `contrast` is the difference of the mean unpaired weights per nonhost carbon neighbor (9 minus 5). Multiply `frontier_share` by 100 for the percentage. The column `ratio` is the absolute value of L27/L59. The SCI20 spin terms are independently reconstructed from the saved spin blocks with the formulas in `matito.py`. The check of Fig. 5 projects all 45 pairs and replays the spin-block contraction using `roots.npz` for FCI and `state.npz` and `fixed_5e-06.npz` for SCI. The residual measures the projection onto the selected determinant space, not the error relative to FCI.


## Regenerate the underlying calculations

Use a separate environment with the pins in `spin_analysis/requirements.txt` (PySCF 2.9.0) for the lattice solves and CP2K clients. Use a fresh checkout for regeneration because some programs replace their reduced data. No restart is required to solve the lattice models.

**Lattice.** Run `python -B spin_analysis/model.py 4 10` at the repository root to regenerate `model_data` from the relaxed structures and assignment lists in `analysis/spin_centers`. The latter also check the original sublattice partition. In `analysis/embedding` run

```sh
python -B environment_scan.py uniform.csv
python -B environment_scan.py --twists twists.csv
python -B environment_scan.py --mesh mesh.csv
python -B environment_scan.py weak.csv --weak
python -B environment_scan.py wide.csv --wide
```

Compare with `reference/environment/`. There are 18 periodic projected states at uniform hopping, 16 four-host arrangements at each of three additional real twists and independent full-graph spectra at zero interaction. Average the four observables with equal weights, not the four densities. The active energy omits the frozen constant.

At U/|t| = 1, `--weak` uses eight orbitals for all 16 arrangements and four boundary conditions. At U/|t| = 2.2, `--wide` uses 14 orbitals to keep complete shells for the four combinations of A = 3, 4 and B = 7, 10. Run `--wide INDEX` for a single task (0 to 15). Combine outputs in index order with one header. Boundary conditions vary slowest, then A, then B.

**Periodic embedding.** Use [CP2K e41e4ec092](https://github.com/cp2k/cp2k/tree/e41e4ec092aedce02a1dc6ba9fa5fcb2bb80611f) with [the corrected exchange source](https://github.com/cp2k/cp2k/blob/03e987cc24a7def6d0b0f2cb0fc40811a4ef1a0e/src/qs_active_space_methods.F) replacing `src/qs_active_space_methods.F`. Its SHA-256 is `a8ba95ad19a8edd43410c84f544e245bcb7787186d23d3a689e31b4232ebe2b9`. For the earlier exchange controls only, keep the original file (`6a087cbe85644dac16b65ed54a7311993e297ab0ceba340034815a2435b117a0`). Use the CP2K data files `BASIS_ccGRB_UZH`, `POTENTIAL_UZH` and `BASIS_ADMM`. The [pinned solver source](https://github.com/DCM-Uni-Paderborn/cp2k/tree/3b5973cd7e7e6680bdf27575512f429a2be312a0/tools/active_space) supplies `client-fci.py`, `embedding.py`, `spin_complete.py` and `local_spin.py`. Put these in a directory named `client` and add it and its parent to `PYTHONPATH`. The CP2K keyword `as_solver qiskit` designates a socket. The solvers used here are classical.

Use one working directory per run. Copy `../geometries/4H.xyz` and `inputs/4H_restart.inp` (as `embedding.inp`) or their 10H equivalents. The range control uses `inputs/10H_12A.inp`. The original guess is `graphene-RESTART.wfn` from `srsh/4H/ene_rks/tzp/as_8_8/spin_analysis_H_C_3C/` or the corresponding 10H `as_14_14` run. Copy it as `stefano.wfn` and verify against `reference/<case>/source.sha256`. Without that guess, a fresh SCF with `SCF_GUESS ATOMIC` can generate a starting wave function. Check the converged subspace and occupations before comparing results. This is not a bitwise replay.

Start `python /path/to/client/client-fci.py --socket embed_4H --wait 172800 --output state.npz` and run CP2K in the same directory with output `embedding.out`. Use 12 ranks and 4 threads for 4H or socket `embed_10H`, 8 ranks and 6 threads for 10H. For the earlier 10H exchange control only, substitute `selection.py` for the FCI client. After convergence, run the analysis script `domains.py 4H` or `domains.py 10H` from that directory, substituting `historical_domains.py` for the earlier 10H SCI control.

From `analysis/embedding`, use the absolute path to the completed run as `$run`. Keep the resulting Hamiltonian, state and domain matrices with the compact records. The independent root and fixed-selection calculations apply only to the two main FCI runs.

```sh
python -B reference.py "$run" "$run/record"
python -B root_check.py "$run"
python -B selection.py --fixed "$run"
```

For the symmetric orthogonalization use `python -B lowdin.py /path/to/runs lowdin.npz` with the completed 4H and 10H directories under that parent. It uses the spherical MO coefficients, sparse AO overlap and domain matrices.

**Larger 10H window.** Use the corrected CP2K build, the same 10H geometry, the 10 angstrom interaction cutoff and the pinned client files. Set `analysis` to the absolute path of `analysis/embedding` and `client` to the directory containing `embedding.py`. In a new run directory place `10H.xyz` and the SCF guess `stefano.wfn`. The guess is the SCF checkpoint generated with the 20-orbital input from the 14-orbital run's `embedding-RESTART.wfn`, not a CI state. Its SHA-256 is in `reference/10H_20_20/source.sha256`. To regenerate it, use the same input up to SCF convergence starting from the 14-orbital checkpoint. Check the final orbital indices, not bitwise agreement between machines. Use PySCF 2.9.0 with the versions in `spin_analysis/requirements.txt` (Python 3.13 for this solve). Set `CP2K_DATA_DIR` to the CP2K data directory, including `t_c_g.dat`. Start the client and CP2K in separate terminals in the run directory. Collect the state after both exit successfully.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH="$client" OMP_NUM_THREADS=12 python -Bu "$analysis/large_window.py" --socket embed_10H20 --tau 5e-5 --wait 172800 --output state.npz
OMP_NUM_THREADS=6 mpiexec -n 8 cp2k.psmp -i "$analysis/inputs/10H_20_20.inp" -o embedding.out
PYTHONPATH="$client" python -B "$analysis/large_window.py" --collect .
```

The collector checks the active columns 968 through 987 and all 14,234 AO indices. To generate the compact record, name the input `embedding.inp` in the run directory (a symlink suffices), run `python -B "$analysis/reference.py" . record` and place `state.npz`, `domains.npz` and `active.fcidump` beside the three generated files. The SCI residual tests only the selected space.

**Fixed-potential (20,20) controls.** Use the same solver environment. Run the following in `analysis/embedding` with a fresh output directory and the pinned client on `PYTHONPATH`. Both calculations use the last solver Hamiltonian in `state.npz`, not the later update in `active.fcidump`.

```sh
mkdir tight20
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_DYNAMIC=false
PYTHONPATH="$client" OMP_NUM_THREADS=48 PYSCF_MAX_MEMORY=327680 python -Bu selection.py --fixed reference/10H_20_20 --dest tight20
OMP_NUM_THREADS=24 PYSCF_MAX_MEMORY=32768 python -Bu selected_roots.py reference/10H_20_20/state.npz tight20/selected_roots.csv
```

The first solver run tightens the selection threshold from 5e-5 to 5e-6 at the same coefficient cutoff of 5e-3. Compare `tight20/fixed_5e-06.npz` with the archived file in `reference/10H_20_20/`. Each selection uses the same strings for both spin channels. The tighter space contains all 3,907 original strings per channel and has 23,958 strings per channel. The respective determinant counts are their squares. The run used 48 cores and a 480 GiB memory allocation.

The second solve retains the original 3,907 strings per channel. The two initial vectors at zero spin projection correspond to bit-string pairs (1023, 1023) and (1535, 1023). The solver checks normalization, orthogonality, energy contractions and projected residuals before writing the two active energies, spin squares and residual norms. Compare with `reference/10H_20_20/selected_roots.csv`. The 6.170 mHa separation in the supplement is the difference of these two energies, not a difference between selection thresholds. This run used 24 cores and 48 GiB. The checks in `window_control.py` require neither solver run to be repeated.

**Geometry and reference spin polarization.** The inputs `inputs/{4H,10H}_relax.inp` and the named XYZ files specify the PBE relaxations. The structures used in the embedding are in `../geometries/`. Raw logs and large checkpoints are external to this reduced dataset. Request them from the corresponding author using the relative paths and SHA-256 identifiers in `archive.sha256`. The per-run `source.sha256` files identify the subsequent periodic outputs. The hashes refer to the original files before whitespace normalization of text inputs.

To re-extract the geometry checks and spin polarizations, run `python -B extract.py "$raw"` from `analysis/embedding` in the analysis environment. Set `raw` to the archive directory containing `pbe/`.
