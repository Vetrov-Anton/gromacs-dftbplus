# GROMACS + DFTB+: configurable QM/MM boundary treatment

## 1. Overview

A GROMACS 2021.7 build with the DFTB+ QM/MM interface developed by Kubař and
co-workers, PLUMED support, and configurable treatment of the QM/MM boundary.
It provides boundary-charge redistribution, force-field exclusions and scaling
in QM–MM electrostatics, consistent energy and force corrections, and the virial
contribution of the QM/MM forces.

QM polarization and QM–MM force evaluation can use different boundary rules.
Boundary-charge redistribution controls the external potential passed to DFTB+,
while exclusions and 1–4 scaling follow the selected force-field rules.
The energy and force corrections account for the difference between them.

## 2. Quick start

### Container build

On x86-64 Linux, download the [Apptainer definition](Install_gmx_dftb_plumed_torch.def)
and build the image from the main branch. The image records the GROMACS commit
in `/opt/gromacs-commit.txt`.

```bash
wget https://raw.githubusercontent.com/Vetrov-Anton/gromacs-dftbplus/main/Install_gmx_dftb_plumed_torch.def
sudo apptainer build gmx-mkl.sif Install_gmx_dftb_plumed_torch.def
apptainer exec gmx-mkl.sif gmx --version
```

The recipe builds GROMACS 2021.7 in double precision with MPI, OpenMP and
system FFTW3, DFTB+ 25.1 with OpenMP, and PLUMED 2.9.5 with CPU LibTorch 1.13.1.
Change `NJOBS=12` in the definition to adjust build parallelism. GROMACS
selects SIMD for the build CPU. Both GROMACS and DFTB+ use GNU-threaded LP64
MKL. The image enables the MKL dispatch override on AMD and Hygon processors.
Use `--env MKL_VENDOR_OVERRIDE=off` to disable it for a run.

The runtime PLUMED patch uses `PLUMED_LOAD_NAMESPACE=LOCAL` in this image.
This keeps the MKL symbols bundled in libtorch private to PLUMED when DFTB+
loads its CPU-specific MKL kernels. For an earlier image, pass
`--env PLUMED_LOAD_NAMESPACE=LOCAL` to `apptainer exec` when using `-plumed`.

For input preparation, see [QMMMtools](https://github.com/Vetrov-Anton/QMMMtools).

### Input settings

Enable the existing GROMACS QM/MM interface in an otherwise complete `.mdp`:

```ini
QMMM      = yes
QMMM-grps = QM
QMmethod  = RHF
QMbasis   = STO-3G
QMcharge  = 0
QMmult    = 1
```

This example assumes a neutral singlet. `QMmethod` and `QMbasis` are required
by the GROMACS input parser; DFTB+ reads the electronic-structure settings from
`dftb_in.hsd`. Its `Charge` must agree with `QMcharge` in the `.mdp`.

### DFTB+ and BLAS threads on Linux

With a shared Intel MKL or OpenBLAS backend, `gmx mdrun -ntomp N` sets the
OpenMP thread count for DFTB+ and the BLAS thread limit to N. An automatic
thread count follows the PP team selected by mdrun. The runtime settings
override `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS`. Check the
`QM/MM threads:` lines at startup for the values reported by the libraries.
Small matrix operations may use fewer threads.

### Preprocessing and dynamics

The two topology settings are read by **`grompp`** and stored in the `.tpr`:

```bash
apptainer exec \
    --env GMX_QMMM_BONDED_SCHEME=classic \
    --env GMX_QMMM_LJ_SCHEME=forcefield \
    gmx-mkl.sif \
    gmx grompp -f qm.mdp -c qm.gro -p qm.top -n qm.ndx -o qm.tpr
```

Select the external potential, electrostatic exclusions, and corrections for
**`mdrun`**. This example uses PME, CS redistribution, 1–2/1–3 exclusions,
1–4 scaling, and link-atom rules counted from the boundary MM atom:

```bash
apptainer exec \
    --env OMP_NUM_THREADS=4 \
    --env GMX_QMMM_VARIANT=1 \
    --env GMX_QMMM_POT_SCHEME=CS \
    --env GMX_QMMM_GRAD_EXCL=3 \
    --env GMX_QMMM_GRAD_LA=MM1 \
    --env GMX_QMMM_RESPONSE=on \
    --env GMX_QMMM_CORR_STRIDE=1 \
    gmx-mkl.sif \
    gmx mdrun -s qm.tpr -deffnm qm -ntomp 4
```

Changing the bonded or LJ scheme requires a new `grompp` run. These choices
are stored in the `.tpr` and cannot be changed by setting variables for `mdrun`.

## 3. Theoretical basis

Classical force fields exclude or scale electrostatic interactions between
nearby bonded atoms because these interactions are already accounted for in
the bonded parametrization. The same rules can be applied to QM–MM pairs
when QM electrostatics is represented by atomic partial charges:

$$
E_{\mathrm{QM-MM}}^{\mathrm{Coul}}
= k_e\sum_{A\in\mathrm{QM}}\sum_{k\in\mathrm{MM}}
s_{Ak}\frac{q_A^{\mathrm{QM}}q_k}{r_{Ak}}.
$$

Here, $q_A^{\mathrm{QM}}$ is the partial charge of QM atom $A$, $q_k$ is the
charge of MM atom $k$, $r_{Ak}$ is their separation, and $k_e$ is Coulomb's
constant. The coefficient $s_{Ak}$ specifies the force-field exclusion or
scaling rule. For the common treatment of 1–2, 1–3, and 1–4 pairs,

$$
s_{Ak}=\begin{cases}
0, & \text{1–2 and 1–3 pairs},\\
f_{\mathrm{QQ}}, & \text{1–4 pairs},\\
1, & \text{otherwise},
\end{cases}
$$

where $f_{\mathrm{QQ}}$ is the force field's electrostatic 1–4 factor. Pair
separation here refers to the number of bonds along the shortest path in the
topology.

Equivalently, these coefficients modify the external MM potential at each
QM center:

$$
\varphi_A=k_e\sum_{k\in\mathrm{MM}}s_{Ak}\frac{q_k}{r_{Ak}},
\qquad
E_{\mathrm{QM-MM}}^{\mathrm{Coul}}=\sum_Aq_A^{\mathrm{QM}}\varphi_A.
$$

In SCC-DFTB, the QM charges are Mulliken charges obtained self-consistently.
This atomic-charge representation allows the exclusions and scaling rules to
be assigned to individual QM–MM pairs, including pairs across a cut covalent
bond.

Applying these exclusions directly to the potential used in SCC caused
excessive QM polarization near the boundary. Adjacent QM centers can have
different sets of excluded MM charges, producing abrupt differences in the
external potential. In particular, excluding one charge of a strong MM dipole
disrupts the cancellation of its contributions. We therefore use separate MM
potentials for polarization and gradient evaluation:

$$
\varphi_A^{\mathrm{pol}}
=k_e\sum_{\alpha}\frac{Q_{\alpha}^{\mathrm{pol}}}{r_{A\alpha}},
\qquad
\varphi_A^{\mathrm{grad}}
=k_e\sum_{k\in\mathrm{MM}}s_{Ak}\frac{q_k}{r_{Ak}}.
$$

These expressions show the direct Coulomb terms. The sources
$Q_{\alpha}^{\mathrm{pol}}$ include the redistributed boundary charges and,
where required by the chosen scheme, additional charge sites. They define
the external potential passed to DFTB+, without topological exclusions or
1–4 scaling. The converged Mulliken charges are obtained in
$\varphi^{\mathrm{pol}}$. Gradient evaluation instead uses the original MM
charges with the force-field coefficients in $\varphi^{\mathrm{grad}}$:

$$
G_{i,\mathrm{pol}}^{\mathrm{QM-MM}}
=\sum_A q_A^{\mathrm{QM}}
\frac{\partial\varphi_A^{\mathrm{pol}}}{\partial R_i},
\qquad
G_{i,\mathrm{grad}}^{\mathrm{QM-MM}}
=\sum_A q_A^{\mathrm{QM}}
\frac{\partial\varphi_A^{\mathrm{grad}}}{\partial R_i}.
$$

Here, $R_i$ is a nuclear Cartesian coordinate. These derivatives act on the
explicit coordinate dependence of the potentials, with the converged QM
charges held fixed. The same QM charges are used in both expressions when
link-atom charges are retained.

This separation preserves the chosen polarization model while applying
exclusions and scaling to the interactions. However, replacing the gradient
without changing the SCC energy makes the forces inconsistent with that energy.
If $G_i^{\mathrm{pol}}$ is the full gradient of the converged polarizing energy
$E_{\mathrm{pol}}$, the separately evaluated force is

$$
F_i^{\mathrm{sep}}
=-G_i^{\mathrm{pol}}
-\sum_A q_A^{\mathrm{QM}}
\frac{\partial(\varphi_A^{\mathrm{grad}}-\varphi_A^{\mathrm{pol}})}{\partial R_i}
\ne -\frac{dE_{\mathrm{pol}}}{dR_i}
$$

in general. This inconsistency produced a drift in total energy during NVE
dynamics. A correction to the energy and forces, including the response of
the QM charges, removes the additional drift.

### References

- T. Kubař, K. Welke, G. Groenhof. New QM/MM Implementation of the DFTB3 Method in
  the Gromacs Package. *J. Comput. Chem.* **36**, 1978–1989 (2015).
  [DOI: 10.1002/jcc.24029](https://doi.org/10.1002/jcc.24029).
- B. Hourahine, B. Aradi, V. Blum, et al. DFTB+, a software package for efficient
  approximate density functional theory based atomistic simulations.
  *J. Chem. Phys.* **152**, 124101 (2020).
  [DOI: 10.1063/1.5143190](https://doi.org/10.1063/1.5143190).
- H. Lin, D. G. Truhlar. Redistributed Charge and Dipole Schemes for Combined
  Quantum Mechanical and Molecular Mechanical Calculations.
  *J. Phys. Chem. A* **109**, 3991–4004 (2005).
  [DOI: 10.1021/jp0446332](https://doi.org/10.1021/jp0446332). RC and RCD.
- A. H. de Vries, P. Sherwood, S. J. Collins, A. M. Rigby, M. Rigutto, G. J. Kramer.
  Zeolite Structure and Reactivity by Combined Quantum-Chemical–Classical
  Calculations. *J. Phys. Chem. B* **103**, 6133–6141 (1999).
  [DOI: 10.1021/jp9913012](https://doi.org/10.1021/jp9913012). Charge shifting.
- R. C. Walker, M. F. Crowley, D. A. Case. The Implementation of a Fast and Accurate
  QM/MM Potential Method in Amber. *J. Comput. Chem.* **29**, 1019–1031 (2008).
  [DOI: 10.1002/jcc.20857](https://doi.org/10.1002/jcc.20857). AMBER boundary treatment.

## 4. Implementation and environment variables

The boundary settings are environment variables. `grompp` reads the bonded
and Lennard–Jones schemes and stores the resulting topology in the `.tpr`;
`mdrun` reads the electrostatic and response settings.

`GMX_QMMM_RESPONSE=on` applies the energy replacement and charge-response force
correction together. `off` disables both. The PME QM-image energy normalization
is independent of this switch.

The image sets `GMX_QMMM_RESPONSE_METHOD=forward`. When the variable is
unset, `mdrun` uses `central`.
Both methods hold the response coefficients $\Delta V_A$ fixed at the
unperturbed SCC solution. At the current geometry they probe the potentials
$\varphi_A^{\mathrm{pol}}+\varepsilon\Delta V_A$ and, for the central method,
$\varphi_A^{\mathrm{pol}}-\varepsilon\Delta V_A$.

Here, $\varphi_A^{\mathrm{pol}}$ is the original polarizing potential. With
charges retained on all QM centers, $\Delta V_A$ is the difference between
the gradient and polarizing MM potentials. When link-atom charges are
transferred to MM atoms, it also accounts for the transfer and the changed
QM-image interaction. If $g_i(\varepsilon)$ is the nuclear gradient of the
converged perturbed polarizing functional, the charge-response contribution is

$$
r_i=\sum_A\Delta V_A\frac{dq_A^{\mathrm{QM}}}{dR_i}
=\left.\frac{\partial g_i}{\partial\varepsilon}\right|_{\varepsilon=0}
\simeq\begin{cases}
\dfrac{g_i(+\varepsilon)-g_i(-\varepsilon)}{2\varepsilon} & \text{central},\\
\dfrac{g_i(+\varepsilon)-g_i(0)}{\varepsilon} & \text{forward}.
\end{cases}
$$

The derivative $dq_A^{\mathrm{QM}}/dR_i$ describes how the converged SCC charge
changes when coordinate $R_i$ is displaced. The response $r_i$ is subtracted
from the force component evaluated without charge response:

$$
F_i^{\mathrm{corr}}=-G_i^{(0)}-r_i,
$$

where $G_i^{(0)}$ contains the explicit coordinate derivatives of the corrected
energy with the QM charges held fixed.

`GMX_QMMM_RESPONSE_EPS` sets the dimensionless amplitude $\varepsilon$
for both methods. The image sets `1e-2`; the code uses `1e-3` when the variable
is unset. The central formula uses two extra SCC
calculations per nonzero correction and has second-order truncation error.
The forward formula uses one extra SCC calculation and has first-order error.
It reuses the unperturbed DFTB+ gradient and charges and evaluates the
electrostatic part of $g(0)$ with the potential scheme, including the PME
virial. Decreasing the step amplifies SCC noise. Check force convergence
with a tight `SCCTolerance` before selecting a smaller step.

For example, to use the forward formula with a correction at every step:

```bash
GMX_QMMM_RESPONSE=on GMX_QMMM_RESPONSE_METHOD=forward GMX_QMMM_RESPONSE_EPS=1e-2 \
GMX_QMMM_GRAD_EXCL=3 GMX_QMMM_CORR_STRIDE=1 gmx mdrun -ntomp 4
```

The method only selects the derivative when response is enabled. It does
not enable response for `GMX_QMMM_GRAD_EXCL=pot`.

### Settings

The container sets several variables in `%environment`. These presets differ
from the defaults compiled into the code; override them with
`apptainer exec --env VARIABLE=value`.

| Variable | Read by | Code default | Container preset |
|---|---|---|---|
| `GMX_QMMM_BONDED_SCHEME` | `grompp` | `classic` | `classic` |
| `GMX_QMMM_LJ_SCHEME` | `grompp` | `forcefield` | `forcefield` |
| `GMX_QMMM_VARIANT` | `mdrun` | `0` | `1` |
| `GMX_QMMM_POT_SCHEME` | `mdrun` | `none` | `CS` |
| `GMX_QMMM_GRAD_EXCL` | `mdrun` | `3` | `3` |
| `GMX_QMMM_GRAD_LA` | `mdrun` | `MM1` | `MM1` |
| `GMX_QMMM_FUDGE_QQ` | `mdrun` | Force-field `fudgeQQ` | Unset |
| `GMX_QMMM_RESPONSE` | `mdrun` | `on` | `on` |
| `GMX_QMMM_RESPONSE_METHOD` | `mdrun` | `central` | `forward` |
| `GMX_QMMM_RESPONSE_EPS` | `mdrun` | `1e-3` | `1e-2` |
| `GMX_QMMM_CORR_STRIDE` | `mdrun` | `1` | `1` |
| `GMX_QMMM_REPORTS` | Both | Enabled | Unset |
| `GMX_QMMM_TOPOLOGY_REPORT` | `grompp` | `qmmm_topology_report.txt` | Unset |
| `GMX_QMMM_EXCLUSION_REPORT` | `mdrun` | `qmmm_exclusion_report.txt` | Unset |
| `GMX_QMMM_PME_DIPCOR` | `mdrun` | Unset; unsupported with PME | Unset |
| `GMX_DFTB_*` variables listed under trajectory output | `mdrun` | Output disabled | Unset |

`GMX_QMMM_GRAD_EXCL` accepts `0`, `1`, `2`, `3`, `BONDED`, or `pot`;
`GMX_QMMM_FUDGE_QQ` takes a number; `GMX_QMMM_RESPONSE_EPS` takes a positive number;
`GMX_QMMM_CORR_STRIDE` takes a positive integer. The named boundary schemes are
listed in their respective sections. Boolean settings accept `on`/`off`;
`GMX_QMMM_RESPONSE` also accepts `yes`/`no`, `true`/`false`, and `1`/`0`.
Reports are disabled by `off`, `no`, `false`, or `0`.

### Notation

QM1 and MM1 are the QM and MM atoms of a cut bond. MM2 denotes an MM neighbor
of MM1; LA denotes the hydrogen link atom attached to QM1.

The code identifies a link atom from a QM virtual site constructed from one QM
atom and one MM atom (`virtual_sites2`, function 1 or 2). An explicit bond to the
link atom is not required; link-atom connection bonds are ignored when building
the chemical bond graph.

### Bonded and Lennard–Jones terms

`GMX_QMMM_BONDED_SCHEME` selects which force-field bonded potentials `grompp`
removes. Both schemes remove potentials entirely within the QM region; they
differ in their treatment of angles and dihedrals spanning the boundary:

| Term | `classic` | `amber` |
|---|---|---|
| Bond stretching | Remove QM–QM bond potentials; retain QM–MM and MM–MM bond potentials. | Same as `classic`. |
| Bond angles | Remove angles with two or three QM atoms, including QM–QM–MM. Retain angles with at most one QM atom. | Remove only QM–QM–QM angles; retain every angle containing an MM atom. |
| Proper dihedrals | Remove terms with three or four QM atoms, including QM–QM–QM–MM. Retain terms with at most two QM atoms. | Remove only terms with four QM atoms; retain every term containing an MM atom. |
| Improper dihedrals | Remove terms with three or four QM atoms. | Remove only terms with four QM atoms. |

The angle and dihedral rules depend on the number of QM atoms in the term,
regardless of their order. In particular, the QM–MM bond across the cut is
retained in both schemes.

QM–QM bonds are retained as connectivity entries (`funct 5`) rather than
classical bond potentials. Position, flat-bottomed position, distance,
orientation, angle, and dihedral restraints are retained, including on QM atoms.

`GMX_QMMM_LJ_SCHEME` controls QM–MM Lennard–Jones interactions:

| Value | Treatment |
|---|---|
| `forcefield` | Retain force-field exclusion and 1–4 rules (`nrexcl`, `[ pairs ]`) between QM and MM atoms; remove LJ interactions within QM. |
| `exclude` | With `classic`, additionally exclude LJ and LJ-14 interactions between every QM atom and each MM atom directly bonded to the QM region. |

The `amber` bonded scheme and the `AMBER` charge-redistribution scheme are
independent settings.

### External MM potential

`GMX_QMMM_POT_SCHEME` controls the MM charges used to construct the external
potential passed to DFTB+. These changes affect QM polarization; they do not
rewrite topology charges or change MM–MM interactions.

For each boundary MM atom, let `q0 = q(MM1)/n`, where `n` is its number of MM2
neighbors. The schemes are:

| Value | Sources of the external potential |
|---|---|
| `none` | Use the MM charges without boundary redistribution. |
| `RC` | Remove the MM1 charge and place `q0` at each MM1–MM2 midpoint. |
| `RCD` | Remove the MM1 charge, place `2*q0` at each midpoint, and subtract `q0` from each MM2 charge. |
| `CS` | Remove the MM1 charge and add `q0` to each MM2. Add charges `+q0/0.12` and `-q0/0.12` at 0.94 and 1.06 of each MM1–MM2 bond, measured from MM1. |
| `AMBER` | Remove the MM1 charges of each molecule and distribute their sum uniformly over its other MM atoms. |

RC, RCD, and CS conserve charge; RCD and CS also preserve the dipole of the
redistributed charge. The extra sites move with MM1 and MM2, and their gradient
contributions are projected onto those atoms. In PME, these extra point charges
contribute through direct `1/r` terms rather than grid charges. Removal of the
MM1 charge affects its central-cell contribution; its periodic images remain.
The AMBER shares are included on the MM receivers in both the short-range and
PME calculations.

RC, RCD, and CS require at least one MM2 neighbor per MM1. An MM1 cannot be shared
by two link atoms, and an MM2 cannot itself be MM1 or be bonded to a QM atom.
AMBER requires at least one MM receiver in the molecule. Unsupported boundary
arrangements cause `mdrun` to stop and identify the affected atoms.

### Electrostatic exclusions and 1–4 scaling

`GMX_QMMM_GRAD_EXCL` selects the rules for the QM–MM electrostatic gradient:

| Value | QM–MM pairs |
|---|---|
| `0` | Include all pairs. |
| `1` | Exclude 1–2 pairs. |
| `2` | Exclude 1–2 and 1–3 pairs. |
| `3` | Exclude 1–2 and 1–3 pairs; scale 1–4 pairs. |
| `BONDED` | Derive exclusions and scaling from the bonded terms present in the `.tpr`. |
| `pot` | Use the SCC boundary charges and extra sites for every QM atom, including link atoms. |

With `GMX_QMMM_GRAD_EXCL=pot`, leave `GMX_QMMM_GRAD_LA` unset or set it to `none`.
The response correction defaults to off in this mode. Explicit `GMX_QMMM_RESPONSE=on`
(including a container preset) is a fatal configuration error. Set
`GMX_QMMM_RESPONSE=off` and `GMX_QMMM_CORR_STRIDE=1`. The usual PME correction
for double counting QM images still applies. For example:

```bash
GMX_QMMM_POT_SCHEME=CS GMX_QMMM_GRAD_EXCL=pot \
GMX_QMMM_RESPONSE=off GMX_QMMM_VARIANT=1 gmx mdrun -ntomp 1
```

For `0`–`3`, pair distances are shortest paths in the bond graph, including bonds,
constraints, and connectivity entries. For `BONDED`, a QM–MM bond excludes its
end pair, an angle excludes a QM–MM end pair, and a proper dihedral scales a
QM–MM end pair. Improper dihedrals do not generate these rules. Exclusion takes
precedence if a pair is both excluded and scaled.

`BONDED` sees only terms that survived preprocessing. In particular, boundary
terms removed by the `classic` scheme cannot generate exclusions at run time.
Zero-energy angles and proper dihedrals are retained so that their connectivity
can still be used.

The 1–4 scale factor is the force field's `fudgeQQ` unless overridden by
`GMX_QMMM_FUDGE_QQ`. For example, `0.8333` is the usual AMBER electrostatic factor.

### Link-atom charges and exclusion rules

`GMX_QMMM_GRAD_LA` selects how link atoms enter the electrostatic gradient:

| Value | Treatment |
|---|---|
| `QM1` | Retain each link atom's own Mulliken charge and coordinates; inherit its QM1 atom's pair exclusions and scaling factors. |
| `MM1` | Retain its own charge and coordinates; count bond paths from MM1. Exclude the interaction with MM1 itself, then apply the selected bond-distance rules. |
| `exclude` | Set link-atom charges to zero for gradient electrostatics and distribute their charges uniformly over the MM atoms of the same molecule. |
| `none` | Apply no separate LA exclusions. Numeric and bonded modes use full LA–MM interactions including MM1. With `GRAD_EXCL=pot`, all atoms follow `POT_SCHEME`. |

`GMX_QMMM_GRAD_LA=pot` is invalid. Select `GMX_QMMM_GRAD_EXCL=pot` for the whole region.

For example, with `GMX_QMMM_GRAD_LA=MM1` and `GMX_QMMM_GRAD_EXCL=3`, a link
atom's interactions with MM1 itself and with MM atoms one or two bonds from
MM1 are excluded; interactions with atoms three bonds from MM1 are scaled by
`fudgeQQ`. The Coulomb distance is measured from the link atom's actual position,
not from MM1.

With `exclude`, the QM-image interaction also uses the charge set with zero
link-atom charges. **The link atoms remain in the SCC calculation**, where their
Mulliken charges and periodic-image potentials are calculated normally.
Redistribution is updated from the current Mulliken charges on each step.
A molecule with link atoms must contain MM receivers.

The external-potential and gradient charge schemes are separate choices.
Changing `GMX_QMMM_GRAD_LA` does not change the original SCC problem at a fixed
geometry. It does change the energy correction and the probe field needed for
the force correction.

### Correction stride

`GMX_QMMM_CORR_STRIDE=n` evaluates the boundary correction every `n` steps.
The default, `1`, applies it at every step. For larger values, the code evaluates
the base SCC energy and forces each step and applies the correction force as
an impulse multiplied by `n` on correction steps.

Values greater than `1` require `integrator = md` (leap-frog),
`GMX_QMMM_RESPONSE=on`, and nonzero `GMX_QMMM_VARIANT`.
Energy or virial output can trigger additional correction evaluations between
impulses. Those evaluations provide the full-model output without changing the
impulse schedule. To avoid unnecessary extra evaluations, make `nstcalcenergy`,
`nstenergy`, `nstlog`, and, when relevant, `nstpcouple` multiples of `n`.

For a stride of three, pass `--env GMX_QMMM_CORR_STRIDE=3` to `mdrun`.
Check the NVE energy drift against `n=1`; acceptable strides depend on the
system and integration time step.

### Electrostatics and virial

`GMX_QMMM_VARIANT` selects the QM–MM electrostatic treatment:

| Value | Treatment |
|---|---|
| `0` | No electrostatic interaction between QM and MM. |
| `1` | PME, with periodic boundary conditions. |
| `2` | Switched cutoff. |
| `3` | Reaction field. |
| `4` | Shifted cutoff. |

With PME, reciprocal-space calculations include all MM charges. Pair corrections
remove the appropriate fraction of excluded or scaled interactions from that
contribution. The short-range part applies the same pair coefficients.
An excluded or scaled MM atom missing from the required short-range list causes
a fatal error rather than an uncorrected reciprocal-space contribution.

The periodic QM-image potential follows the current charges during SCC. The
interface includes the factor of one half required for the corresponding image
energy, independently of `GMX_QMMM_RESPONSE`.

The QM/MM forces contribute to the virial. Real-space terms use the positions
associated with those forces; PME adds the corresponding reciprocal-space
virial, including the charge-response contribution when enabled. Extra PME work
is performed on steps requiring the virial. The implementation assumes
rectangular boxes. `GMX_QMMM_PME_DIPCOR` is unsupported: setting it with PME
causes the run to stop; it is ignored with other electrostatic variants.

### Reports and diagnostic output

#### Topology and boundary reports

Reports are enabled by default. They use global, one-based atom numbers with
residue and atom names.

| File | Written by | Contents |
|---|---|---|
| `qmmm_topology_report.txt` | `grompp` | QM atoms, cut bonds, removed bonded terms, QM–QM connections, and LJ exclusions and 1–4 pairs. |
| `qmmm_exclusion_report.txt` | `mdrun` | Recognized link atoms, boundary-charge redistribution, fictitious sites, and QM–MM pairs excluded or scaled in the electrostatic gradient. |

Choose different filenames with `GMX_QMMM_TOPOLOGY_REPORT` and
`GMX_QMMM_EXCLUSION_REPORT`. Set `GMX_QMMM_REPORTS=off` to disable both reports.

#### Trajectory output

Set an output variable to a positive integer `N` to write every `N` steps.
Leaving a variable unset disables its output.
For example, `--env GMX_DFTB_CHARGES=100` records the QM Mulliken charges.

| Variable | Output file | Contents |
|---|---|---|
| `GMX_DFTB_CHARGES` | `qm_dftb_charges.xvg` | QM Mulliken charges. |
| `GMX_DFTB_ESP` | `qm_dftb_esp.xvg` | Total external potential on QM atoms. |
| `GMX_DFTB_ESP_SPLIT` | `qm_dftb_esp_split.xvg` | MM potential, QM-image potential, and their sum for each QM atom, in volts. |
| `GMX_DFTB_QM_COORD` | `qm_dftb_qm.qxyz` | QM coordinates and charges. |
| `GMX_DFTB_MM_COORD` | `qm_dftb_mm.qxyz` | Coordinates and charges of short-range MM-list atoms. |
| `GMX_DFTB_MM_COORD_FULL` | `qm_dftb_mm_full.qxyz` | Coordinates and charges of all MM atoms. |
| `GMX_DFTB_QMMM_GRAD` | `qm_dftb_grad.xvg` | QM and short-range MM gradient contributions. |
| `GMX_DFTB_QMMM_GRAD_FULL` | `qm_dftb_grad_full.xvg` | Additional gradients on the full MM list; PME only. |
| `GMX_DFTB_ENERGY_CORR` | `qm_dftb_energy_corr.xvg` | Energy correction and corrected QM energy, in kJ/mol. |

Gradient output is in hartree/bohr; forces have the opposite sign. Multiply by
approximately `4.96147e4` to obtain kJ/(mol·nm). For an MM atom appearing in both
gradient files, add the short-list and full-list entries. Full-MM coordinate
and gradient output can be large because it includes the entire MM environment.
Environment-potential and MM diagnostics are inactive with electrostatics variant `0`.


---

GROMACS and these modifications are distributed under the GNU Lesser General
Public License, version 2.1 or later. See [COPYING](COPYING) for the license
and the terms covering bundled components.
