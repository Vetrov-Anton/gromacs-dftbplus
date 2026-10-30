# GROMACS + DFTB+ — QM/MM with separate boundary rules for the QM Hamiltonian and the gradient

A GROMACS 2021.7 build with the DFTB+ QM/MM interface (DFTB+ coupling by Kubař *et al.*),
PLUMED and a configurable treatment of the QM/MM boundary:

1. **Boundary charge schemes for the QM Hamiltonian** — the charge of the MM atom bonded to
   the QM region can be redistributed (`RC`, `RCD`, `CS`, `AMBER`) in the external potential
   passed to DFTB+, without touching the topology.
2. **Exclusions of the QM–MM gradient** — QM–MM pairs removed up to 1-3 and scaled at 1-4,
   counted along the bond graph or taken from the bonded terms of the topology, with a
   separate rule for the link atoms.
3. **One model for the energy and the forces** — the QM–MM electrostatics of the reported
   energy is rebuilt with the rules of the gradient, and the forces get the response of the
   Mulliken charges to the difference of the two potentials, so that the forces are the
   gradient of the reported energy.
4. **Virial of the QM/MM forces** — the QM/MM forces contribute their own virial, exactly in
   real space and through the Ewald virial in the reciprocal space, so the pressure of a QM/MM
   run is right.
5. **Boundary treatment in grompp** — which bonded terms at the boundary are removed, and the
   QM–MM Lennard-Jones by the exclusion rules of the force field. Restraints are always kept.
6. **Reports** — `grompp` and `mdrun` write, atom by atom, every term removed from the
   topology and every QM–MM pair removed or scaled in the electrostatics.
7. **Diagnostic output** — the potential on the QM atoms and the QM/MM gradients, split into
   their contributions, for checking against an independent calculation.

Everything is set by environment variables; there is no `.mdp` option and no `tpr` format
change. The potential passed to DFTB+ and the gradient computed by GROMACS follow separate
rules, set independently.

---

## Installation

### GROMACS

An Apptainer/Singularity recipe ships with the repository. It builds DFTB+ 25.1 (with the
API, tblite and s-dftd3), PLUMED 2.9.5 linked in runtime mode with libtorch 1.13.1, and this
GROMACS in double precision with MPI, on Ubuntu 24.04. PLUMED is integrated by its own
`plumed patch -e gromacs-2021.7`.

The recipe clones this repository during the build, so the `.def` file is the only thing you
need locally:

```bash
wget https://raw.githubusercontent.com/Vetrov-Anton/gromacs-dftbplus/main/Install_gmx_dftb_plumed_torch.def
apptainer build --fakeroot gmx_dftbplus.sif Install_gmx_dftb_plumed_torch.def
```

Versions, the branch to build and the number of build jobs are set in one block at the top
of `%post`; the branch is set to `main`.

The image presets the QM/MM settings below in `%environment`. Each can be overridden per run
with `--env VAR=value`:

| variable | image preset |
|---|---|
| `GMX_QMMM_VARIANT` | `1` (PME) |
| `GMX_QMMM_BONDED_SCHEME` | `classic` |
| `GMX_QMMM_LJ_SCHEME` | `forcefield` |
| `GMX_QMMM_POT_SCHEME` | `CS` |
| `GMX_QMMM_GRAD_EXCL` | `3` |
| `GMX_QMMM_GRAD_LA` | `MM1` |
| `GMX_QMMM_RESPONSE` | `on` |
| `GMX_QMMM_CORR_STRIDE` | `1` |
| `OMP_NUM_THREADS` | `1` |

```bash
apptainer exec --env GMX_QMMM_POT_SCHEME=RCD gmx_dftbplus.sif gmx mdrun ...
```

Because PLUMED is linked at runtime, another PLUMED build can be used without rebuilding
GROMACS, by pointing `PLUMED_KERNEL` at its kernel. The GROMACS QM/MM interface has no
domain decomposition: run on a single rank.

### QMMMtools

The companion module for preparing the QM/MM topology:

```bash
pipx install git+https://github.com/Vetrov-Anton/QMMMtools.git   # command line tool
pip  install git+https://github.com/Vetrov-Anton/QMMMtools.git   # import QMMMtools
```

pipx hides the package from your interpreter, so install it with `pip` as well if you want
`import QMMMtools` to work in a script or a notebook.

---

## Preparing a QM/MM topology: QMMMtools

**[QMMMtools](https://github.com/Vetrov-Anton/QMMMtools)** carves a QM region out of a
finished classical GROMACS system and writes `qm.top`, `qm.gro`, `qm.ndx` and `dftb_in.hsd`.
It places hydrogen link atoms as two-body virtual sites, converts the QM–QM bonds to
connections (`funct 5`) and derives the integer QM charge from the force field.

```bash
qmmmtools prepare -c npt.gro -p topol.top -e '@21313,21391,21408' \
    --solvate 3.0 --hsd --skpath ./3ob-3-1-ophyd/ --mixer anderson
```

A hand-built topology works as well; the four output files and the `qmmmtools check`
consistency test are the intended entry point.

---

## Atoms at the boundary

| name | meaning |
|---|---|
| QM1 | QM atom covalently bonded to an MM atom |
| MM1 | that MM atom |
| MM2 | MM atoms bonded to MM1 (not QM) |
| LA | link atom: a virtual site of the QM group (`virtual_sites2`, funct 1 or 2) constructed from QM1 and MM1 |

The link atoms are recognised from their construction, not from bonds: a QM virtual site
built from one QM and one MM atom is a link atom, and its MM atom is MM1. Connections
(`funct 5`) of the link atoms are not needed and are ignored.

---

## 1. Potential passed to DFTB+: `GMX_QMMM_POT_SCHEME` (mdrun)

The external potential on the QM atoms is computed by GROMACS from the MM point charges and
passed to DFTB+. With a boundary charge scheme, the charge of every MM1 atom is removed from
that potential on all QM atoms and replaced as below; `q0 = q(MM1)/n`, with `n` the number of
MM2 atoms of that MM1. The changes exist **only in the potential passed to DFTB+**: the
topology, the MM–MM interactions and the QM/MM gradient keep the charges of the force field.

| value | potential on the QM atoms |
|---|---|
| `none` (default) | every MM charge in full |
| `RC` | MM1 removed; `q0` at the midpoint of every MM1–MM2 bond (Lin & Truhlar 2005) |
| `RCD` | MM1 removed; `2·q0` at every midpoint, and `q(MM2) − q0` on every MM2 (Lin & Truhlar 2005) |
| `CS` | MM1 removed; `q(MM2) + q0` on every MM2, and a pair `+q0/0.12` / `−q0/0.12` on the MM1→MM2 line at 0.94 and 1.06 of the bond length (charge shift, Sherwood *et al.* 2003) |
| `AMBER` | MM1 removed; the MM1 charges of a molecule spread evenly over all other MM atoms of the same molecule |

`RC`, `RCD` and `CS` all conserve the total charge; `RCD` and `CS` conserve the dipole of every
MM1–MM2 bond as well. Moving `q0` from MM1 onto MM2 changes that dipole by `q0·b`, with `b` the
MM1→MM2 bond vector: `RCD` cancels it with the midpoint charge, and `CS` with its pair, whose
dipole is `(q0/0.12)·(0.94 − 1.06)·b = −q0·b`. The magnitude of the `CS` pair is therefore set by
its separation — `±q0` at ±0.06 of the bond length would restore only 12 % of the dipole.

The fictitious charges follow the MM1 and MM2 atoms in every step. With PME they act on the
QM atoms with the full `1/r` (they are not on the grid); with the cut-off variants with the
same kernel as the MM atoms. The `AMBER` shares are added to the charges of the receiving
atoms, on the short-range list and on the PME grid. With PME, the charge of MM1 is removed
in the central cell; its periodic images stay.

mdrun stops with an error if an MM1 atom has no MM2 atom, if an MM2 atom is itself an MM1
atom or is bonded to a QM atom, if one MM1 atom belongs to two link atoms (`RC`, `RCD`, `CS`),
or if the molecule of an MM1 atom has no other MM atom (`AMBER`).

```
QM/MM potential with the boundary charge scheme CS: 1 MM1 charges removed, 6 fictitious point charges added.
```

---

## 2. Exclusions of the QM/MM gradient (mdrun)

The electrostatic QM/MM gradient is computed by GROMACS from the Mulliken charges returned by
DFTB+ and the MM charges of the force field. QM–MM pairs close in the topology are removed
or scaled in it.

### `GMX_QMMM_GRAD_EXCL`

| value | rule |
|---|---|
| `0` | no exclusions |
| `1` | pairs at 1-2 removed |
| `2` | pairs at 1-2 and 1-3 removed |
| `3` (default) | 1-2 and 1-3 removed, 1-4 scaled by `GMX_QMMM_FUDGE_QQ` |
| `BONDED` | pairs taken from the bonded terms of the `tpr`, see below |

With `0`–`3` the bond distance is the shortest path along the chemical bonds of the `tpr`
(bonds, constraints and connections), found by a breadth-first search from every QM atom.

With `BONDED` the pairs come from the bonds, angles and proper dihedrals that remain in the
`tpr` after grompp:

| term | pair | factor |
|---|---|---|
| bond QM–MM | QM, MM | 0 |
| angle QM2–QM1–MM1 | QM2, MM1 | 0 |
| angle QM1–MM1–MM2 | QM1, MM2 | 0 |
| dihedral QM3–QM2–QM1–MM1 | QM3, MM1 | `GMX_QMMM_FUDGE_QQ` |
| dihedral QM2–QM1–MM1–MM2 | QM2, MM2 | `GMX_QMMM_FUDGE_QQ` |
| dihedral QM1–MM1–MM2–MM3 | QM1, MM3 | `GMX_QMMM_FUDGE_QQ` |

Improper dihedrals are not used. A pair found both removed and scaled is removed. The terms
removed by `GMX_QMMM_BONDED_SCHEME=classic` (section 4) are absent from the `tpr`, so their
pairs keep the full interaction. With QM/MM, grompp keeps the angles and proper dihedrals whose
parameters are all zero, so that every bonded quadruple is present; they contribute nothing
to the energy.

### `GMX_QMMM_GRAD_LA`

| value | link atoms in the gradient |
|---|---|
| `MM1` (default) | as if the link atom were its MM1 atom: the pair with MM1 is removed, and the pairs with the other MM atoms follow the rule above counted from MM1 |
| `QM1` | the same pairs and factors as its QM1 atom |
| `exclude` | the link atoms take no part in the gradient at all: their charge is zero there, and its sum is spread evenly over the MM atoms of their own molecule, so that the charge of the system is unchanged |

With `exclude` the link atoms are also absent from the gradient of the QM periodic images, and no
pairs are excluded for them (there is nothing to exclude with zero charge), so the pair counters
drop accordingly. The spread is recomputed in every step from the current Mulliken charges:

```
QM/MM gradient with GMX_QMMM_GRAD_LA=exclude: molecule of atoms 1-3743, the charge of its 10 link atoms
  is removed from the gradient and spread over its 3634 MM atoms in every step.
```

The potential of section 1 is not affected by this, so the charges and the number of SCC
iterations on a given geometry are the same as with `MM1`. The forces are then no longer the
derivative of the energy of the Hamiltonian, which is the price of this option; section 3 brings
the reported energy to the same rules, but the forces stay what they are.

### `GMX_QMMM_FUDGE_QQ`

The factor of the 1-4 pairs. Defaults to `fudgeQQ` of the force field (0.8333 for AMBER).

### PME

With `GMX_QMMM_VARIANT=1` the reciprocal-space part is evaluated on a grid over all MM
charges and cannot be scaled there. For every removed or scaled pair the fraction `(1−s)` of
its reciprocal-space term `erf(βr)/r` is subtracted as a pair term; together with the scaled
real-space term `s·erfc(βr)/r` this gives `s/r` for the pair. The same construction is used
for the MM1 charges removed from the potential in section 1.

The real-space sums of the potential and of the gradient run over the same short-range list,
which holds every MM atom within `rcoulomb` of *any* QM atom, so an individual pair can be
farther apart than that. Both now drop such a pair, as they must to agree; the counter-term
above is not cut off, since the reciprocal-space contribution is not either. An MM atom that
is removed or scaled but is missing from the short-range list altogether is a fatal error with
PME: its reciprocal-space term could not be corrected.

Also with PME, DFTB+ receives the potential of the periodic images of the QM charges through a
callback and counts `Σ_A q_A V_img(A)` in its energy in full, while the Ewald energy of a charge
distribution with its own images is `½ Σ_A q_A V_img(A)` — and the image forces are those of the
halved term. The reported energy is corrected accordingly, whatever the rules of section 1 and 2
are. On a solvated tripeptide this is a fraction of a kJ/mol, but it varies with the geometry.

```
QM/MM gradient: GMX_QMMM_GRAD_EXCL = 3, 11 QM--MM pairs removed, 16 scaled with GMX_QMMM_FUDGE_QQ = 0.8333;
  1 link atoms, GMX_QMMM_GRAD_LA = MM1.
```

The energy that belongs to this gradient is the subject of section 3.

---

## 3. One model for the energy and the forces: `GMX_QMMM_RESPONSE` (mdrun)

DFTB+ returns an energy whose QM–MM electrostatics is the one of the QM Hamiltonian, i.e. of the
potential of section 1, while the forces are built with the rules of section 2. As soon as the two
sets of rules differ, the reported energy and the reported forces belong to different models.
Two corrections bring them back together: the first rebuilds the energy, the second supplies the
term of its gradient that no force term covers. They are one model and share one switch,
`GMX_QMMM_RESPONSE` (on by default, in the code and in the image); both are identically
zero when the two sets of rules coincide. It costs two extra DFTB+ calculations per step and
needs a tight `SCCTolerance`, 1e-8 or below.

### The energy

The QM–MM contribution of the Hamiltonian is replaced by the one of the gradient:

```
E = E(DFTB+) − Σ_A q_A φ_pot(A) + Σ_A q_A φ_grad(A)
```

The charges, the exclusions, the 1-4 factor and the link-atom treatment of the added term are
exactly those of the gradient, the redistribution of `GMX_QMMM_GRAD_LA=exclude` included. With
`GMX_QMMM_VARIANT=1` the contribution of the periodic images of the QM charges is rebuilt as well;
this costs two extra PME calls per step and is done only when the two charge sets differ.

With `GMX_QMMM_RESPONSE=off` this is left out and the energy follows the rules of the QM
Hamiltonian, as the code did before any of this existed — except for the image term of section 2,
which is halved either way, since that is a fix rather than a choice. The rebuilt energy costs
6–8 % of a step.

### The forces

The Mulliken charges are stationary (SCC) in the potential of the Hamiltonian, not in the one the
energy above is built with, so the Hellmann–Feynman argument does not apply to that energy and its
gradient carries one more term:

```
dE/dR = [DFTB+ gradient] + [gradient of section 2] + Σ_A (φ_grad − φ_pot)(A) · dq_A/dR
```

The last term is the response of the charges. It is evaluated without a coupled-perturbed
calculation: with `dV = φ_grad − φ_pot` held fixed,

```
W(ε) = min_q [ G(q) + q·(φ_pot + ε·dV) + ½ q·Φ·q ]     ⟹     dV · dq/dR = ∂/∂ε [ ∂W/∂R ]
correction = [ g(+ε) − g(−ε) ] / 2ε
```

where `g(±ε)` is the ordinary gradient of the SCC polarized by `φ_pot ± ε·dV`: the DFTB+ gradient
plus the electrostatic gradient built with the *sources of the potential* — the charges of
section 1, the fictitious points of the boundary scheme included, whose force is passed to MM1 and
MM2 by the chain rule. Two extra DFTB+ calculations per step, warm-started from the converged
density; `ε` is a fraction of `dV`, so the perturbation itself is tiny.

| variable | values | default | |
|---|---|---|---|
| `GMX_QMMM_RESPONSE` | `on`, `off` | `on` | `off` leaves the forces without the response term |
| `GMX_QMMM_RESPONSE_EPS` | float > 0 | `1e-3` | finite-difference step, as a fraction of `dV` |

**Use a tight `SCCTolerance`, 1e-8 or below** (the tests below used 1e-10), or the SCC noise
dominates the difference. There is no way to ask for one correction without the other: the
response term is the gradient of exactly the energy the first one reports, so they stand or fall
together.

**With `GMX_QMMM_GRAD_LA=exclude` the perturbation is not that difference.** The charge of a link
atom L is zero in the gradient and is spread over the receivers of its molecule, `q_k += c·q_L`
with `c = scalefactor / (number of receivers)`, so both charge sets depend on the Mulliken
charges, the QM–MM term is quadratic in them, and `dE/dq` differs per atom:

```
dE/dq_A = φ_grad(A) − φ_pot(A) + V_img[q_grad](A) − V_img[q](A)      (A not a link atom)
dE/dq_L = c · Σ_A q_grad(A) · φ_unit(A) − φ_pot(L) − V_img[q](L)
```

`φ_unit` is the potential of a unit charge on every receiver, with the exclusions of the
gradient. It replaces a sum over all of the receivers of the potential of the QM charges, by the
symmetry of the interaction, so one extra evaluation of the electrostatics per molecule with link
atoms and per step is enough — the reciprocal-space part of it is one more PME call. `φ_unit` is
purely geometric and carries no Mulliken charges. Everything after that is the same finite
difference.

```
QM/MM energy and forces (GMX_QMMM_RESPONSE = on): the QM--MM electrostatics of the
  reported energy follows the rules of the gradient, and the forces carry the response
  of the Mulliken charges to the difference of the two potentials, which makes them the
  gradient of that energy. Central finite difference, GMX_QMMM_RESPONSE_EPS = 0.001 -- two
  extra DFTB+ calculations per step whenever the rules of the potential and of the
  gradient differ. Use a tight SCCTolerance, 1e-8 or below.
```

### Verification

Central differences of the total potential energy (`h = 1e-4` nm, `SCCTolerance = 1e-10`) against
the forces of the same run, on a solvated tripeptide with one link atom, for the MM1 atoms of the
two cuts and one QM1 atom. |F(code) − (−dE/dx)| in kJ mol⁻¹ nm⁻¹:

| setup | MM1 (atom 9) | MM1 (atom 21) | QM1 (atom 19) |
|---|---|---|---|
| `POT_SCHEME=none`, `GRAD_EXCL=0` (rules coincide) | 0.008 | 0.008 | 0.001 |
| `CS`, `GRAD_EXCL=3`, response **on** | 0.006 | 0.010 | 0.002 |
| `CS`, `GRAD_EXCL=3`, response **off** | 97.5 | 194.3 | 61.3 |
| `RCD`, `GRAD_EXCL=3`, response **on** | 0.006 | 0.005 | 0.002 |

The forces there are 125–640 kJ mol⁻¹ nm⁻¹, so with the response the agreement is at the level of
the finite-difference noise, and it is the same with matched rules as with a charge scheme.

The rows with the response off were measured while the energy correction was still a separate
switch and stayed on, so they show exactly what is missing from the forces of that energy. With
the single switch, `off` takes the energy back to the rules of the QM Hamiltonian as well, and
the mismatch of that combination is different again (26 / 118 / −17 on another geometry) —
neither is a model anyone should run, they only measure the size of the term. The
same check with `GMX_QMMM_VARIANT` 2, 3 and 4 (switch, reaction field, shift) gives 0.000–0.010,
so the kernels of the fictitious charges agree with their potential for every variant.

Energy conservation, 50 ps NVE on that system after minimization (0.5 fs, `SCCTolerance = 1e-10`).
The drift is the slope of a linear fit of the total energy over 5–50 ps, the blocks are the same
slope over 10 ps stretches, and the RMS is the scatter about the fit:

| run | drift, kJ/(mol·ns) | by blocks | RMS, kJ/mol | ns/day |
|---|---|---|---|---|
| `none`, `GRAD_EXCL=0` (rules coincide) | 69.7 | 77 ± 4 | 0.174 | 1.52 |
| `CS`, `GRAD_EXCL=3`, response **on** | 57.1 | 66 ± 15 | 0.196 | 0.85 |
| `RCD`, `GRAD_EXCL=3`, response **on** | 77.0 | 72 ± 14 | 0.189 | 0.85 |
| `CS`, `GRAD_EXCL=3`, `GRAD_LA=exclude`, response **on** | 64.5 | 60 ± 13 | 0.183 | 0.96 |
| `CS`, `GRAD_EXCL=3`, response **off** | 560.5 | 969 ± 897 | 7.677 | 1.51 |
| `CS`, `GRAD_EXCL=3`, `GRAD_LA=exclude`, response **off** | 1477.4 | 1725 ± 1067 | 9.289 | 1.68 |

The mismatch of the forces with `GRAD_LA=exclude` is 123 / 309 / −113 kJ mol⁻¹ nm⁻¹ without the
response and −0.007 / 0.013 / −0.005 with it, the same check as above.

With the response a boundary charge scheme combined with the exclusions of the gradient conserves
energy as well as matched rules do, with the link atoms kept in the gradient or excluded from it.
The two rows with the response off were likewise run with the energy correction on, i.e. with the
energy of the conservative model and the forces of the other one. Without it the same run drifts ten times faster, its scatter
is forty times larger, and the block slopes vary by as much as their mean — the energy wanders
rather than drifts. The price is the last column: 1.8 times slower.

---

### The correction every n steps: `GMX_QMMM_CORR_STRIDE`

The response term costs two extra DFTB+ calculations per step. With `GMX_QMMM_CORR_STRIDE=n` it is
computed only every `n` steps, in a way that keeps the energy conserved. The energy is split as

```
E = W + C ,    W = E(DFTB+) − ½ Σ_A q_A V_img(A) ,    C = E − W
```

`W` is the energy of the QM Hamiltonian alone; its exact gradient is the DFTB+ gradient plus the
electrostatic gradient built with the sources of the potential (section 1). `C` is the correction of
this section, energy and response together, and `∇C = ∇E − ∇W`. Both parts are gradients, so
the split is conservative, and `C` is applied as an impulse (r-RESPA):

| step | computed | integrated with |
|---|---|---|
| `step % n == 0` | SCC, correction, response, `∇W` | `F_W + n·F_C` |
| other steps | SCC and `∇W` only | `F_W` |
| other step that needs the energy or the virial | as in the first row | `F_W` |

The energy and the virial are always those of the full model `E`. A step that is not an impulse
step but needs them (`nstcalcenergy`, `nstenergy`, `nstlog`, `nstpcouple`, the last step) computes
the correction for them without integrating it, so the schedule of the impulses is kept; this is
correct, but costs time, so keep those intervals multiples of `n` (mdrun prints a note otherwise).
Only `integrator = md` (leap-frog), with `GMX_QMMM_RESPONSE=on` and `GMX_QMMM_VARIANT` ≠ 0.

Applying the correction as an impulse is what makes this work: holding `F_C` constant for `n` steps
would break the time reversibility of the integrator and cause a drift.

The total energy written by leap-frog at an impulse step is shifted by a constant: its kinetic
energy is the average over the two half steps, and one of them carries the impulse. The shift grows
as `n² − 1` (0.074·(n² − 1) kJ/mol on the system below) and does not affect the drift.

`mts = yes` of GROMACS is not supported with QM/MM, and mdrun stops: the QM/MM forces are computed
with the long-range electrostatics, which MTS puts on its slow level, so the whole DFTB+ force —
the forces within the QM region included — would be applied only every `mts-level2-factor` steps.

**Verification.** `n = 1` reproduces the previous code bit for bit (trajectory, forces, energies).
At one geometry, the integrated forces with `n = 1, 2, 3` are `F_W + n·F_C` to the precision of
the output. 20 ps NVE of the solvated tripeptide with three link atoms (0.5 fs, `SCCTolerance =
1e-10`, `CS`, `GRAD_EXCL=3`, `GRAD_LA=MM1`, 4 OpenMP threads, a shared machine), fit over 2–20 ps:

| n | ns/day | speed-up | drift, kJ/(mol·ns) | by blocks | RMS, kJ/mol |
|---|---|---|---|---|---|
| 1 | 0.865 | 1.00 | 40.3 | 50 ± 32 | 0.313 |
| 2 | 1.169 | 1.35 | 56.3 | 56 ± 35 | 0.298 |
| 3 | 1.337 | 1.55 | 42.0 | 43 ± 47 | 0.320 |
| 4 | 1.449 | 1.68 | 49.1 | 46 ± 14 | 0.402 |
| 6 | 1.670 | 1.93 | 55.2 | 77 ± 37 | 0.718 |

The drift does not grow with `n` up to 6; the scatter starts to grow at `n = 4`. The correction
force on this system is large — up to ~2000 kJ mol⁻¹ nm⁻¹ on the backbone atoms next to the
cuts, as large as the total force — so the stride that is safe depends on the system and on the
boundary scheme; check the energy conservation before production.

## 4. Virial of the QM/MM forces (mdrun)

The QM/MM forces are added to a buffer of their own, which the single sum over the shift forces
does not see, so without a contribution of their own they are simply missing from the virial and
the pressure of a QM/MM run is wrong. `init_forcerec()` now marks a QM/MM run as having direct
virial contributions, and `QMMM_rec::calculate_QMMM()` supplies the tensor.

Every force is paired with the position it was computed from: the QM and MM atoms are taken as
the periodic images nearest to the first QM atom, which is what the minimum-image QM–MM terms
and the contiguous QM cluster of DFTB+ use. That gives the exact virial of everything computed
in real space. The reciprocal-space part of PME is different — the single sum `x ⊗ F` of
reciprocal-space forces is not the virial of an Ewald sum — so `gradient_QM_MM()` asks PME for
the virial of the grid energy of all of the charges, subtracts the virial of the MM charges
alone, which is not part of the QM/MM energy, and passes the difference on. With the response
correction the same difference is taken for the two perturbed calculations and differentiated,
because the response has forces of its own.

This is not optional: without it the pressure of a QM/MM run is simply wrong, and there is no
setting that reproduces the earlier behaviour.

**Extra work.** Only on the steps where GROMACS asks for the virial — `nstcalcenergy`, or every
`nstpcouple` step with a barostat — and only with PME, where it is one more PME call, plus two
more when the response correction runs. Elsewhere it costs nothing: the real-space part is a
sum over forces that are there anyway. Rectangular boxes only, like the rest of this interface.

### Verification and cost

The check is `dU/dε = 2·tr(Ξ)` under isotropic scaling of the box, by finite difference of the
total potential energy against the trace of the virial in the energy file. On a solvated
dipeptide with one link atom (`dU/dε` around −1.1·10⁵ kJ/mol):

| setup | `dU/dε` − 2·tr(Ξ) | as a pressure |
|---|---|---|
| `none`, `GRAD_EXCL=0` (rules coincide) | −1.7 | 0.3 bar |
| `CS`, `GRAD_EXCL=3`, response on | −4.9 | 0.9 bar |
| `CS`, `GRAD_EXCL=3`, `GRAD_LA=exclude`, response on | −5.1 | 0.9 bar |
| `CS`, `GRAD_EXCL=3`, reaction field | 0.2 | 0.0 bar |
| the same without the contribution of the QM/MM forces | −814.2 | **141 bar** |

The last row is what the code did before this section existed: the QM/MM forces were missing
about 140 bar of pressure from that system, and what is left
with the correction is the noise of the finite difference. The reaction-field row has no
reciprocal space and comes out exact.

Measured cost on the same tripeptide as above (2000 steps, `nstcalcenergy` as given):

| | without this virial | with it |
|---|---|---|
| response off, `nstcalcenergy = 1` | 2.43 ns/day | 1.88 ns/day |
| response off, `nstcalcenergy = 100` | — | 2.81 ns/day |
| response on, `nstcalcenergy = 1` | 0.97 ns/day | 0.96 ns/day |
| response on, `nstcalcenergy = 100` | — | 1.03 ns/day |

(The first column was measured with a build that leaves the contribution out.) The virial costs
23 % when it is asked for at every step and nothing else is running, 1 % when
the response correction is on — the extra PME calls disappear next to the extra SCC ones — and
effectively nothing at a realistic `nstcalcenergy`.

---

## 5. Topology at the boundary (grompp)

### `GMX_QMMM_BONDED_SCHEME`

| value | bonded terms removed |
|---|---|
| `classic` (default) | every term in which all but one atom are QM (so a QM–QM–MM angle and a QM–QM–QM–MM dihedral go), because the QM calculation with the link atom describes it |
| `amber` | only terms whose atoms are all QM; every term with an MM atom is kept at the force-field level |

Bonds between two QM atoms are converted to connections (`F_CONNBONDS`), so the connectivity
stays complete. The scheme is written into the `tpr`; mdrun only reminds you of that if it
sees the variable.

### `GMX_QMMM_LJ_SCHEME`

| value | Lennard-Jones between QM and MM atoms |
|---|---|
| `forcefield` (default) | by the exclusion rules of the force field (`nrexcl`, `[ pairs ]`); only the LJ within the QM region is excluded |
| `exclude` | in addition, the LJ and LJ-14 of every QM atom with the MM atoms bonded to the QM region are excluded (`classic` only) |

No LJ exclusions are generated for the link atoms; give them zero LJ parameters.

### Restraints

Position, flat-bottomed position, distance, orientation, angle and dihedral restraints and
restraint potentials are always kept, also on QM atoms.

### Summary printed by grompp

```
QM/MM: force-field terms removed with the 'classic' scheme, by interaction type:
  interaction                all-QM     QM--MM    MM-only
  Angle                          21          3          0
  Proper Dih.                    26          6          0
  Improper Dih.                   2          0          0
  LJ-14                          20          0          0
  total                          69          9          0
```

`all-QM` terms are described by the QM calculation, `QM--MM` terms span the boundary. The
`LJ-14` row counts `[ pairs ]` entries (1-4 LJ and 1-4 Coulomb together); pairs of two QM
atoms are always removed.

---

## 6. Reports

| file | written by | content |
|---|---|---|
| `qmmm_topology_report.txt` | grompp | QM atoms, boundary bonds, every removed bonded term, the QM–QM bonds converted to connections, removed LJ-14 pairs, LJ exclusions, and the final QM–MM LJ exclusions and LJ-14 pairs of the `tpr` |
| `qmmm_exclusion_report.txt` | mdrun | QM atoms, link atoms, the MM1 atoms removed from the potential, the `AMBER` shares, the fictitious charges, every QM–MM pair removed or scaled in the gradient with the rule that produced it, and the QM–MM LJ exclusions and LJ-14 pairs of the `tpr` |

Atom numbers are global and 1-based, as in the `.gro` file, with residue and atom names. The
file names can be changed with `GMX_QMMM_TOPOLOGY_REPORT` and `GMX_QMMM_EXCLUSION_REPORT`;
`GMX_QMMM_REPORTS=off` (or `0`, `no`, `false`) switches both reports off.

---

## 7. QM/MM electrostatics variant

| variable | meaning |
|---|---|
| `GMX_QMMM_VARIANT=0` | no electrostatic QM/MM interaction (vacuum QM) — the default when unset |
| `GMX_QMMM_VARIANT=1` | PME (requires a periodic system) |
| `GMX_QMMM_VARIANT=2` | switched cut-off |
| `GMX_QMMM_VARIANT=3` | reaction field |
| `GMX_QMMM_VARIANT=4` | shifted cut-off |
| `GMX_QMMM_PME_DIPCOR` | dipole (surface) correction for PME — disabled: with `GMX_QMMM_VARIANT=1` mdrun prints why and exits; with any other variant it is ignored |

All boundary schemes of sections 1–4 work with every variant.

---

## 8. DFTB output files (mdrun)

Each of the following is set to an **integer stride in steps**; the file is opened in append
mode in the run directory on step 0 and written every *N* steps. Unset means no file. The
variables that describe the MM environment are ignored when `GMX_QMMM_VARIANT=0`.

| variable | file | content |
|---|---|---|
| `GMX_DFTB_CHARGES=N` | `qm_dftb_charges.xvg` | Mulliken charges of the QM atoms |
| `GMX_DFTB_ESP=N` | `qm_dftb_esp.xvg` | potential on each QM atom, MM and QM images summed |
| `GMX_DFTB_ESP_SPLIT=N` | `qm_dftb_esp_split.xvg` | the same potential with the two contributions kept apart |
| `GMX_DFTB_QM_COORD=N` | `qm_dftb_qm.qxyz` | QM coordinates and charges (XYZQ) |
| `GMX_DFTB_MM_COORD=N` | `qm_dftb_mm.qxyz` | coordinates and charges of the MM atoms **on the short-range list** |
| `GMX_DFTB_MM_COORD_FULL=N` | `qm_dftb_mm_full.qxyz` | coordinates and charges of **all** MM atoms |
| `GMX_DFTB_QMMM_GRAD=N` | `qm_dftb_grad.xvg` | gradients on the QM atoms and on the short-range MM atoms |
| `GMX_DFTB_QMMM_GRAD_FULL=N` | `qm_dftb_grad_full.xvg` | gradients on **all** MM atoms (PME only) |
| `GMX_DFTB_ENERGY_CORR=N` | `qm_dftb_energy_corr.xvg` | the correction of section 3 and the corrected QM energy, kJ/mol |

`GMX_DFTB_MM_COORD_FULL` and `GMX_DFTB_QMMM_GRAD_FULL` on a solvated system write the whole
box every *N* steps — pick a large stride.

### Splitting the potential on the QM atoms

The external potential has two sources: the MM point charges (with the scheme of section 1)
and — with PME — the periodic images of the QM charges. `GMX_DFTB_ESP_SPLIT` writes one row
per written step, the step number followed by three numbers per QM atom, in volts:

```
       0  2.22433  1.07294  3.29727  3.58481  1.07115  4.65596  2.56784 ...
           |        |        |
           |        |        the sum, i.e. what qm_dftb_esp.xvg contains
           |        the periodic images of the QM charges
           the MM atoms
```

The second number is zero unless `GMX_QMMM_VARIANT=1`. With PME the first number is the
Ewald potential of the MM subsystem, periodic images of the MM charges included; the cut-off
variants give a plain pair sum.

### Gradients

`GMX_DFTB_QMMM_GRAD` writes the gradients before the QM gradient from DFTB+ and the
electrostatic gradient computed by GROMACS are added together — one block for the QM atoms
and one for the MM atoms of the short-range list:

```
QM gradients: DFTB+, electrostatic, total (hartree/bohr) step 0
QM     1   -0.0420499  -0.0223395   0.0009268    0.0007340  -0.0012573  -0.0017847   -0.0413159  -0.0235968  -0.0008579
...
MM gradients on the short-range list (hartree/bohr) step 0
MM     3        3    0.0000568   0.0026999  -0.0005152
```

A QM row carries the running number of the QM atom (the order of `qm_dftb_qm.qxyz` and
`qm_dftb_charges.xvg`) and three vectors: the gradient returned by DFTB+, the electrostatic
gradient due to the environment (with the exclusions of section 2), and their sum. An MM row
carries the running number on the short-range list and the global atom number (1-based, as
in the `.gro`). Units are hartree/bohr; these are gradients, the force is their negative.
Multiply by `HARTREE_BOHR2MD` ≈ 4.96147·10⁴ for kJ/mol/nm. With PME the electrostatic column
also contains the periodic images of the QM charges.

`GMX_DFTB_QMMM_GRAD_FULL` adds the gradients on all MM atoms (PME only), one row per atom with
the global atom number. An MM atom of the short-range list appears in both files, and its
gradient is the sum of the two entries.

---

## Environment variables

| variable | read by | values | code default | image preset |
|---|---|---|---|---|
| `GMX_QMMM_VARIANT` | mdrun | `0`–`4` | `0` | `1` |
| `GMX_QMMM_BONDED_SCHEME` | grompp | `classic`, `amber` | `classic` | `classic` |
| `GMX_QMMM_LJ_SCHEME` | grompp | `forcefield`, `exclude` | `forcefield` | `forcefield` |
| `GMX_QMMM_POT_SCHEME` | mdrun | `none`, `RC`, `RCD`, `CS`, `AMBER` | `none` | `CS` |
| `GMX_QMMM_GRAD_EXCL` | mdrun | `0`–`3`, `BONDED` | `3` | `3` |
| `GMX_QMMM_GRAD_LA` | mdrun | `MM1`, `QM1`, `exclude` | `MM1` | `MM1` |
| `GMX_QMMM_FUDGE_QQ` | mdrun | float | force-field `fudgeQQ` | — |
| `GMX_QMMM_RESPONSE` | mdrun | `on`, `off` | `on` | `on` |
| `GMX_QMMM_RESPONSE_EPS` | mdrun | float > 0 | `1e-3` | — |
| `GMX_QMMM_CORR_STRIDE` | mdrun | integer ≥ 1 | `1` | `1` |
| `GMX_QMMM_REPORTS` | grompp, mdrun | `off`, `0`, `no`, `false` | on | — |
| `GMX_QMMM_TOPOLOGY_REPORT` | grompp | file name | `qmmm_topology_report.txt` | — |
| `GMX_QMMM_EXCLUSION_REPORT` | mdrun | file name | `qmmm_exclusion_report.txt` | — |
| `GMX_QMMM_PME_DIPCOR` | mdrun | set/unset | unset (disabled) | — |
| `GMX_DFTB_CHARGES` | mdrun | stride in steps | off | — |
| `GMX_DFTB_ESP` | mdrun | stride in steps | off | — |
| `GMX_DFTB_ESP_SPLIT` | mdrun | stride in steps | off | — |
| `GMX_DFTB_QM_COORD` | mdrun | stride in steps | off | — |
| `GMX_DFTB_MM_COORD` | mdrun | stride in steps | off | — |
| `GMX_DFTB_MM_COORD_FULL` | mdrun | stride in steps | off | — |
| `GMX_DFTB_QMMM_GRAD` | mdrun | stride in steps | off | — |
| `GMX_DFTB_QMMM_GRAD_FULL` | mdrun | stride in steps | off | — |
| `GMX_DFTB_ENERGY_CORR` | mdrun | stride in steps | off | — |

An unknown value of `GMX_QMMM_BONDED_SCHEME`, `GMX_QMMM_LJ_SCHEME`, `GMX_QMMM_POT_SCHEME`,
`GMX_QMMM_GRAD_EXCL`, `GMX_QMMM_GRAD_LA`, `GMX_QMMM_FUDGE_QQ`, `GMX_QMMM_RESPONSE`, `GMX_QMMM_CORR_STRIDE` or
`GMX_QMMM_RESPONSE_EPS` is a fatal error.

---

## References

- H. Lin, D. G. Truhlar, *J. Phys. Chem. A* **109**, 3991 (2005) — RC and RCD schemes.
- P. Sherwood *et al.*, *J. Mol. Struct. THEOCHEM* **632**, 1 (2003) — ChemShell, charge shift.
- T. Kubař, K. Welke, G. Groenhof, *J. Comput. Chem.* **36**, 1978 (2015) — DFTB3 QM/MM in GROMACS.

## Licence

GROMACS is distributed under the GNU LGPL v2.1; see `COPYING`. The modifications described
here are released under the same terms.
