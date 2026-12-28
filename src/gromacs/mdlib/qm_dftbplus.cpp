/*
 * This file is part of the GROMACS molecular simulation package.
 *
 * Copyright (c) 1991-2000, University of Groningen, The Netherlands.
 * Copyright (c) 2001-2008, The GROMACS development team.
 * Copyright (c) 2013,2014,2015,2017, by the GROMACS development team, led by
 * Mark Abraham, David van der Spoel, Berk Hess, and Erik Lindahl,
 * and including many others, as listed in the AUTHORS file in the
 * top-level source directory and at http://www.gromacs.org.
 *
 * GROMACS is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public License
 * as published by the Free Software Foundation; either version 2.1
 * of the License, or (at your option) any later version.
 *
 * GROMACS is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with GROMACS; if not, see
 * http://www.gnu.org/licenses, or write to the Free Software Foundation,
 * Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA.
 *
 * If you want to redistribute modifications to GROMACS, please
 * consider that scientific software is very special. Version
 * control is crucial - bugs must be traceable. We will be happy to
 * consider code for inclusion in the official distribution, but
 * derived work must not be called official GROMACS. Details are found
 * in the README & COPYING files - if they are missing, get the
 * official version at http://www.gromacs.org.
 *
 * To help us fund GROMACS development, we humbly ask that you cite
 * the research papers on the package. Check out http://www.gromacs.org.
 */
#include "gmxpre.h"

#include "config.h"

// When not built in a configuration with QMMM support, much of this
// code is unreachable by design. Tell clang not to warn about it.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-noreturn"

#if GMX_QMMM_DFTBPLUS

#if defined(__linux__)
#    include <dlfcn.h>
#endif
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "gromacs/fileio/confio.h"
#include "gromacs/ewald/pme.h"
//#include "gromacs/ewald/pme-internal.h"
#include "gromacs/ewald/ewald_utils.h"
#include "gromacs/gmxlib/network.h"
#include "gromacs/gmxlib/nrnb.h"
#include "gromacs/math/units.h"
#include "gromacs/math/vec.h"
#include "gromacs/mdlib/qmmm.h"
#include "gromacs/mdlib/gmx_omp_nthreads.h"
#include "gromacs/utility/gmxomp.h"
#include "gromacs/mdtypes/forcerec.h"
#include "gromacs/mdtypes/md_enums.h"
#include "gromacs/timing/cyclecounter.h"
#include "gromacs/timing/walltime_accounting.h"
#include "gromacs/utility/fatalerror.h"
#include "gromacs/utility/smalloc.h"
#include "gromacs/pbcutil/pbc.h"

//#include "dftbplus_gromacs.h"
#include "gromacs/mdlib/qm_dftbplus.h"

typedef struct Context {
  bool              pme;
  int               n;
  const t_commrec*  cr;
  QMMM_rec*         qr;
//const t_forcerec* fr;
  t_nrnb*           nrnb;
  gmx_wallcycle_t   wcycle;
  real              rcoul;
  real              ewaldcoeff_q;
} Context;

// extern "C" {void readdftbplusinput();}
// extern "C" {void performdftbpluscalculation(real *e, int *n, real x[], real q[], real extshift[], real f[]);}

/* Fill up the context (status structure) with all the relevant data
 */
void initialize_context(Context*          cont,
                        int               nrQMatoms,
                        int               qmmm_variant,
                        QMMM_rec*         qr_in,
                     // const t_forcerec* fr_in,
                        const t_inputrec* ir_in,
                        const t_commrec*  cr_in)
                     // gmx_wallcycle_t   wcycle_in)
//                      const real        rcoul_in,
//                      const real        ewaldcoeff_q_in)
{
  /* The "cr" and "qr" structures will be initialized
   *   at the start of every MD step,
   *   and will be remembered for all of the SCC iterations.
   * That way, these data need not pass through the DFTB+ program.
   *
   * NOTE: In the new "C++" implementation,
   *       this is called from the constructor QMMM_rec::QMMM_rec(),
   *       so the object qr is not available yet!
   */

  if (qmmm_variant == eqmmmPME) {
      cont->pme = true;
  } else {
      cont->pme = false;
  }
  printf("qmmm_variant = %d\n", qmmm_variant);
  printf("cont->pme = %s\n", cont->pme ? "true" : "false");
//cont->n = fr_in->qr->qm[0].nrQMatoms; // object qr not available yet!
  cont->n = nrQMatoms;
  printf("cont->n = %d\n", cont->n);
  if (cont->pme)
  {
      cont->cr           = cr_in;
      cont->qr           = qr_in;
   // cont->wcycle       = wcycle_in;
      cont->rcoul        = ir_in->rcoulomb;
      cont->ewaldcoeff_q = calc_ewaldcoeff_q(ir_in->rcoulomb, ir_in->ewald_rtol);
      printf("cont->cr = %p\n", cont->cr);
      printf("cont->qr = %p\n", cont->qr);
      printf("cont->qr->pmedata = %p\n", cont->qr->pmedata);
      printf("cont->qr->pmedata* = %p\n", *cont->qr->pmedata);
      printf("cont->rcoul = %f\n", cont->rcoul);
      printf("cont->ewaldcoeff_q = %f\n", cont->ewaldcoeff_q);
  }

  return;
}

/* Calculate the external potential due to periodic images of QM atoms with PME.
 */
void calcQMextPotPME(Context *cont, double *q, double *extpot)
{
//int n = cont->fr->qr->qm[0]->nrQMatoms;
  int n = cont->n;

//printf("calcQMextPotPME: %s\n", setup ? "setup" : "calculation");

  if (cont->pme)
  {
      /* PERFORM THE REAL CALCULATION */
      real *extpot_real;
      snew(extpot_real, n);
      for (int i=0; i<n; i++)
      {
          cont->qr->qm[0].QMcharges_set(i, (real) -q[i]); // check sign TODO
      }
      cont->qr->calculate_complete_QM_QM(cont->cr, cont->nrnb, cont->wcycle, *cont->qr->pmedata, extpot_real);
      for (int i=0; i<n; i++)
      {
          extpot[i] = (double) - extpot_real[i]; // sign OK
      }
      sfree(extpot_real);
  }
  else
  {
      for (int i=0; i<n; i++)
      {
          extpot[i] = 0.;
      }
  }

  return;
}

/* The wrapper for the calculation of external potential
 *   due to the periodic images of QM atoms with PME.
 */
extern "C" void calcqmextpot(void *refptr, double *q, double *extpot)
{
  Context *cont = (Context *) refptr;
  calcQMextPotPME(cont, q, extpot);
  return;
}

/* The wrapper for the calculation of grdient of external potential
 *   due to the periodic images of QM atoms with PME.
 * This is function does not calculate anything,
 *   because it is not needed in this DFTB+Gromacs implementation.
 */
extern "C" void calcqmextpotgrad(void *refptr, gmx_unused double *q, double *extpotgrad)
{
  Context *cont = (Context *) refptr;
  for (int i=0; i<3*cont->n; i++)
      extpotgrad[i] = 0.;
  return;
}

/* DFTBPLUS interface routines */

// Use the PP team selected by mdrun, including when -ntomp is automatic.
// DFTB+ runs on the calling thread and can invoke BLAS during initialization.
static void configureDftbThreads()
{
    const int threads = std::max(1, gmx_omp_nthreads_get(emntDefault));
    gmx_omp_set_num_threads(threads);
    printf("QM/MM threads: DFTB+ OpenMP=%d\n", gmx_omp_get_max_threads());
#if defined(__linux__)
    // Resolve the linked backend without introducing a second BLAS dependency.
    using SetInt = void (*)(int);
    using GetInt = int (*)();
    const auto setMkl = reinterpret_cast<SetInt>(dlsym(RTLD_DEFAULT, "MKL_Set_Num_Threads"));
    const auto getMkl = reinterpret_cast<GetInt>(dlsym(RTLD_DEFAULT, "MKL_Get_Max_Threads"));
    const auto setDynamic = reinterpret_cast<SetInt>(dlsym(RTLD_DEFAULT, "MKL_Set_Dynamic"));
    const auto setBlas = reinterpret_cast<SetInt>(dlsym(RTLD_DEFAULT, "openblas_set_num_threads"));
    const auto getBlas = reinterpret_cast<GetInt>(dlsym(RTLD_DEFAULT, "openblas_get_num_threads"));
    if (setMkl && getMkl && setDynamic)
    {
        setDynamic(0);
        setMkl(threads);
        printf("QM/MM threads: Intel MKL=%d\n", getMkl());
    }
    else if (setBlas && getBlas)
    {
        // Also overrides OPENBLAS_NUM_THREADS for the pthreads implementation.
        setBlas(threads);
        printf("QM/MM threads: OpenBLAS=%d\n", getBlas());
    }
    else
    {
        fprintf(stderr, "QM/MM: unable to set the BLAS thread count for DFTB+.\n");
    }
#endif
}

void init_dftbplus(QMMM_QMrec*       qm,
                   QMMM_rec*         qr,
                // const t_forcerec* fr,
                   const t_inputrec* ir,
                   const t_commrec*  cr)
                // gmx_wallcycle_t   wcycle)
//void init_dftbplus(t_forcerec *fr)
{
    /* perhaps check the geometry first, to see which elements we have? */

    // variables
    int nAtom;
    int nSpecies;
    char ptrElement[20][3]; // element names may have up to 2 characters (+1 null termination)
    int *ptrSpecies;
    int *atomicNumber;
    int atomicNumberBySpecies[20];
    char chemSymbol[55][3] = { "XX",
          "H",                                      "He",
          "Li", "Be", "B",  "C",  "N",  "O",  "F",  "Ne",
          "Na", "Mg", "Al", "Si", "P",  "S",  "Cl", "Ar",
          "K",  "Ca",
          "Sc", "Ti", "V",  "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
                      "Ga", "Ge", "As", "Se", "Br", "Kr",
          "Rb", "Sr",
          "Y ", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
                      "In", "Sn", "Sb", "Te", "I",  "Xe" };

    static DftbPlus  calculator;
    DftbPlusInput    input;

    /* This structure will be passed through DFTB+
     *   into the Gromacs calculator calcQMextPot
     */
  //static Context *cont;
  //snew(cont, 1);

  //initialize_context(cont, qm->nrQMatoms, qm->qmmm_variant, fr, ir, cr, nrnb, wcycle);
    snew(qm->dftbContext, 1);
    initialize_context(qm->dftbContext, qm->nrQMatoms_get(), qm->qmmm_variant_get(), qr, ir, cr); //, wcycle);
  //qm->dftbContext = cont;

    snew(qm->dpcalc, 1);

    /* Fill up the context with all the relevant data! */

    /* Initialize the DFTB+ calculator */
    configureDftbThreads();
    dftbp_init(&calculator, "dftb_in.out");
    printf("DFTB+ calculator has been created!\n");

    {
        int apiMajor, apiMinor, apiPatch;
        dftbp_api(&apiMajor, &apiMinor, &apiPatch);
        printf("Linked DFTB+ API version = %d.%d.%d\n", apiMajor, apiMinor, apiPatch);
    }

    /* Parse the input file and store the input-tree */
    dftbp_get_input_from_file(&calculator, "dftb_in.hsd", &input);
    printf("DFTB+ input has been read!\n");

    /* Pass the list of QM atoms to DFTB+ */
    nAtom = qm->nrQMatoms_get();
    snew(ptrSpecies, nAtom);
    snew(atomicNumber, nAtom);
    // read the atomic numbers of QM atoms, and set up the lists
    nSpecies = 0;
    for (int i=0; i<nAtom; i++)
    {
        atomicNumber[i] = qm->atomicnumberQM_get(i);
        // is this a new chemical element?
        bool newElement = true;
        for (int j=0; j<i; j++)
            if (atomicNumber[i] == atomicNumber[j])
                newElement = false;
        // if it is a new element, introduce it in the list
        if (newElement)
        {
            atomicNumberBySpecies[nSpecies] = atomicNumber[i];
            nSpecies++;
            ptrSpecies[i] = nSpecies; // this numbering will start at 1 (and not 0)
        }
        else
        {
            for (int k=0; k<nSpecies; k++)
                if (atomicNumber[i] == atomicNumberBySpecies[k])
                    ptrSpecies[i] = k+1; // because numbering starts at 1
        }
    }
    // assemble the list of chemical species
    for (int k=0; k<nSpecies; k++)
        strcpy(ptrElement[k], chemSymbol[atomicNumberBySpecies[k]]);
    // check what is being passed to DFTB+
    printf("This is being passed from Gromacs to DFTB+:\n");
    printf("No. of QM atoms = %d\n", nAtom);
    printf("No. of chem. species = %d:", nSpecies);
    for (int k=0; k<nSpecies; k++)
        printf(" %d=%s", k+1, ptrElement[k]);
    printf("\n");
    printf("Species by atom:\n");
    for (int i=0; i<nAtom; i++)
        printf("Atom %d is species %d\n", i+1, ptrSpecies[i]);

    // NOTE: DFTB+'s C API no longer accepts a programmatically supplied atom
    // list (the old dftbp_get_atom_list() call was removed upstream). The QM
    // atom identities/order above must match the Geometry block already
    // present in dftb_in.hsd, which dftbp_get_input_from_file() has parsed.

    sfree(atomicNumber);
    sfree(ptrSpecies);

    /* Set up the calculator by processing the input tree */
    dftbp_process_input(&calculator, &input);
    printf("DFTB+ input has been processed!\n");

    qm->dpcalc = &calculator;

    /* Register the callback functions which calculate
     * the external potential and its gradient
     */
    dftbp_register_ext_pot_generator(qm->dpcalc,
                                   //cont,
                                     qm->dftbContext,
                                     calcqmextpot,
                                     calcqmextpotgrad);

    /* Alternatively - modify the geometry/elements information here,
     * based on what we have in the Gromacs topology!
     */

    return;
} /* init_dftbplus */

/* The response of the Mulliken charges to the difference of the two potentials.
 *
 * The charges q are stationary (SCC) in the potential V' of the QM Hamiltonian plus the
 *   potential of the periodic QM images, while the reported energy is built with the
 *   potential of the gradient, V~ = V' + dV:
 *
 *     E = G(q) + q.V~ + 1/2 q.Phi.q ,   dE/dq = dV  at the SCC solution,
 *     dE/dR = [DFTB+ gradient] + [gradient with the rules of the gradient] + dV . dq/dR .
 *
 *   The last term is what no other part of the code covers. With dV held fixed it is a
 *   derivative with respect to the strength of the perturbation,
 *
 *     dV . dq/dR = d/d(eps) [ dW/dR ] ,
 *     W(eps) = min_q [ G(q) + q.(V' + eps*dV) + 1/2 q.Phi.q ] ,
 *
 *   and dW/dR is an ordinary Hellmann-Feynman gradient of the perturbed calculation: the
 *   DFTB+ gradient plus the electrostatic gradient built with the sources of V', at the
 *   charges q(eps). The central difference uses two additional SCC calculations.
 *   The forward difference uses the original solution and one additional SCC calculation.
 *   Both methods need tight SCC convergence to limit cancellation error.
 *
 * The perturbation dV is dE/dq at the SCC solution, which energy_correction() supplies. It is
 *   the plain difference of the two potentials with the usual charge sets, and something less
 *   symmetric with GMX_QMMM_GRAD_LA=exclude, where the interaction is quadratic in the
 *   Mulliken charges; the finite-difference machinery below does not care which.
 */
static void response_correction(QMMM_rec*                  qr,
                                QMMM_QMrec*                qm,
                                const QMMM_MMrec&          mm,
                                const t_commrec*           cr,
                                t_nrnb*                    nrnb,
                                gmx_wallcycle_t            wcycle,
                                int                        variant,
                                const double*              pot,
                                double*                    potgrad,
                                const std::vector<double>& dV,
                                const double*              baseGradient,
                                rvec*                      QMgrad,
                                rvec*                      partgrad,
                                rvec*                      MMgrad,
                                rvec*                      MMgrad_full)
{
    const int    n       = qm->nrQMatoms_get();
    const int    nMM     = mm.nrMMatoms;
    const int    nMMfull = (variant == eqmmmPME) ? mm.nrMMatoms_full : 0;
    const double eps     = qr->responseEps;
    const bool   forward = qr->responseMethod == QMMM_rec::ResponseMethod::Forward;

    /* The extra SCC calculations overwrite both of these through the callback that supplies
     * the potential of the periodic QM images; the step's own values are restored at the end.
     */
    std::vector<real>   qSaved(n);
    std::vector<double> imageSaved(n);
    for (int j = 0; j < n; j++)
    {
        qSaved[j]     = qm->QMcharges_get(j);
        imageSaved[j] = qm->pot_qmqm_get(j);
    }

    std::vector<double> potPert(n), qPert(n);
    std::vector<double> gPert[2];
    rvec*               partPert[2];
    rvec*               mmPert[2];
    rvec*               mmFullPert[2];
    /* The reciprocal-space virial correction of this step, and the one of each perturbed
     * calculation: the response contributes to the virial through its own forces, whose
     * reciprocal-space part needs the same treatment, and the derivative with respect to
     * the perturbation gives it by the same finite difference.
     */
    matrix recipVirStep, recipVirPert[2];
    copy_mat(qr->recipVirialCorrection, recipVirStep);

    for (int p = 0; p < 2; p++)
    {
        if (forward && p == 1)
        {
            // g(0) uses the original SCC solution. Its electrostatic part must
            // use the Hamiltonian rules, just like g(+eps), even in mixed modes.
            gPert[p].assign(baseGradient, baseGradient + 3 * n);
            for (int j = 0; j < n; j++)
            {
                qm->QMcharges_set(j, qSaved[j]);
                qm->pot_qmqm_set(j, imageSaved[j]);
            }
        }
        else
        {
            const double sign = (p == 0) ? 1. : -1.;
            for (int j = 0; j < n; j++)
            {
                // DFTB+ takes the negative of the potential, as in the main call below
                potPert[j] = pot[j] - sign * eps * dV[j];
            }
            gPert[p].assign(3 * n, 0.);
            double ePert;
            wallcycle_start(wcycle, ewcQM);
            dftbp_set_external_potential(qm->dpcalc, potPert.data(), potgrad);
            dftbp_get_energy(qm->dpcalc, &ePert);
            dftbp_get_gross_charges(qm->dpcalc, qPert.data());
            dftbp_get_gradients(qm->dpcalc, gPert[p].data());
            wallcycle_stop(wcycle, ewcQM);

            for (int j = 0; j < n; j++)
            {
                qm->QMcharges_set(j, (real) qPert[j]);
            }
        }
        snew(partPert[p], n);
        snew(mmPert[p], std::max(nMM, 1));
        mmFullPert[p] = nullptr;
        if (variant == eqmmmPME)
        {
            snew(mmFullPert[p], std::max(nMMfull, 1));
        }
        qr->gradient_QM_MM(cr, nrnb, wcycle, (variant == eqmmmPME ? *qr->pmedata : nullptr),
                           variant, partPert[p], mmPert[p], mmFullPert[p], true);
        copy_mat(qr->recipVirialCorrection, recipVirPert[p]);
    }

    const double invStep = 1. / (forward ? eps : 2. * eps);
    for (int i = 0; i < n; i++)
    {
        for (int m = 0; m < DIM; m++)
        {
            QMgrad[i][m] += (real)((gPert[0][3 * i + m] - gPert[1][3 * i + m]) * invStep);
            partgrad[i][m] += (real)((partPert[0][i][m] - partPert[1][i][m]) * invStep);
        }
    }
    for (int k = 0; k < nMM; k++)
    {
        for (int m = 0; m < DIM; m++)
        {
            MMgrad[k][m] += (real)((mmPert[0][k][m] - mmPert[1][k][m]) * invStep);
        }
    }
    for (int k = 0; k < nMMfull; k++)
    {
        for (int m = 0; m < DIM; m++)
        {
            MMgrad_full[k][m] += (real)((mmFullPert[0][k][m] - mmFullPert[1][k][m]) * invStep);
        }
    }

    if (qr->computeVirial)
    {
        for (int a = 0; a < DIM; a++)
        {
            for (int b = 0; b < DIM; b++)
            {
                recipVirStep[a][b] += (recipVirPert[0][a][b] - recipVirPert[1][a][b]) * invStep;
            }
        }
    }
    copy_mat(recipVirStep, qr->recipVirialCorrection);

    for (int p = 0; p < 2; p++)
    {
        sfree(partPert[p]);
        sfree(mmPert[p]);
        if (mmFullPert[p] != nullptr)
        {
            sfree(mmFullPert[p]);
        }
    }
    for (int j = 0; j < n; j++)
    {
        qm->QMcharges_set(j, qSaved[j]);
        qm->pot_qmqm_set(j, imageSaved[j]);
    }
} // response_correction

real call_dftbplus(QMMM_rec*         qr,
                   const t_commrec*  cr,
                   QMMM_QMrec*       qm,
                   const QMMM_MMrec& mm,
                   rvec              f[],
                   rvec              fshift[],
		           t_nrnb*           nrnb,
                   gmx_wallcycle_t   wcycle)
{
    static int step = 0;
    static FILE *f_q = nullptr;
    static FILE *f_p = nullptr;
    static FILE *f_p_split = nullptr;
    static FILE *f_energy_corr = nullptr;
    static int   output_freq_energy_corr = 0;
    static FILE *f_x_qm = nullptr;
    static FILE *f_x_mm = nullptr;
    static FILE *f_x_mm_full = nullptr;
    static FILE *f_grad = nullptr;
    static FILE *f_grad_full = nullptr;
    static int output_freq_q;
    static int output_freq_p;
    static int output_freq_p_split;
    static int output_freq_x_qm;
    static int output_freq_x_mm;
    static int output_freq_x_mm_full;
    static int output_freq_grad;
    static int output_freq_grad_full;

    double QMener;
 // bool lPme = (qm->qmmm_variant == eqmmmPME);
    (void) fshift;

    qm->dftbContext->nrnb = nrnb;
    int n = qm->nrQMatoms_get();

    double *x, *grad, *pot, *potgrad, *q; // real instead of rvec, to help pass data to fortran
    real *pot_sr = nullptr, *pot_lr = nullptr;
    rvec *QMgrad = nullptr, *MMgrad = nullptr, *MMgrad_full = nullptr;

    snew(x, 3*n);
    snew(grad, 3*n);
    for (int i=0; i<3*n; i++)
        grad[i] = 0.;
    snew(pot, n);
    snew(potgrad, 3*n); // dummy parameter; not used at this moment
    for (int i=0; i<3*n; i++)
        potgrad[i] = 0.;
    snew(q, n);
    for (int i=0; i<n; i++)
        q[i] = 0.;
    snew(pot_sr, n);
    snew(pot_lr, n);

    snew(QMgrad, qm->nrQMatoms_get());

    if (step == 0) {
        char *env;

        if ((env = getenv("GMX_DFTB_CHARGES")) != nullptr)
        {
            output_freq_q = atoi(env);
            f_q = fopen("qm_dftb_charges.xvg", "a");
            printf("The QM charges will be saved in file qm_dftb_charges.xvg every %d steps.\n", output_freq_q);
        }

        if (qm->qmmm_variant_get() != eqmmmVACUO && (env = getenv("GMX_DFTB_ESP")) != nullptr)
        {
            output_freq_p = atoi(env);
            f_p = fopen("qm_dftb_esp.xvg", "a");
            printf("The MM potential induced on QM atoms will be saved in file qm_dftb_esp.xvg every %d steps.\n", output_freq_p);
        }

        // The same potential, but with the two contributions kept apart:
        //   the MM atoms and the periodic images of the QM charges.
        if (qm->qmmm_variant_get() != eqmmmVACUO && (env = getenv("GMX_DFTB_ESP_SPLIT")) != nullptr
            && atoi(env) > 0)
        {
            output_freq_p_split = atoi(env);
            f_p_split = fopen("qm_dftb_esp_split.xvg", "a");
            printf("The MM and the QM-image contributions to the potential on QM atoms will be saved separately in file qm_dftb_esp_split.xvg every %d steps.\n", output_freq_p_split);
        }

        if ((env = getenv("GMX_DFTB_ENERGY_CORR")) != nullptr && atoi(env) > 0)
        {
            output_freq_energy_corr = atoi(env);
            f_energy_corr = fopen("qm_dftb_energy_corr.xvg", "a");
            printf("The QM/MM energy correction will be saved in file qm_dftb_energy_corr.xvg every %d steps.\n",
                   output_freq_energy_corr);
        }

        if ((env = getenv("GMX_DFTB_QM_COORD")) != nullptr)
        {
            output_freq_x_qm = atoi(env);
            f_x_qm = fopen("qm_dftb_qm.qxyz", "a");
            printf("The QM coordinates (XYZQ) will be saved in file qm_dftb_qm.qxyz every %d steps.\n", output_freq_x_qm);
        }

        if (qm->qmmm_variant_get() != eqmmmVACUO && (env = getenv("GMX_DFTB_MM_COORD")) != nullptr)
        {
            output_freq_x_mm = atoi(env);
            f_x_mm = fopen("qm_dftb_mm.qxyz", "a");
            printf("The MM coordinates (XYZQ) will be saved in file qm_dftb_mm.qxyz every %d steps.\n", output_freq_x_mm);
        }

        if (qm->qmmm_variant_get() != eqmmmVACUO && (env = getenv("GMX_DFTB_MM_COORD_FULL")) != nullptr)
        {
            output_freq_x_mm_full = atoi(env);
            f_x_mm_full = fopen("qm_dftb_mm_full.qxyz", "a");
            printf("The full MM coordinates (XYZQ) will be saved in file qm_dftb_mm_full.qxyz every %d steps.\n", output_freq_x_mm_full);
        }

        // Gradients on the QM atoms and on the MM atoms of the short-range list.
        if (qm->qmmm_variant_get() != eqmmmVACUO && (env = getenv("GMX_DFTB_QMMM_GRAD")) != nullptr
            && atoi(env) > 0)
        {
            output_freq_grad = atoi(env);
            f_grad = fopen("qm_dftb_grad.xvg", "a");
            printf("The gradients on the QM atoms and on the short-range MM atoms will be saved in file qm_dftb_grad.xvg every %d steps.\n", output_freq_grad);
        }

        // Gradients on all of the MM atoms -- only meaningful with PME,
        //   where the long-range contribution is evaluated for the entire MM subsystem.
        if (qm->qmmm_variant_get() == eqmmmPME && (env = getenv("GMX_DFTB_QMMM_GRAD_FULL")) != nullptr
            && atoi(env) > 0)
        {
            output_freq_grad_full = atoi(env);
            f_grad_full = fopen("qm_dftb_grad_full.xvg", "a");
            printf("The gradients on all of the MM atoms will be saved in file qm_dftb_grad_full.xvg every %d steps.\n", output_freq_grad_full);
        }
    }

    for (int i=0; i<n; i++)
    {
        for (int j=0; j<DIM; j++)
        {
            x[3*i+j] = qm->xQM_get(i,j) / BOHR2NM; // to bohr units for DFTB+
        }
    }

    /* calculate the QM/MM electrostatics beforehand with Gromacs!
     * with cut-off treatment, this will be the entire QM/MM
     * with PME, this will only include MM atoms,
     *    and the contribution from QM atoms will be added in every SCC iteration
     */
    qr->calculate_SR_QM_MM(qm->qmmm_variant_get(), pot_sr);
    if (qm->qmmm_variant_get() == eqmmmPME)
    {
     // gmx_pme_init_qmmm(&(qr->pme->pmedata), true, fr->pmedata);
        qr->calculate_LR_QM_MM(cr, nrnb, wcycle, *qr->pmedata, pot_lr);
        for (int i=0; i<n; i++)
        {
            pot[i] = (double) - (pot_sr[i] + pot_lr[i]);
        }
    }
    else
    {
        for (int i=0; i<n; i++)
        {
            pot_lr[i] = 0.;
            pot[i] = (double) - pot_sr[i];
        }
    }
    // save the potential in the QMMM_QMrec structure
    for (int j=0; j<n; j++)
    {
        qm->pot_qmmm_set(j, (double) - pot[j] * HARTREE_TO_EV); // in volt units
    }
 // // DEBUG
 // for (int i=0; i<n; i++)
 //     printf("pot_sr[%d] = %9.5f pot_lr[%d] = %9.5f\n", i+1, pot_sr[i], i+1, pot_lr[i]);

    /* Set up the data structures needed for the PME calculation
	 *   of QM--imageQM electrostatics.
	 * During the iterative SCC calculation, this routine will be called
	 *   directly from DFTB+, and will use those data structures.
	 */
 //  calcQMextPotPME(nullptr, nullptr, true, lPme, fr, cr, wcycle, fr->rcoulomb, fr->ewaldcoeff_q);
    /* This was already done in the initialization procedure! */

    for (int i=0; i<n; i++)
    {
        q[i] = 0.;
    }

    /* DFTB+ calculation itself */
    wallcycle_start(wcycle, ewcQM);
    dftbp_set_coords(qm->dpcalc, x); // unit OK
    dftbp_set_external_potential(qm->dpcalc, pot, potgrad); // unit and sign OK
    dftbp_get_energy(qm->dpcalc, &QMener); // unit OK
    dftbp_get_gross_charges(qm->dpcalc, q);
 // for (int i=0; i<n; i++)
 //     printf("%d %6.3f\n", i+1, q[i]);
    dftbp_get_gradients(qm->dpcalc, grad);
    wallcycle_stop(wcycle, ewcQM);

    /* Save the gradient on the QM atoms */
    for (int i=0; i<n; i++)
    {
        for (int j=0; j<3; j++)
        {
            QMgrad[i][j] = (real) grad[3*i+j]; // negative of force -- sign OK
        }
    }

 // /* Print the QM pure gradient */
 // for (int i=0; i<n; i++)
 // {
 //     printf("GRAD QM %d: %8.2f %8.2f %8.2f\n", i+1,
 //         QMgrad[i][XX] * HARTREE_BOHR2MD, QMgrad[i][YY] * HARTREE_BOHR2MD, QMgrad[i][ZZ] * HARTREE_BOHR2MD);
 // }

    /* Save the QM charges */
    for (int i=0; i<n; i++)
    {
        qm->QMcharges_set(i, (real) q[i]); // sign OK
     // printf("CHECK CHARGE QM[%d] = %6.3f\n", i+1, qm->QMcharges[i]);
    }

    /* Calculate the QM/MM forces
     *   (these are not covered by DTFB+,
     *    because it does not know the position and charges of individual atoms,
     *    and instead, it only obtains the external potentials induced at QM atoms.
     */
    snew(MMgrad, mm.nrMMatoms);
    if (qm->qmmm_variant_get() == eqmmmPME)
    {
        snew(MMgrad_full, mm.nrMMatoms_full);
    }

    rvec *partgrad;
    snew(partgrad, qm->nrQMatoms_get());

    const int    variant = qm->qmmm_variant_get();
    struct gmx_pme_t* const pmeOrNull = (variant == eqmmmPME) ? *qr->pmedata : nullptr;

    /* GMX_QMMM_CORR_STRIDE: whether this step computes the correction of the QM/MM boundary
     * (always with the default stride of 1). Without it, the energy and the forces are those of
     * the QM Hamiltonian alone, W: the DFTB+ gradient and the electrostatic gradient with the
     * rules of the potential, which is the exact gradient of W.
     */
    const bool fullStep = qr->correctionThisStep();
    qr->correctionExtraGradient.clear();

    if (fullStep)
    {
        qr->gradient_QM_MM(cr, nrnb, wcycle, pmeOrNull, variant, partgrad, MMgrad, MMgrad_full);
    }
    else
    {
        qr->gradient_QM_MM(cr, nrnb, wcycle, pmeOrNull, variant, partgrad, MMgrad, MMgrad_full, true);
    }

    /* The gradient of DFTB+ alone, kept for the split of the forces with a stride > 1:
     * the response correction below adds to QMgrad[]. */
    std::vector<gmx::RVec> QMgradDftb;
    if (fullStep && qr->corrStride > 1)
    {
        QMgradDftb.resize(n);
        for (int i = 0; i < n; i++)
        {
            QMgradDftb[i] = gmx::RVec(QMgrad[i][XX], QMgrad[i][YY], QMgrad[i][ZZ]);
        }
    }

    /* The energy of DFTB+ contains the QM--MM electrostatics of the QM Hamiltonian
     * (GMX_QMMM_POT_SCHEME), while the gradient above was built with the rules of
     * GMX_QMMM_GRAD_*. Unless switched off with GMX_QMMM_RESPONSE=off, replace the
     * first by the second, so that the reported energy belongs to the reported forces. The
     * charges of the gradient are the ones update_gradient_charges() has just prepared.
     */

    /* The interaction of the QM charges with their own periodic images.
     * The callback hands DFTB+ the image potential V_img in every SCC iteration, and DFTB+
     *   counts q.V_img in its energy in full. The Ewald energy of a charge distribution with
     *   its own images is 1/2 q.V_img -- the other half would double-count every image pair --
     *   and the image forces that gradient_QM_MM() adds are those of the halved term. The
     *   energy is brought in line with them here. This is independent of the rules of the
     *   potential and of the gradient, and applies even when the two coincide.
     */
    double eImage = 0.;
    if (variant == eqmmmPME)
    {
        for (int i=0; i<n; i++)
        {
            eImage += (double) q[i] * qm->pot_qmqm_get(i) / HARTREE_TO_EV;
        }
        QMener -= 0.5 * eImage;
    }

    if (fullStep)
    {
        std::vector<double> dV;
        const double        eCorr = qr->energy_correction(cr, nrnb, wcycle, pmeOrNull, variant,
                                                   qr->responseCorrection ? &dV : nullptr);
        QMener += eCorr;
        if (f_energy_corr && step % output_freq_energy_corr == 0)
        {
            fprintf(f_energy_corr, "%10d %20.10f %20.10f\n", step,
                    (eCorr - 0.5 * eImage) * HARTREE2KJ * AVOGADRO, QMener * HARTREE2KJ * AVOGADRO);
            fflush(f_energy_corr);
        }

        /* The forces get the response of the charges to the difference of the two potentials,
         * which is the only term of the gradient of the energy above that nothing else covers.
         * Nothing to do when the two sets of rules coincide: dV is then zero to round-off.
         */
        if (qr->responseCorrection && !dV.empty())
        {
            double maxdV = 0.;
            for (double v : dV)
            {
                maxdV = std::max(maxdV, std::fabs(v));
            }
            if (maxdV > 1e-10)
            {
                response_correction(qr, qm, mm, cr, nrnb, wcycle, variant, pot, potgrad, dV, grad,
                                    QMgrad, partgrad, MMgrad, MMgrad_full);
            }
        }
    }

    /* GMX_QMMM_CORR_STRIDE > 1 in a step that computed the correction: split the gradient into
     * that of W (the QM Hamiltonian) and that of the correction C = E - W,
     *   grad C = grad E - [DFTB+ gradient + electrostatic gradient with the rules of the potential].
     * The arrays above hold grad E, which is what the energy and the virial of this step belong
     * to. The integration gets in addition (n - 1) grad C in an impulse step, i.e. grad W +
     * n grad C in all, and -grad C in a step that computed C only for its energy or virial.
     */
    if (fullStep && qr->corrStride > 1)
    {
        const int nMMsr   = mm.nrMMatoms;
        const int nMMfull = mm.nrMMatoms_full;
        rvec *    partW = nullptr, *mmW = nullptr, *mmFullW = nullptr;
        snew(partW, n);
        snew(mmW, std::max(nMMsr, 1));
        if (variant == eqmmmPME)
        {
            snew(mmFullW, std::max(nMMfull, 1));
        }
        // the virial of this step is the one of the full model, prepared above; keep it
        const bool computeVirialSaved = qr->computeVirial;
        qr->computeVirial             = false;
        qr->gradient_QM_MM(cr, nrnb, wcycle, pmeOrNull, variant, partW, mmW, mmFullW, true);
        qr->computeVirial = computeVirialSaved;

        const real weight = qr->correctionImpulseStep() ? real(qr->corrStride - 1) : real(-1);
        const real scale  = weight * HARTREE_BOHR2MD;
        qr->correctionExtraGradient.assign(n + nMMsr + nMMfull, gmx::RVec(0, 0, 0));
        for (int i = 0; i < n; i++)
        {
            for (int d = 0; d < DIM; d++)
            {
                const real gradC = (QMgrad[i][d] + partgrad[i][d]) - (QMgradDftb[i][d] + partW[i][d]);
                qr->correctionExtraGradient[i][d] = scale * gradC;
            }
        }
        for (int k = 0; k < nMMsr; k++)
        {
            for (int d = 0; d < DIM; d++)
            {
                qr->correctionExtraGradient[n + k][d] = scale * (MMgrad[k][d] - mmW[k][d]);
            }
        }
        if (variant == eqmmmPME)
        {
            for (int k = 0; k < nMMfull; k++)
            {
                for (int d = 0; d < DIM; d++)
                {
                    qr->correctionExtraGradient[n + nMMsr + k][d] =
                            scale * (MMgrad_full[k][d] - mmFullW[k][d]);
                }
            }
        }
        sfree(partW);
        sfree(mmW);
        if (mmFullW != nullptr)
        {
            sfree(mmFullW);
        }
    }

    /* Optionally, write out the gradients while they are still separated.
     * At this point, and in atomic units (hartree/bohr):
     *   QMgrad[]   is the gradient obtained from DFTB+, i.e. the QM subsystem itself;
     *   partgrad[] is the electrostatic gradient due to the environment --
     *     with PME, this includes the periodic images of the QM charges;
     *   MMgrad[]   is the electrostatic gradient on the MM atoms of the short-range list.
     * The sum of the first two is the total gradient on the QM atom, which the loop
     *   below accumulates in QMgrad[].
     */
    if (f_grad && step % output_freq_grad == 0)
    {
        fprintf(f_grad, "\nQM gradients: DFTB+, electrostatic, total (hartree/bohr) step %d\n", step);
        for (int i=0; i<n; i++)
        {
            fprintf(f_grad, "QM %5d %12.7f%12.7f%12.7f %12.7f%12.7f%12.7f %12.7f%12.7f%12.7f\n", i+1,
                QMgrad[i][XX], QMgrad[i][YY], QMgrad[i][ZZ],
                partgrad[i][XX], partgrad[i][YY], partgrad[i][ZZ],
                QMgrad[i][XX] + partgrad[i][XX],
                QMgrad[i][YY] + partgrad[i][YY],
                QMgrad[i][ZZ] + partgrad[i][ZZ]);
        }
        fprintf(f_grad, "MM gradients on the short-range list (hartree/bohr) step %d\n", step);
        for (int i=0; i<mm.nrMMatoms; i++)
        {
            fprintf(f_grad, "MM %5d %8d %12.7f%12.7f%12.7f\n", i+1, mm.indexMM[i] + 1,
                MMgrad[i][XX], MMgrad[i][YY], MMgrad[i][ZZ]);
        }
    }

    if (f_grad_full && step % output_freq_grad_full == 0)
    {
        fprintf(f_grad_full, "\nMM gradients on all MM atoms (hartree/bohr) step %d\n", step);
        for (int i=0; i<mm.nrMMatoms_full; i++)
        {
            fprintf(f_grad_full, "%8d %12.7f%12.7f%12.7f\n", mm.indexMM_full[i] + 1,
                MMgrad_full[i][XX], MMgrad_full[i][YY], MMgrad_full[i][ZZ]);
        }
    }

    for (int i=0; i<n; i++)
    {
        rvec_inc(QMgrad[i], partgrad[i]); // sign OK
     // printf("GRAD QM FULL %d: %8.2f %8.2f %8.2f\n", i+1,
     //     QMgrad[i][XX] * HARTREE_BOHR2MD, QMgrad[i][YY] * HARTREE_BOHR2MD, QMgrad[i][ZZ] * HARTREE_BOHR2MD);
    }
    sfree(partgrad);

    /* Put the QMMM forces in the force array and to the fshift.
     * Convert to MD units.
     */
    for (int i = 0; i < qm->nrQMatoms_get(); i++)
    {
        for (int j = 0; j < DIM; j++)
        {
            f[i][j]      = HARTREE_BOHR2MD*QMgrad[i][j];
         // fshift[i][j] = HARTREE_BOHR2MD*QMgrad[i][j];
        }
    }
    for (int i = 0; i < mm.nrMMatoms; i++)
    {
        for (int j = 0; j < DIM; j++)
        {
            f[i+qm->nrQMatoms_get()][j]      = HARTREE_BOHR2MD*MMgrad[i][j];
         // fshift[i+qm.nrQMatoms_get()][j] = HARTREE_BOHR2MD*MMgrad[i][j];
        }
    }
    if (qm->qmmm_variant_get() == eqmmmPME)
    {
        for (int i = 0; i < mm.nrMMatoms_full; i++)
        {
            for (int j = 0; j < DIM; j++)
            {
                f[i+qm->nrQMatoms_get()+mm.nrMMatoms][j]      = HARTREE_BOHR2MD*MMgrad_full[i][j];
             // fshift[i+qm.nrQMatoms_get()+mm.nrMMatoms][j] = HARTREE_BOHR2MD*MMgrad_full[i][j];
            }
        }
    }

    if (f_q && step % output_freq_q == 0)
    {
        fprintf(f_q, "%8d", step);
        for (int i=0; i<n; i++)
        {
            fprintf(f_q, " %8.5f", qm->QMcharges_get(i));
        }
        fprintf(f_q, "\n");
    }

    if (f_p && step % output_freq_p == 0)
    {
        fprintf(f_p, "%8d", step);
        for (int i=0; i<n; i++)
        {
            fprintf(f_p, " %8.5f", qm->pot_qmmm_get(i) + qm->pot_qmqm_get(i));
         // if (qm.qmmm_variant == eqmmmPME)
         // {
         //     fprintf(f_p, " %8.5f %8.5f %8.5f", qm.pot_qmmm[i], qm.pot_qmqm[i], qm.pot_qmmm[i] + qm.pot_qmqm[i]);
         // }
         // else
         // {
         //     fprintf(f_p, " %8.5f", qm.pot_qmmm[i]);
         // }
        }
        fprintf(f_p, "\n");
    }

    /* The same potential as above, with the two contributions written out separately:
     *   the one induced by the MM atoms, and the one induced by the periodic images
     *   of the QM charges (identically zero unless PME is used).
     */
    if (f_p_split && step % output_freq_p_split == 0)
    {
        fprintf(f_p_split, "%8d", step);
        for (int i=0; i<n; i++)
        {
            fprintf(f_p_split, " %8.5f %8.5f %8.5f",
                qm->pot_qmmm_get(i), qm->pot_qmqm_get(i),
                qm->pot_qmmm_get(i) + qm->pot_qmqm_get(i));
        }
        fprintf(f_p_split, "\n");
    }

    if (f_x_qm && step % output_freq_x_qm == 0)
    {
        const char periodic_system[37][3]={"XX",
            "h",                               "he",
            "li","be","b", "c", "n", "o", "f", "ne",
            "na","mg","al","si","p", "s", "cl","ar",
            "k", "ca","sc","ti","v", "cr","mn","fe","co",
            "ni","cu","zn","ga","ge","as","se","br","kr"};
        fprintf(f_x_qm, "\nQM coordinates and charges step %d\n", step);
        for (int i=0; i<n; i++) {
            fprintf(f_x_qm, "%-2s %10.5f%10.5f%10.5f %10.7f\n",
                periodic_system[qm->atomicnumberQM_get(i)],
                qm->xQM_get(i, 0) * 10., qm->xQM_get(i, 1) * 10., qm->xQM_get(i, 2) * 10.,
                qm->QMcharges_get(i));
        }
    }

    if (f_x_mm && step % output_freq_x_mm == 0)
    {
        fprintf(f_x_mm, "\nMM coordinates and charges step %d\n", step);
        for (int i=0; i<mm.nrMMatoms; i++) {
            fprintf(f_x_mm, "%10.7f%10.5f%10.5f%10.5f\n",
                mm.MMcharges[i], // CHECK -- HOW TO DO IT WITH PME / WITH CUT-OFF?
                mm.xMM[i][0] * 10., mm.xMM[i][1] * 10., mm.xMM[i][2] * 10.);
        }
    }

    if (f_x_mm_full && step % output_freq_x_mm_full == 0)
    {
        fprintf(f_x_mm_full, "\nbox step %d : %10.5f%10.5f%10.5f\n", step, qm->box_xx_get(), qm->box_yy_get(), qm->box_zz_get());
        fprintf(f_x_mm_full, "\nfull MM coordinates and charges step %d\n", step);
        for (int i=0; i<mm.nrMMatoms_full; i++) {
            fprintf(f_x_mm_full, "%10.7f%10.5f%10.5f%10.5f\n",
                mm.MMcharges_full[i], // CHECK -- HOW TO DO IT WITH PME / WITH CUT-OFF?
                mm.xMM_full[i][0] * 10., mm.xMM_full[i][1] * 10., mm.xMM_full[i][2] * 10.);
        }
    }

    sfree(QMgrad);
    sfree(MMgrad);
    if (qm->qmmm_variant_get() == eqmmmPME)
    {
        sfree(MMgrad_full);
    }

    sfree(x);
    sfree(grad);
    sfree(pot);
    sfree(potgrad);
    sfree(q);
    sfree(pot_sr);
    sfree(pot_lr);

    step++;

    return (real) QMener * HARTREE2KJ * AVOGADRO;
} /* call_dftbplus */

/* end of dftbplus sub routines */

#endif

#pragma GCC diagnostic pop

