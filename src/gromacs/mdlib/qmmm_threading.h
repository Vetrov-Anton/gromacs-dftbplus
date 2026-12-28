#ifndef GMX_MDLIB_QMMM_THREADING_H
#define GMX_MDLIB_QMMM_THREADING_H

#include <algorithm>

#include "gromacs/mdlib/gmx_omp_nthreads.h"

namespace qmmm
{
// Respect mdrun -ntomp and avoid creating a team for small lists.
inline int threadCount(int items, int threshold = 128)
{
    return items >= threshold ? std::max(1, gmx_omp_nthreads_get(emntDefault)) : 1;
}
} // namespace qmmm

#endif
