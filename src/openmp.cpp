#include "common.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <omp.h>

namespace poisson {
const char* implementation() { return "openmp"; }

Result solve(const Grid& g, const Settings& settings) {
    Result out;
    const double alloc_start = omp_get_wtime();
    out.correction.assign(g.size, 0.0);
    std::vector<double> r(g.size,0.0), z(g.size,0.0), p(g.size,0.0), ap(g.size,0.0);
    double* x = out.correction.data();
    const int unknowns = (g.m-1)*(g.n-1);
    const int limit = settings.max_iterations ? std::min(settings.max_iterations,unknowns) : unknowns;
    if (!settings.history.empty()) out.history.reserve(std::min(limit,4096));
    omp_set_dynamic(0);
    if (settings.threads) omp_set_num_threads(settings.threads);
    double rho=0.0, b2=0.0, energy=0.0, pap=0.0, alpha=0.0, beta=0.0;
    double next_rho=0.0, r2=0.0, step2=0.0, next_energy=0.0;
    bool done=false, increased=false, candidate=false, restart=false;
    const double start = omp_get_wtime();
    out.timing[ALLOCATE] = start - alloc_start;

    // One team for the whole solve. Every work-sharing loop and single has
    // its default barrier: dependent stages must not overlap.
    // firstprivate also supports OpenMP 3.1 (GCC 4.8), where an immutable
    // scalar cannot be listed explicitly in shared.
#pragma omp parallel default(none) firstprivate(limit) shared(g,settings,out,r,z,p,ap,x,rho,b2,energy,pap,alpha,beta,next_rho,r2,step2,next_energy,done,increased,candidate,restart)
    {
        // Use the same thread for both timestamps. The implicit barrier at
        // the end of each work-sharing loop is part of the measured time.
        const bool timer = omp_get_thread_num() == 0;
        double stamp=0.0;
#pragma omp single
        { out.threads = omp_get_num_threads(); }
        if (timer) stamp=omp_get_wtime();
#pragma omp for schedule(static) reduction(+:rho,b2)
        for (int i=1; i<g.m; ++i)
            for (int j=1; j<g.n; ++j) {
                const std::size_t k=g.index(i,j);
                r[k]=g.rhs[k]; z[k]=r[k]/g.diagonal[k]; p[k]=z[k];
                rho+=r[k]*z[k]; b2+=r[k]*r[k];
            }
        if (timer) out.timing[INIT]=omp_get_wtime()-stamp;
#pragma omp single
        {
            done = b2 == 0.0;
            out.converged = done;
            if (!settings.history.empty()) out.history.push_back({0,0.0,b2 ? 1.0 : 0.0,0.0,false});
        }
        for (int iteration=1; iteration<=limit; ++iteration) {
            if (done) break; // Same decision in every thread after a barrier.
#pragma omp single
            { pap=0.0; next_rho=0.0; r2=0.0; step2=0.0; next_energy=0.0; restart=false; }
            if (timer) stamp=omp_get_wtime();
#pragma omp for schedule(static) reduction(+:pap)
            for (int i=1; i<g.m; ++i)
                for (int j=1; j<g.n; ++j) {
                    const std::size_t k=g.index(i,j);
                    ap[k]=apply_at(g,p.data(),k); pap+=p[k]*ap[k];
                }
            if (timer) out.timing[MATVEC]+=omp_get_wtime()-stamp;
#pragma omp single
            {
                done = !(pap > 0.0) || !(rho > 0.0) || !std::isfinite(pap);
                if (!done) alpha=rho/pap;
            }
            if (done) break;
            if (timer) stamp=omp_get_wtime();
#pragma omp for schedule(static) reduction(+:next_rho,r2,step2,next_energy)
            for (int i=1; i<g.m; ++i)
                for (int j=1; j<g.n; ++j) {
                    const std::size_t k=g.index(i,j);
                    const double dx=alpha*p[k];
                    x[k]+=dx; r[k]-=alpha*ap[k]; z[k]=r[k]/g.diagonal[k];
                    next_rho+=r[k]*z[k]; r2+=r[k]*r[k]; step2+=dx*dx;
                    next_energy-=0.5*(g.rhs[k]+r[k])*x[k];
                }
            if (timer) out.timing[UPDATE]+=omp_get_wtime()-stamp;
#pragma omp single
            {
                next_energy*=g.area;
                out.iterations=iteration;
                out.step_norm=std::sqrt(g.area*step2);
                increased=next_energy > energy + 1000.0*std::numeric_limits<double>::epsilon()
                                                        *std::max(1.0,std::abs(energy));
                candidate=out.step_norm < settings.tolerance && std::sqrt(r2/b2)<=settings.relative_residual;
            }
            if (increased || candidate) {
                if (increased) {
#pragma omp single
                    { ++out.energy_increases; }
                    if (timer) stamp=omp_get_wtime();
#pragma omp for schedule(static)
                    for (int i=1; i<g.m; ++i)
                        for (int j=1; j<g.n; ++j) {
                            const std::size_t k=g.index(i,j);
                            x[k]-=alpha*p[k];
                        }
                    if (timer) out.timing[ROLLBACK]+=omp_get_wtime()-stamp;
                }
#pragma omp single
                { next_rho=0.0; r2=0.0; next_energy=0.0; }
                if (timer) stamp=omp_get_wtime();
#pragma omp for schedule(static) reduction(+:next_rho,r2,next_energy)
                for (int i=1; i<g.m; ++i)
                    for (int j=1; j<g.n; ++j) {
                        const std::size_t k=g.index(i,j);
                        r[k]=g.rhs[k]-apply_at(g,x,k); z[k]=r[k]/g.diagonal[k];
                        next_rho+=r[k]*z[k]; r2+=r[k]*r[k];
                        next_energy-=0.5*(g.rhs[k]+r[k])*x[k];
                    }
                if (timer) out.timing[EXACT]+=omp_get_wtime()-stamp;
#pragma omp single
                {
                    next_energy*=g.area;
                    out.converged=!increased && std::sqrt(r2/b2)<=settings.relative_residual;
                    restart=!out.converged;
                    if (restart) ++out.restarts;
                }
            }
#pragma omp single
            {
                out.relative_residual=std::sqrt(r2/b2);
                energy=next_energy;
                if (!settings.history.empty())
                    out.history.push_back({iteration,out.step_norm,out.relative_residual,energy,restart});
                done=out.converged;
                beta=restart ? 0.0 : next_rho/rho;
                rho=next_rho;
            }
            if (done) break;
            if (timer) stamp=omp_get_wtime();
#pragma omp for schedule(static)
            for (int i=1; i<g.m; ++i)
                for (int j=1; j<g.n; ++j) {
                    const std::size_t k=g.index(i,j);
                    p[k]=z[k]+beta*p[k];
                }
            if (timer) out.timing[DIRECTION]+=omp_get_wtime()-stamp;
        }
    }
    out.energy=energy;
    out.seconds=omp_get_wtime()-start;
    const double release_start=omp_get_wtime();
    std::vector<double>().swap(r);
    std::vector<double>().swap(z);
    std::vector<double>().swap(p);
    std::vector<double>().swap(ap);
    out.timing[RELEASE]=omp_get_wtime()-release_start;
    return out;
}
} // namespace poisson
