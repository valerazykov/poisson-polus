#include "common.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace poisson {
const char* implementation() { return "sequential"; }

Result solve(const Grid& g, const Settings& settings) {
    Result out;
    double stamp = wall_time();
    out.correction.assign(g.size, 0.0);
    std::vector<double> r(g.size, 0.0), z(g.size, 0.0), p(g.size, 0.0), ap(g.size, 0.0);
    double* x = out.correction.data();
    const int unknowns = (g.m-1)*(g.n-1);
    const int limit = settings.max_iterations ? std::min(settings.max_iterations,unknowns) : unknowns;
    if (!settings.history.empty()) out.history.reserve(std::min(limit,4096));
    const double start = wall_time();
    out.timing[ALLOCATE] = start - stamp;
    double rho = 0.0, b2 = 0.0, energy = 0.0;
    for (int i = 1; i < g.m; ++i)
        for (int j = 1; j < g.n; ++j) {
            const std::size_t k = g.index(i,j);
            r[k] = g.rhs[k];
            z[k] = r[k] / g.diagonal[k];
            p[k] = z[k];
            rho += r[k] * z[k];
            b2 += r[k] * r[k];
        }
    out.timing[INIT] = wall_time() - start;
    if (b2 == 0.0) out.converged = true;
    if (!settings.history.empty()) out.history.push_back({0,0.0,b2 ? 1.0 : 0.0,0.0,false});

    for (int iteration = 1; iteration <= limit && !out.converged; ++iteration) {
        double pap = 0.0;
        stamp = wall_time();
        for (int i = 1; i < g.m; ++i)
            for (int j = 1; j < g.n; ++j) {
                const std::size_t k = g.index(i,j);
                ap[k] = apply_at(g, p.data(), k);
                pap += p[k] * ap[k];
            }
        out.timing[MATVEC] += wall_time() - stamp;
        if (!(pap > 0.0) || !(rho > 0.0) || !std::isfinite(pap)) break;
        const double alpha = rho / pap;
        double next_rho = 0.0, r2 = 0.0, step2 = 0.0, next_energy = 0.0;
        stamp = wall_time();
        for (int i = 1; i < g.m; ++i)
            for (int j = 1; j < g.n; ++j) {
                const std::size_t k = g.index(i,j);
                const double dx = alpha * p[k];
                x[k] += dx;
                r[k] -= alpha * ap[k];
                z[k] = r[k] / g.diagonal[k];
                next_rho += r[k] * z[k];
                r2 += r[k] * r[k];
                step2 += dx * dx;
                next_energy -= 0.5 * (g.rhs[k] + r[k]) * x[k];
            }
        out.timing[UPDATE] += wall_time() - stamp;
        next_energy *= g.area;
        out.iterations = iteration;
        out.step_norm = std::sqrt(g.area * step2);
        const bool increased = next_energy > energy + 1000.0 * std::numeric_limits<double>::epsilon()
                                                        * std::max(1.0, std::abs(energy));
        const bool candidate = out.step_norm < settings.tolerance && std::sqrt(r2 / b2) <= settings.relative_residual;
        bool restart = false;
        if (increased || candidate) {
            if (increased) {
                ++out.energy_increases;
                // Return to the previous iterate before restarting PCG.
                stamp = wall_time();
                for (int i = 1; i < g.m; ++i)
                    for (int j = 1; j < g.n; ++j) {
                        const std::size_t k = g.index(i,j);
                        x[k] -= alpha * p[k];
                    }
                out.timing[ROLLBACK] += wall_time() - stamp;
            }
            next_rho = r2 = next_energy = 0.0;
            stamp = wall_time();
            for (int i = 1; i < g.m; ++i)
                for (int j = 1; j < g.n; ++j) {
                    const std::size_t k = g.index(i,j);
                    r[k] = g.rhs[k] - apply_at(g,x,k);
                    z[k] = r[k] / g.diagonal[k];
                    next_rho += r[k] * z[k];
                    r2 += r[k] * r[k];
                    next_energy -= 0.5 * (g.rhs[k] + r[k]) * x[k];
                }
            out.timing[EXACT] += wall_time() - stamp;
            next_energy *= g.area;
            out.converged = !increased && std::sqrt(r2 / b2) <= settings.relative_residual;
            restart = !out.converged;
            if (restart) ++out.restarts;
        }
        out.relative_residual = std::sqrt(r2 / b2);
        energy = next_energy;
        if (!settings.history.empty())
            out.history.push_back({iteration,out.step_norm,out.relative_residual,energy,restart});
        if (out.converged) break;
        const double beta = restart ? 0.0 : next_rho / rho;
        stamp = wall_time();
        for (int i = 1; i < g.m; ++i)
            for (int j = 1; j < g.n; ++j) {
                const std::size_t k = g.index(i,j);
                p[k] = z[k] + beta * p[k];
            }
        out.timing[DIRECTION] += wall_time() - stamp;
        rho = next_rho;
    }
    out.energy = energy;
    out.seconds = wall_time() - start;
    stamp = wall_time();
    std::vector<double>().swap(r);
    std::vector<double>().swap(z);
    std::vector<double>().swap(p);
    std::vector<double>().swap(ap);
    out.timing[RELEASE] = wall_time() - stamp;
    return out;
}
} // namespace poisson
