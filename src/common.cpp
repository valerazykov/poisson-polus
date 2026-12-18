#include "common.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace poisson {
namespace {
struct Point { double x, y; };

// Sutherland-Hodgman clipping against a*x+b*y+c >= 0.
int clip(const Point* input, int count, Point* output, double a, double b, double c) {
    if (!count) return 0;
    int out = 0;
    Point previous = input[count - 1];
    double dp = a * previous.x + b * previous.y + c;
    for (int k = 0; k < count; ++k) {
        const Point current = input[k];
        const double dc = a * current.x + b * current.y + c;
        if ((dp >= 0.0) != (dc >= 0.0)) {
            const double t = dp / (dp - dc);
            output[out++] = {previous.x + t * (current.x - previous.x),
                             previous.y + t * (current.y - previous.y)};
        }
        if (dc >= 0.0) output[out++] = current;
        previous = current;
        dp = dc;
    }
    return out;
}

void write_double_le(std::ofstream& f, double value) {
    static_assert(sizeof(double) == 8, "The output format requires 64-bit doubles");
    unsigned char bytes[8];
    std::memcpy(bytes, &value, 8);
    const std::uint16_t test = 1;
    if (*reinterpret_cast<const unsigned char*>(&test) != 1)
        std::reverse(bytes, bytes + 8);
    f.write(reinterpret_cast<const char*>(bytes), 8);
}
}

double wall_time() {
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

void validate_settings(Settings& s) {
    const long long unknowns = static_cast<long long>(s.m-1)*(s.n-1);
    if (s.m < 4 || s.n < 4 || unknowns > 500000000)
        throw std::runtime_error("Require M,N >= 4 and at most 500 million unknowns");
    if (s.fixed_iterations) {
        if (s.max_iterations || s.fixed_iterations > unknowns)
            throw std::runtime_error("Use --fixed-iters alone with K <= number of unknowns");
        s.max_iterations = s.fixed_iterations;
    }
}

bool successful(const Settings& s, const Result& r, double residual) {
    if (!std::isfinite(residual) || !std::isfinite(r.energy) ||
        !std::isfinite(r.step_norm)) return false;
    if (s.fixed_iterations) return r.iterations == s.fixed_iterations;
    return r.converged && residual <= 1.01*s.relative_residual;
}

void write_timing(std::ostream& out, const double* timing) {
    static const char* names[] = {
        "assembly", "init", "matvec", "update", "rollback", "exact", "direction",
        "pack", "unpack", "halo", "reduce", "h2d", "d2h", "gpu_reduce", "gpu_setup",
        "gpu_finish", "diagnose", "diag_comm", "allocate", "release",
        "cut_cells", "assemble_bulk", "apply_cuts", "halo_h2d", "halo_d2h"
    };
    static_assert(sizeof(names)/sizeof(*names) == PHASES, "Incomplete timing labels");
    out << '{';
    for (int i=0; i<PHASES; ++i) {
        if (i) out << ',';
        out << '"' << names[i] << "\":" << timing[i];
    }
    out << '}';
}

void Measurement::release_vectors() {
    std::vector<double>().swap(result.correction);
    std::vector<History>().swap(result.history);
}

void Measurement::print(const char* version, const Settings& s, int processes,
                        const int* dims, const std::string& devices) const {
    const Result& r = result;
    const bool converged = r.converged && std::isfinite(residual) && residual <= 1.01*s.relative_residual;
    std::cout << std::setprecision(17)
              << "{\"implementation\":\"" << version << "\",\"m\":" << s.m
              << ",\"n\":" << s.n << ",\"threads\":" << r.threads;
    if (processes)
        std::cout << ",\"processes\":" << processes << ",\"proc_grid\":[" << dims[0] << ',' << dims[1] << ']';
    if (!devices.empty()) std::cout << ",\"gpus\":" << devices;
    std::cout << ",\"iterations\":" << r.iterations << ",\"fixed_iterations\":" << s.fixed_iterations
              << ",\"converged\":" << (converged ? "true" : "false")
              << ",\"tol\":" << s.tolerance << ",\"rtol\":" << s.relative_residual
              << ",\"epsilon\":" << epsilon << ",\"setup_seconds\":" << setup
              << ",\"solve_seconds\":" << r.seconds << ",\"total_seconds\":" << total
              << ",\"io_seconds\":" << io << ",\"mpi_init_seconds\":" << mpi_init
              << ",\"mpi_finalize_seconds\":" << mpi_finalize
              << ",\"step_norm\":" << r.step_norm << ",\"true_relative_residual\":" << residual
              << ",\"energy\":" << r.energy << ",\"restarts\":" << r.restarts
              << ",\"energy_increases\":" << r.energy_increases << ",\"triangle_area\":" << triangle_area
              << ",\"u_min\":" << minimum << ",\"u_max\":" << maximum << ",\"u_norm_D\":" << norm
              << ",\"timing\":";
    write_timing(std::cout,r.timing);
    std::cout << "}\n";
}

bool inside_triangle(double x, double y) {
    // Include boundary nodes despite the rounding of grid coordinates.
    const double tolerance = 64.0 * std::numeric_limits<double>::epsilon()
                           * (1.0 + 3.0 * std::abs(x) + 2.0 * std::abs(y));
    return y >= -tolerance && 3.0*x-y+3.0 >= -tolerance && 6.0-3.0*x-2.0*y >= -tolerance;
}

double cell_fraction(double x, double y, double hx, double hy) {
    // Work in local coordinates of the unit cell. This avoids cancellation
    // in the polygon area formula on fine grids.
    Point a[12] = {{-0.5,-0.5}, {0.5,-0.5}, {0.5,0.5}, {-0.5,0.5}};
    Point b[12];
    int count = clip(a, 4, b, 0.0, hy, y);
    count = clip(b, count, a, 3.0 * hx, -hy, 3.0 * x - y + 3.0);
    count = clip(a, count, b, -3.0 * hx, -2.0 * hy, 6.0 - 3.0 * x - 2.0 * y);
    double twice_area = 0.0;
    for (int k = 0; k < count; ++k) {
        const Point& p = b[k];
        const Point& q = b[(k + 1) % count];
        twice_area += p.x * q.y - p.y * q.x;
    }
    return std::max(0.0, std::min(1.0, 0.5 * std::abs(twice_area)));
}

Grid::Grid(int m_, int n_) : m(m_), n(n_), stride(n + 1),
    size(static_cast<std::size_t>(m + 1) * (n + 1)),
    hx((xmax - xmin) / m), hy((ymax - ymin) / n), area(hx * hy),
    epsilon(std::pow(std::max(hx, hy), 2)), cx(1.0 / (hx * hx)), cy(1.0 / (hy * hy)),
    fraction(size, 0.0), diagonal(size, 0.0), rhs(size, 0.0) {
    const double penalty = 1.0 / (epsilon * epsilon);
    // Exact eigenvalue of the difference Laplacian on sin(x+y), not the
    // continuous eigenvalue 2. Thus the change w=sin(x+y)+s is algebraic.
    const double lambda = 4.0 * cx * std::pow(std::sin(0.5 * hx), 2)
                        + 4.0 * cy * std::pow(std::sin(0.5 * hy), 2);
    const double start = wall_time();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = 1; i < m; ++i) {
        for (int j = 1; j < n; ++j) {
            const std::size_t k = index(i, j);
            fraction[k] = cell_fraction(x(i), y(j), hx, hy);
            diagonal[k] = 2.0 * cx + 2.0 * cy + (1.0 - fraction[k]) * penalty;
            rhs[k] = fraction[k] - lambda * std::sin(x(i) + y(j));
        }
    }
    assembly_seconds = wall_time() - start;
}

void write_solution(const std::string& path, const Grid& g, const Result& r) {
    std::ofstream f(path.c_str(), std::ios::binary);
    if (!f) throw std::runtime_error("Cannot write solution: " + path);
    // Two ASCII header lines followed by (m+1)*(n+1) little-endian float64.
    f << "SCMP1\n" << g.m << ' ' << g.n << '\n';
    for (int i = 0; i <= g.m; ++i)
        for (int j = 0; j <= g.n; ++j)
            write_double_le(f, std::sin(g.x(i) + g.y(j)) + r.correction[g.index(i, j)]);
    if (!f) throw std::runtime_error("Incomplete solution write: " + path);
}

void write_system(const std::string& path, const Grid& g) {
    std::ofstream f(path.c_str());
    if (!f) throw std::runtime_error("Cannot write system: " + path);
    f << "i,j,x,y,fraction,diagonal,rhs\n" << std::setprecision(17);
    for (int i = 1; i < g.m; ++i)
        for (int j = 1; j < g.n; ++j) {
            const std::size_t k = g.index(i,j);
            f << i << ',' << j << ',' << g.x(i) << ',' << g.y(j) << ','
              << g.fraction[k] << ',' << g.diagonal[k] << ',' << g.rhs[k] << '\n';
        }
    if (!f) throw std::runtime_error("Incomplete system write: " + path);
}

void write_history(const std::string& path, const Result& r) {
    std::ofstream f(path.c_str());
    if (!f) throw std::runtime_error("Cannot write history: " + path);
    f << "iteration,step_norm,relative_residual,energy,restart\n" << std::setprecision(17);
    for (std::size_t k = 0; k < r.history.size(); ++k) {
        const History& h = r.history[k];
        f << h.iteration << ',' << h.step_norm << ',' << h.relative_residual << ','
          << h.energy << ',' << h.restart << '\n';
    }
    if (!f) throw std::runtime_error("Incomplete history write: " + path);
}
} // namespace poisson
