#ifndef SUPERCOMP_COMMON_HPP
#define SUPERCOMP_COMMON_HPP

#include <cstddef>
#include <iosfwd>
#include <string>
#include <vector>

namespace poisson {

// The closed triangle is strictly inside this fixed rectangle.
const double xmin = -2.0, xmax = 3.0, ymin = -1.0, ymax = 4.0;

struct Settings {
    int m = 80, n = 80, threads = 0, max_iterations = 0;
    int fixed_iterations = 0;
    double tolerance = 1e-10, relative_residual = 1e-8;
    std::string output, history, system;
};

// Local wall-clock times in seconds. MPI combines each phase with MPI_MAX.
enum Phase { ASSEMBLY, INIT, MATVEC, UPDATE, ROLLBACK, EXACT, DIRECTION,
             PACK, UNPACK, HALO, REDUCE, H2D, D2H, GPU_REDUCE, GPU_SETUP,
             GPU_FINISH, DIAGNOSE, DIAG_COMM, ALLOCATE, RELEASE,
             CUT_CELLS, ASSEMBLE_BULK, APPLY_CUTS, HALO_H2D, HALO_D2H, PHASES };

struct Grid {
    int m, n, stride;
    std::size_t size;
    double hx, hy, area, epsilon, cx, cy;
    double assembly_seconds = 0.0;
    std::vector<double> fraction, diagonal, rhs;
    Grid(int m_, int n_);
    std::size_t index(int i, int j) const {
        return static_cast<std::size_t>(i) * stride + j;
    }
    double x(int i) const { return xmin + i * hx; }
    double y(int j) const { return ymin + j * hy; }
};

// Fraction of the node-centred rectangle lying inside the triangle.
double cell_fraction(double x, double y, double hx, double hy);
bool inside_triangle(double x, double y);

inline double apply_at(const Grid& g, const double* v, std::size_t k) {
    return g.diagonal[k] * v[k]
         - g.cx * (v[k - g.stride] + v[k + g.stride])
         - g.cy * (v[k - 1] + v[k + 1]);
}

struct History {
    int iteration;
    double step_norm, relative_residual, energy;
    bool restart;
};

struct Result {
    std::vector<double> correction;
    std::vector<History> history;
    int iterations = 0, threads = 1, restarts = 0, energy_increases = 0;
    bool converged = false;
    double step_norm = 0.0, relative_residual = 0.0, energy = 0.0, seconds = 0.0;
    double timing[PHASES] = {};
};

// The ordinary stopping criterion and a fixed-work benchmark have different
// success conditions. In both modes we report the actual convergence flag.
void validate_settings(Settings& s);
bool successful(const Settings& s, const Result& r, double residual);
void write_timing(std::ostream& out, const double* timing);

struct Measurement {
    Result result;
    double epsilon = 0, residual = 0, triangle_area = 0, minimum = 0, maximum = 0, norm = 0;
    double setup = 0, io = 0, mpi_init = 0, mpi_finalize = 0, total = 0;
    void release_vectors();
    void print(const char* version, const Settings& s, int processes=0,
               const int* dims=nullptr, const std::string& devices="") const;
};

Result solve(const Grid& g, const Settings& settings);
const char* implementation();
double wall_time();
void write_solution(const std::string& path, const Grid& g, const Result& result);
void write_system(const std::string& path, const Grid& g);
void write_history(const std::string& path, const Result& result);

} // namespace poisson
#endif
