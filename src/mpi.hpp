#ifndef SUPERCOMP_MPI_HPP
#define SUPERCOMP_MPI_HPP

#include "common.hpp"
#include <mpi.h>
#include <vector>

namespace poisson {
namespace distributed {

// Geometric domains share their boundary nodes. Each interior unknown has
// exactly one owner; the extra layer in each local vector holds neighbours.
struct Grid {
    int m, n, rank, processes, dims[2], coords[2];
    int begin[2], end[2], owned_begin[2], owned_end[2];
    int nx, ny, stride, left, right, down, up;
    std::size_t size;
    double hx, hy, area, epsilon, cx, cy;
    double assembly_seconds = 0.0, allocation_seconds = 0.0;
    MPI_Comm comm;
    std::vector<double> diagonal, rhs;
    std::vector<double> send_low, send_high, recv_low, recv_high;

    Grid(int m_, int n_, int px, int py, bool allocate = true);
    ~Grid();
    Grid(const Grid&) = delete;
    Grid& operator=(const Grid&) = delete;
    std::size_t index(int i, int j) const {
        return static_cast<std::size_t>(i)*stride+j;
    }
    double x(int i) const { return xmin+(owned_begin[0]+i-1)*hx; }
    double y(int j) const { return ymin+(owned_begin[1]+j-1)*hy; }
    void exchange(std::vector<double>& v, double* timing = nullptr);
    double apply(const std::vector<double>& v, std::size_t k) const {
        return diagonal[k]*v[k]-cx*(v[k-stride]+v[k+stride])
                                -cy*(v[k-1]+v[k+1]);
    }
};

struct Diagnostics {
    double residual, triangle_area, norm, minimum, maximum;
};

Result solve(Grid& g, const Settings& s);
Diagnostics diagnose(Grid& g, Result& r);
void write_field(const std::string& path, const Grid& g, const Result& r);
void write_metadata(const std::string& path, const Grid& g);

} // namespace distributed
} // namespace poisson
#endif
