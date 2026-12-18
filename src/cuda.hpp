#ifndef SUPERCOMP_CUDA_HPP
#define SUPERCOMP_CUDA_HPP

#include "mpi.hpp"

namespace poisson {
namespace distributed {

// Only the geometry of g is required. The field is copied to the host on request.
Result solve_cuda(Grid& g, const Settings& s, Diagnostics& d, std::string& gpu_json);

} // namespace distributed
} // namespace poisson
#endif
