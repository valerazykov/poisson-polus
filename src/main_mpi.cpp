#include "mpi.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
int integer(const std::string& value) {
    std::size_t used=0;
    const long v=std::stol(value,&used);
    if (used!=value.size() || v<0 || v>1000000) throw std::runtime_error("Invalid integer: "+value);
    return static_cast<int>(v);
}
double positive(const std::string& value) {
    std::size_t used=0;
    const double v=std::stod(value,&used);
    if (used!=value.size() || !std::isfinite(v) || v<=0.0) throw std::runtime_error("Invalid positive number: "+value);
    return v;
}

int run(int argc, char** argv) {
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    poisson::Settings s;
    int px=0, py=0;
    bool decomposition_only=false;
    std::string metadata;
    for (int k=1; k<argc; ++k) {
        const std::string key=argv[k];
        if (key=="--help") {
            if (rank==0) std::cout << "Usage: poisson_mpi [--m M --n N] [--px PX --py PY]\n"
                "  [--tol 1e-10 --rtol 1e-8 --max-iters K]\n"
                "  [--output solution.bin --history history.csv --metadata ranks.json]\n"
                "  [--decomposition-only]\n";
            return 0;
        }
        if (key=="--decomposition-only") { decomposition_only=true; continue; }
        if (++k==argc) throw std::runtime_error("Missing value for "+key);
        const std::string value=argv[k];
        if (key=="--m") s.m=integer(value);
        else if (key=="--n") s.n=integer(value);
        else if (key=="--px") px=integer(value);
        else if (key=="--py") py=integer(value);
        else if (key=="--tol") s.tolerance=positive(value);
        else if (key=="--rtol") s.relative_residual=positive(value);
        else if (key=="--max-iters") s.max_iterations=integer(value);
        else if (key=="--output") s.output=value;
        else if (key=="--history") s.history=value;
        else if (key=="--metadata") metadata=value;
        else throw std::runtime_error("Unknown option: "+key);
    }
    if (s.m<4 || s.n<4 || static_cast<long long>(s.m-1)*(s.n-1)>100000000)
        throw std::runtime_error("Require M,N >= 4 and at most 100 million unknowns");
    const double setup_start=MPI_Wtime();
    poisson::distributed::Grid g(s.m,s.n,px,py,!decomposition_only);
    const double local_setup=MPI_Wtime()-setup_start;
    double setup_seconds;
    MPI_Allreduce(&local_setup,&setup_seconds,1,MPI_DOUBLE,MPI_MAX,g.comm);
    if (!metadata.empty()) poisson::distributed::write_metadata(metadata,g);
    if (decomposition_only) {
        if (rank==0) std::cout << "{\"implementation\":\"mpi\",\"m\":" << g.m << ",\"n\":" << g.n
            << ",\"processes\":" << g.processes << ",\"proc_grid\":[" << g.dims[0] << ',' << g.dims[1]
            << "],\"decomposition_only\":true}\n";
        return 0;
    }
    poisson::Result r=poisson::distributed::solve(g,s);
    const poisson::distributed::Diagnostics d=poisson::distributed::diagnose(g,r);
    const bool success=r.converged && std::isfinite(d.residual) && d.residual<=1.01*s.relative_residual;
    if (!s.output.empty()) poisson::distributed::write_field(s.output,g,r);
    if (!s.history.empty() && rank==0) poisson::write_history(s.history,r);
    if (rank==0) std::cout << std::setprecision(17)
        << "{\"implementation\":\"mpi\",\"m\":" << g.m << ",\"n\":" << g.n
        << ",\"processes\":" << g.processes << ",\"threads\":1,\"proc_grid\":[" << g.dims[0] << ',' << g.dims[1]
        << "],\"iterations\":" << r.iterations << ",\"converged\":" << (success?"true":"false")
        << ",\"tol\":" << s.tolerance << ",\"rtol\":" << s.relative_residual
        << ",\"epsilon\":" << g.epsilon << ",\"setup_seconds\":" << setup_seconds
        << ",\"solve_seconds\":" << r.seconds << ",\"step_norm\":" << r.step_norm
        << ",\"true_relative_residual\":" << d.residual << ",\"energy\":" << r.energy
        << ",\"restarts\":" << r.restarts << ",\"energy_increases\":" << r.energy_increases
        << ",\"triangle_area\":" << d.triangle_area << ",\"u_min\":" << d.minimum
        << ",\"u_max\":" << d.maximum << ",\"u_norm_D\":" << d.norm << "}\n";
    return success ? 0 : 2;
}
} // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc,&argv);
    int code=1;
    try {
        code=run(argc,argv);
    } catch (const std::exception& e) {
        int rank; MPI_Comm_rank(MPI_COMM_WORLD,&rank);
        std::cerr << "Rank " << rank << ": " << e.what() << std::endl;
        // A local I/O/allocation failure must not leave other ranks waiting.
        MPI_Abort(MPI_COMM_WORLD,1);
        return 1;
    }
    MPI_Finalize();
    return code;
}
