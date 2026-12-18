#include "mpi.hpp"
#ifdef POISSON_CUDA
#include "cuda.hpp"
#elif defined(_OPENMP)
#include <omp.h>
#endif
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using poisson::wall_time;
#ifdef POISSON_CUDA
const char* version = "cuda";
#elif defined(_OPENMP)
const char* version = "hybrid";
#else
const char* version = "mpi";
#endif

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

struct Options {
    poisson::Settings s;
    int px=0, py=0;
    bool decomposition_only=false;
    std::string metadata;
};

bool parse(int argc, char** argv, Options& options, int rank) {
    poisson::Settings& s=options.s;
    for (int k=1; k<argc; ++k) {
        const std::string key=argv[k];
        if (key=="--help") {
            if (rank==0) std::cout << "Usage: poisson_" << version << " [--m M --n N] [--px PX --py PY]\n"
#ifdef _OPENMP
                "  [--threads T]\n"
#endif
                "  [--tol 1e-10 --rtol 1e-8] [--max-iters K | --fixed-iters K]\n"
                "  [--output solution.bin --history history.csv --metadata ranks.json]\n"
                "  [--decomposition-only]\n";
            return false;
        }
        if (key=="--decomposition-only") { options.decomposition_only=true; continue; }
        if (++k==argc) throw std::runtime_error("Missing value for "+key);
        const std::string value=argv[k];
        if (key=="--m") s.m=integer(value);
        else if (key=="--n") s.n=integer(value);
        else if (key=="--px") options.px=integer(value);
        else if (key=="--py") options.py=integer(value);
#ifdef _OPENMP
        else if (key=="--threads") s.threads=integer(value);
#endif
        else if (key=="--tol") s.tolerance=positive(value);
        else if (key=="--rtol") s.relative_residual=positive(value);
        else if (key=="--max-iters") s.max_iterations=integer(value);
        else if (key=="--fixed-iters") {
            s.fixed_iterations=integer(value);
            if (!s.fixed_iterations) throw std::runtime_error("Require --fixed-iters K > 0");
        }
        else if (key=="--output") s.output=value;
        else if (key=="--history") s.history=value;
        else if (key=="--metadata") options.metadata=value;
        else throw std::runtime_error("Unknown option: "+key);
    }
    poisson::validate_settings(s);
    return true;
}

// The maximum of each phase is useful even if the slowest ranks differ.
// These maxima are not added to obtain either total or solve time.
void reduce_timings(poisson::Measurement& stats) {
    double local[poisson::PHASES+3], global[poisson::PHASES+3];
    std::copy(stats.result.timing,stats.result.timing+poisson::PHASES,local);
    local[poisson::PHASES]=stats.setup;
    local[poisson::PHASES+1]=stats.io;
    local[poisson::PHASES+2]=stats.mpi_init;
    MPI_Allreduce(local,global,poisson::PHASES+3,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
    std::copy(global,global+poisson::PHASES,stats.result.timing);
    stats.setup=global[poisson::PHASES];
    stats.io=global[poisson::PHASES+1];
    stats.mpi_init=global[poisson::PHASES+2];
}

void run(const Options& options, poisson::Measurement& stats, int dims[2], std::string& devices) {
    const poisson::Settings& s=options.s;
#ifdef _OPENMP
    omp_set_dynamic(0);
    if (s.threads) omp_set_num_threads(s.threads);
#endif
    const double setup_start=wall_time();
    double release_start;
    {
#ifdef POISSON_CUDA
        const bool host_fields=false;
#else
        const bool host_fields=!options.decomposition_only;
#endif
        poisson::distributed::Grid g(s.m,s.n,options.px,options.py,host_fields);
        stats.setup=wall_time()-setup_start;
        stats.epsilon=g.epsilon;
        std::copy(g.dims,g.dims+2,dims);
        if (!options.metadata.empty()) {
            const double start=wall_time();
            poisson::distributed::write_metadata(options.metadata,g);
            stats.io+=wall_time()-start;
        }
        if (options.decomposition_only) {
            if (g.rank==0) std::cout << "{\"implementation\":\"" << version << "\",\"m\":" << g.m
                << ",\"n\":" << g.n << ",\"processes\":" << g.processes << ",\"proc_grid\":["
                << dims[0] << ',' << dims[1] << "],\"decomposition_only\":true}\n";
            return;
        }
        poisson::Result& r=stats.result;
        poisson::distributed::Diagnostics d;
#ifdef POISSON_CUDA
        r=poisson::distributed::solve_cuda(g,s,d,devices);
        stats.setup+=r.timing[poisson::GPU_SETUP];
#else
        (void)devices;
        r=poisson::distributed::solve(g,s);
        r.timing[poisson::ASSEMBLY]=g.assembly_seconds;
        r.timing[poisson::ALLOCATE]+=g.allocation_seconds;
        d=poisson::distributed::diagnose(g,r);
#endif
        stats.minimum=d.minimum;
        stats.maximum=d.maximum;
        stats.norm=d.norm;
        stats.triangle_area=d.triangle_area;
        stats.residual=d.residual;
        const double io_start=wall_time();
        if (!s.output.empty()) poisson::distributed::write_field(s.output,g,r);
        if (!s.history.empty() && g.rank==0) poisson::write_history(s.history,r);
        release_start=wall_time();
        stats.io+=release_start-io_start;
        stats.release_vectors();
    }
    stats.result.timing[poisson::RELEASE]+=wall_time()-release_start;
    reduce_timings(stats);
}
} // namespace

int main(int argc, char** argv) {
    const double start=wall_time();
#ifdef _OPENMP
    int provided;
    MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);
#else
    MPI_Init(&argc,&argv);
#endif
    poisson::Measurement stats;
    stats.mpi_init=wall_time()-start;
    int rank, processes, dims[2]={0,0};
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&processes);
    Options options;
    std::string devices;
    bool report=false;
    try {
#ifdef _OPENMP
        if (provided<MPI_THREAD_FUNNELED)
            throw std::runtime_error("MPI_THREAD_FUNNELED is unavailable");
#endif
        if (parse(argc,argv,options,rank)) {
            run(options,stats,dims,devices);
            report=!options.decomposition_only;
        }
    } catch (const std::exception& e) {
        std::cerr << "Rank " << rank << ": " << e.what() << std::endl;
        MPI_Abort(MPI_COMM_WORLD,1);
        return 1;
    }
    const double finish=wall_time();
    MPI_Finalize();
    const double end=wall_time();
    if (!report) return 0;
    // Once MPI has stopped, only the reporting rank's clock is available.
    stats.mpi_finalize=end-finish;
    stats.total=end-start;
    if (rank==0) stats.print(version,options.s,processes,dims,devices);
    return poisson::successful(options.s,stats.result,stats.residual) ? 0 : 2;
}
