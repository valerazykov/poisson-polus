#include "common.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
int integer(const std::string& value) {
    std::size_t used=0;
    const long number=std::stol(value,&used);
    if (used!=value.size() || number<0 || number>1000000)
        throw std::runtime_error("Invalid integer: "+value);
    return static_cast<int>(number);
}
double positive(const std::string& value) {
    std::size_t used=0;
    const double number=std::stod(value,&used);
    if (used!=value.size() || !std::isfinite(number) || number<=0.0)
        throw std::runtime_error("Invalid positive number: "+value);
    return number;
}
}

double run(const poisson::Settings& s, poisson::Measurement& stats) {
#ifdef _OPENMP
    omp_set_dynamic(0);
    if (s.threads) omp_set_num_threads(s.threads);
#endif
    double start = poisson::wall_time();
    const poisson::Grid g(s.m,s.n);
    stats.setup=poisson::wall_time()-start;
    stats.epsilon=g.epsilon;
    poisson::Result& r=stats.result;
    r=poisson::solve(g,s);
    r.timing[poisson::ASSEMBLY]=g.assembly_seconds;
    r.timing[poisson::ALLOCATE]+=stats.setup-g.assembly_seconds;

    // Recompute the true residual independently of the recurrence.
    start=poisson::wall_time();
    long double residual2=0.0L,b2=0.0L,total_area=0.0L,norm2=0.0L;
    double minimum=std::numeric_limits<double>::infinity(), maximum=-minimum;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:residual2,b2,total_area,norm2) reduction(min:minimum) reduction(max:maximum)
#endif
    for (int i=1; i<g.m; ++i)
        for (int j=1; j<g.n; ++j) {
            const std::size_t k=g.index(i,j);
            const double residual=g.rhs[k]-poisson::apply_at(g,r.correction.data(),k);
            residual2+=static_cast<long double>(residual)*residual;
            b2+=static_cast<long double>(g.rhs[k])*g.rhs[k];
            total_area+=g.fraction[k]*g.area;
            const double w=std::sin(g.x(i)+g.y(j))+r.correction[k];
            if (poisson::inside_triangle(g.x(i),g.y(j))) {
                minimum=std::min(minimum,w); maximum=std::max(maximum,w);
            }
            norm2+=static_cast<long double>(g.fraction[k])*w*w*g.area;
        }
    stats.residual=std::sqrt(static_cast<double>(residual2/(b2 ? b2 : 1.0L)));
    stats.triangle_area=static_cast<double>(total_area);
    stats.norm=std::sqrt(static_cast<double>(norm2));
    stats.minimum=minimum;
    stats.maximum=maximum;
    r.timing[poisson::DIAGNOSE]=poisson::wall_time()-start;
    start=poisson::wall_time();
    if (!s.output.empty()) poisson::write_solution(s.output,g,r);
    if (!s.history.empty()) poisson::write_history(s.history,r);
    if (!s.system.empty()) poisson::write_system(s.system,g);
    stats.io=poisson::wall_time()-start;
    stats.release_vectors();
    // The caller measures deallocation, including the Grid destructor.
    return start+stats.io;
}

int main(int argc,char** argv) {
    const double start=poisson::wall_time();
    try {
        poisson::Settings s;
        for (int k=1; k<argc; ++k) {
            const std::string key=argv[k];
            if (key=="--help") {
                std::cout << "Usage: poisson_seq|poisson_omp [--m M --n N] [--threads P]\n"
                             "  [--tol 1e-10 --rtol 1e-8] [--max-iters K | --fixed-iters K]\n"
                             "  [--output solution.bin --history history.csv --dump-system system.csv]\n";
                return 0;
            }
            if (++k==argc) throw std::runtime_error("Missing value for "+key);
            const std::string value=argv[k];
            if (key=="--m") s.m=integer(value);
            else if (key=="--n") s.n=integer(value);
            else if (key=="--threads") s.threads=integer(value);
            else if (key=="--max-iters") s.max_iterations=integer(value);
            else if (key=="--fixed-iters") {
                s.fixed_iterations=integer(value);
                if (!s.fixed_iterations) throw std::runtime_error("Require --fixed-iters K > 0");
            }
            else if (key=="--tol") s.tolerance=positive(value);
            else if (key=="--rtol") s.relative_residual=positive(value);
            else if (key=="--output") s.output=value;
            else if (key=="--history") s.history=value;
            else if (key=="--dump-system") s.system=value;
            else throw std::runtime_error("Unknown option: "+key);
        }
        poisson::validate_settings(s);
        if (std::string(poisson::implementation())=="sequential" && s.threads>1)
            throw std::runtime_error("The sequential binary only uses one thread");
        poisson::Measurement stats;
        const double release_start=run(s,stats);
        const double end=poisson::wall_time();
        stats.result.timing[poisson::RELEASE]+=end-release_start;
        stats.total=end-start;
        stats.print(poisson::implementation(),s);
        return poisson::successful(s,stats.result,stats.residual) ? 0 : 2;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
