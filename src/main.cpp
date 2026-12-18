#include "common.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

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

int main(int argc,char** argv) {
    try {
        poisson::Settings s;
        for (int k=1; k<argc; ++k) {
            const std::string key=argv[k];
            if (key=="--help") {
                std::cout << "Usage: poisson_seq|poisson_omp [--m M --n N] [--threads P]\n"
                             "  [--tol 1e-10 --rtol 1e-8 --max-iters K]\n"
                             "  [--output solution.bin --history history.csv --dump-system system.csv]\n";
                return 0;
            }
            if (++k==argc) throw std::runtime_error("Missing value for "+key);
            const std::string value=argv[k];
            if (key=="--m") s.m=integer(value);
            else if (key=="--n") s.n=integer(value);
            else if (key=="--threads") s.threads=integer(value);
            else if (key=="--max-iters") s.max_iterations=integer(value);
            else if (key=="--tol") s.tolerance=positive(value);
            else if (key=="--rtol") s.relative_residual=positive(value);
            else if (key=="--output") s.output=value;
            else if (key=="--history") s.history=value;
            else if (key=="--dump-system") s.system=value;
            else throw std::runtime_error("Unknown option: "+key);
        }
        if (s.m<4 || s.n<4 || static_cast<long long>(s.m-1)*(s.n-1)>100000000)
            throw std::runtime_error("Require M,N >= 4 and at most 100 million unknowns");
        if (std::string(poisson::implementation())=="sequential" && s.threads>1)
            throw std::runtime_error("The sequential binary only uses one thread");
        const double setup_start=poisson::wall_time();
        const poisson::Grid g(s.m,s.n);
        const double setup_seconds=poisson::wall_time()-setup_start;
        const poisson::Result r=poisson::solve(g,s);

        // Independent final residual and diagnostics, outside the timed solve.
        long double residual2=0.0L,b2=0.0L,total_area=0.0L,norm2=0.0L;
        double minimum=std::numeric_limits<double>::infinity();
        double maximum=-minimum;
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
        const double residual=std::sqrt(static_cast<double>(residual2/(b2 ? b2 : 1.0L)));
        const bool success=r.converged && std::isfinite(residual) && residual<=1.01*s.relative_residual;
        if (!s.output.empty()) poisson::write_solution(s.output,g,r);
        if (!s.history.empty()) poisson::write_history(s.history,r);
        if (!s.system.empty()) poisson::write_system(s.system,g);
        std::cout << std::setprecision(17)
                  << "{\"implementation\":\"" << poisson::implementation() << "\",\"m\":" << s.m
                  << ",\"n\":" << s.n << ",\"threads\":" << r.threads
                  << ",\"iterations\":" << r.iterations << ",\"converged\":" << (success?"true":"false")
                  << ",\"tol\":" << s.tolerance << ",\"rtol\":" << s.relative_residual
                  << ",\"epsilon\":" << g.epsilon << ",\"setup_seconds\":" << setup_seconds
                  << ",\"solve_seconds\":" << r.seconds << ",\"step_norm\":" << r.step_norm
                  << ",\"true_relative_residual\":" << residual << ",\"energy\":" << r.energy
                  << ",\"restarts\":" << r.restarts << ",\"energy_increases\":" << r.energy_increases
                  << ",\"triangle_area\":" << static_cast<double>(total_area)
                  << ",\"u_min\":" << minimum << ",\"u_max\":" << maximum
                  << ",\"u_norm_D\":" << std::sqrt(static_cast<double>(norm2)) << "}\n";
        return success ? 0 : 2;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
