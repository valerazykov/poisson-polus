#include "mpi.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unistd.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef __linux__
#include <sched.h>
#endif

namespace poisson {
namespace distributed {
namespace {
int cut(int intervals, int parts, int coord) {
    return coord*(intervals/parts)+std::min(coord,intervals%parts);
}

bool valid_shape(int m, int n, int px, int py) {
    if (px<1 || py<1 || px>m-1 || py>n-1) return false;
    const int min_x=m/px+1, max_x=(m+px-1)/px+1;
    const int min_y=n/py+1, max_y=(n+py-1)/py+1;
    return 2*min_x>=max_y && max_x<=2*min_y;
}

void choose_shape(int m, int n, int processes, int px, int py, int dims[2]) {
    if ((px==0)!=(py==0)) throw std::runtime_error("Specify both --px and --py");
    if (px || py) {
        if (static_cast<long long>(px)*py!=processes || !valid_shape(m,n,px,py))
            throw std::runtime_error("Invalid process grid: require px*py=P and domain aspect in [1/2,2]");
        dims[0]=px; dims[1]=py;
        return;
    }
    double best=std::numeric_limits<double>::infinity();
    dims[0]=dims[1]=0;
    for (int a=1; a<=processes; ++a) {
        if (processes%a) continue;
        const int b=processes/a;
        if (!valid_shape(m,n,a,b)) continue;
        const double score=std::abs(std::log((static_cast<double>(m)/a)/(static_cast<double>(n)/b)));
        if (score<best) { best=score; dims[0]=a; dims[1]=b; }
    }
    if (!dims[0]) throw std::runtime_error("No admissible 2D decomposition for this grid and process count");
}

void sum(double* values, int count, MPI_Comm comm, double& seconds) {
    double global[4];
    const double start=MPI_Wtime();
    MPI_Allreduce(values,global,count,MPI_DOUBLE,MPI_SUM,comm);
    seconds+=MPI_Wtime()-start;
    std::copy(global,global+count,values);
}

void write_double(std::ofstream& f, double value) {
    static_assert(sizeof(double)==8,"The field format requires 64-bit doubles");
    unsigned char bytes[8];
    std::memcpy(bytes,&value,8);
    const std::uint16_t one=1;
    if (*reinterpret_cast<const unsigned char*>(&one)!=1) std::reverse(bytes,bytes+8);
    f.write(reinterpret_cast<const char*>(bytes),8);
}

std::string quoted(const std::string& s) {
    std::ostringstream out;
    out << '"';
    for (unsigned char c : s) {
        if (c=='"' || c=='\\') out << '\\' << c;
        else if (c<32) out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << int(c);
        else out << c;
    }
    out << '"';
    return out.str();
}

// sched_getaffinity(0, ...) describes the calling thread, not its entire team.
std::string cpu_list() {
    std::ostringstream result;
    result << '[';
#ifdef __linux__
    cpu_set_t cpus;
    CPU_ZERO(&cpus);
    if (sched_getaffinity(0,sizeof(cpus),&cpus)!=0) return "";
    bool first=true;
    for (int cpu=0; cpu<CPU_SETSIZE; ++cpu)
        if (CPU_ISSET(cpu,&cpus)) {
            if (!first) result << ',';
            result << cpu;
            first=false;
        }
#endif
    result << ']';
    return result.str();
}
} // namespace

Grid::Grid(int m_, int n_, int px, int py, bool allocate)
    : m(m_), n(n_), hx((xmax-xmin)/m), hy((ymax-ymin)/n), area(hx*hy),
      epsilon(std::pow(std::max(hx,hy),2)), cx(1.0/(hx*hx)), cy(1.0/(hy*hy)),
      comm(MPI_COMM_NULL) {
    MPI_Comm_size(MPI_COMM_WORLD,&processes);
    choose_shape(m,n,processes,px,py,dims);
    int periods[2]={0,0};
    MPI_Cart_create(MPI_COMM_WORLD,2,dims,periods,0,&comm);
    MPI_Comm_rank(comm,&rank);
    MPI_Cart_coords(comm,rank,2,coords);
    const int lengths[2]={m,n};
    for (int d=0; d<2; ++d) {
        begin[d]=cut(lengths[d],dims[d],coords[d]);
        end[d]=cut(lengths[d],dims[d],coords[d]+1);
        // A node on an interface belongs to the domain on its positive side.
        owned_begin[d]=std::max(1,begin[d]);
        owned_end[d]=end[d];
    }
    nx=owned_end[0]-owned_begin[0]; ny=owned_end[1]-owned_begin[1];
    stride=ny+2; size=static_cast<std::size_t>(nx+2)*stride;
    MPI_Cart_shift(comm,0,1,&left,&right);
    MPI_Cart_shift(comm,1,1,&down,&up);
    if (!allocate) return;
    const double alloc_start=MPI_Wtime();
    diagonal.assign(size,0.0); rhs.assign(size,0.0);
    send_low.resize(nx); send_high.resize(nx);
    recv_low.assign(nx,0.0); recv_high.assign(nx,0.0);
    allocation_seconds=MPI_Wtime()-alloc_start;
    const double penalty=1.0/(epsilon*epsilon);
    const double lambda=4.0*cx*std::pow(std::sin(0.5*hx),2)
                       +4.0*cy*std::pow(std::sin(0.5*hy),2);
    const double start=MPI_Wtime();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i=1; i<=nx; ++i)
        for (int j=1; j<=ny; ++j) {
            const std::size_t k=index(i,j);
            const double fraction=cell_fraction(x(i),y(j),hx,hy);
            diagonal[k]=2.0*cx+2.0*cy+(1.0-fraction)*penalty;
            rhs[k]=fraction-lambda*std::sin(x(i)+y(j));
        }
    assembly_seconds=MPI_Wtime()-start;
}

Grid::~Grid() {
    // On a local exception main must reach MPI_Abort without a collective wait.
    if (comm!=MPI_COMM_NULL && !std::uncaught_exception()) MPI_Comm_free(&comm);
}

void Grid::exchange(std::vector<double>& v, double* timing) {
    // Rows are contiguous. Columns are packed into reusable buffers.
    if (processes==1) return;
    double start=MPI_Wtime();
    if (dims[1]>1) {
        for (int i=1; i<=nx; ++i) {
            send_low[i-1]=v[index(i,1)]; send_high[i-1]=v[index(i,ny)];
        }
        if (timing) timing[PACK]+=MPI_Wtime()-start;
        start=MPI_Wtime();
    }
    if (dims[0]>1) {
        MPI_Sendrecv(&v[index(1,1)],ny,MPI_DOUBLE,left,10,
                     &v[index(nx+1,1)],ny,MPI_DOUBLE,right,10,comm,MPI_STATUS_IGNORE);
        MPI_Sendrecv(&v[index(nx,1)],ny,MPI_DOUBLE,right,11,
                     &v[index(0,1)],ny,MPI_DOUBLE,left,11,comm,MPI_STATUS_IGNORE);
    }
    if (dims[1]>1) {
        MPI_Sendrecv(send_low.data(),nx,MPI_DOUBLE,down,12,
                     recv_high.data(),nx,MPI_DOUBLE,up,12,comm,MPI_STATUS_IGNORE);
        MPI_Sendrecv(send_high.data(),nx,MPI_DOUBLE,up,13,
                     recv_low.data(),nx,MPI_DOUBLE,down,13,comm,MPI_STATUS_IGNORE);
    }
    if (timing) timing[HALO]+=MPI_Wtime()-start;
    if (dims[1]>1) {
        start=MPI_Wtime();
        for (int i=1; i<=nx; ++i) {
            v[index(i,0)]=recv_low[i-1]; v[index(i,ny+1)]=recv_high[i-1];
        }
        if (timing) timing[UNPACK]+=MPI_Wtime()-start;
    }
}

Result solve(Grid& g, const Settings& s) {
    Result out;
    double t=MPI_Wtime();
    out.correction.assign(g.size,0.0);
    std::vector<double> r(g.size,0.0), z(g.size,0.0), p(g.size,0.0), ap(g.size,0.0);
    std::vector<double>& x=out.correction;
    const long long unknowns=static_cast<long long>(g.m-1)*(g.n-1);
    const int limit=static_cast<int>(std::min<long long>(unknowns,
        s.max_iterations ? s.max_iterations : std::numeric_limits<int>::max()-1));
    const bool history=!s.history.empty() && g.rank==0;
    if (history) out.history.reserve(std::min(limit,4096));
    out.timing[ALLOCATE]=MPI_Wtime()-t;
    MPI_Barrier(g.comm);
    const double start=MPI_Wtime();
    // The local loops finish before control returns to the MPI thread.
    // Reduce scalar variables, not array sections (OpenMP 3.1 on Polus).
    double rho=0.0, b2=0.0, energy=0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:rho,b2)
#endif
    for (int i=1; i<=g.nx; ++i) {
#ifdef _OPENMP
        if (i==1) out.threads=omp_get_num_threads();
#endif
        for (int j=1; j<=g.ny; ++j) {
            const std::size_t k=g.index(i,j);
            r[k]=g.rhs[k]; z[k]=r[k]/g.diagonal[k]; p[k]=z[k];
            rho+=r[k]*z[k]; b2+=r[k]*r[k];
        }
    }
    out.timing[INIT]=MPI_Wtime()-start;
    double initial[2]={rho,b2};
    sum(initial,2,g.comm,out.timing[REDUCE]);
    rho=initial[0]; b2=initial[1];
    if (b2==0.0) out.converged=true;
    if (history) out.history.push_back({0,0.0,b2 ? 1.0 : 0.0,0.0,false});
    for (int iteration=1; iteration<=limit && !out.converged; ++iteration) {
        g.exchange(p,out.timing);
        double pap=0.0;
        t=MPI_Wtime();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:pap)
#endif
        for (int i=1; i<=g.nx; ++i)
            for (int j=1; j<=g.ny; ++j) {
                const std::size_t k=g.index(i,j);
                ap[k]=g.apply(p,k); pap+=p[k]*ap[k];
            }
        out.timing[MATVEC]+=MPI_Wtime()-t;
        sum(&pap,1,g.comm,out.timing[REDUCE]);
        if (!(pap>0.0) || !(rho>0.0) || !std::isfinite(pap)) break;
        const double alpha=rho/pap;
        // rho, residual squared, step squared and energy need one reduction.
        double next_rho=0.0, r2=0.0, step2=0.0, next_energy=0.0;
        t=MPI_Wtime();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:next_rho,r2,step2,next_energy)
#endif
        for (int i=1; i<=g.nx; ++i)
            for (int j=1; j<=g.ny; ++j) {
                const std::size_t k=g.index(i,j);
                const double dx=alpha*p[k];
                x[k]+=dx; r[k]-=alpha*ap[k]; z[k]=r[k]/g.diagonal[k];
                next_rho+=r[k]*z[k]; r2+=r[k]*r[k]; step2+=dx*dx;
                next_energy-=0.5*(g.rhs[k]+r[k])*x[k];
            }
        out.timing[UPDATE]+=MPI_Wtime()-t;
        double values[4]={next_rho,r2,step2,next_energy};
        sum(values,4,g.comm,out.timing[REDUCE]);
        next_rho=values[0]; r2=values[1]; next_energy=g.area*values[3];
        out.iterations=iteration; out.step_norm=std::sqrt(g.area*values[2]);
        const bool increased=next_energy>energy+1000.0*std::numeric_limits<double>::epsilon()
                                                    *std::max(1.0,std::abs(energy));
        const bool candidate=out.step_norm<s.tolerance && std::sqrt(r2/b2)<=s.relative_residual;
        bool restart=false;
        if (increased || candidate) {
            if (increased) {
                ++out.energy_increases;
                t=MPI_Wtime();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                for (int i=1; i<=g.nx; ++i)
                    for (int j=1; j<=g.ny; ++j) {
                        const std::size_t k=g.index(i,j); x[k]-=alpha*p[k];
                    }
                out.timing[ROLLBACK]+=MPI_Wtime()-t;
            }
            // The true residual also needs current neighbouring x values.
            g.exchange(x,out.timing);
            next_rho=r2=next_energy=0.0;
            t=MPI_Wtime();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:next_rho,r2,next_energy)
#endif
            for (int i=1; i<=g.nx; ++i)
                for (int j=1; j<=g.ny; ++j) {
                    const std::size_t k=g.index(i,j);
                    r[k]=g.rhs[k]-g.apply(x,k); z[k]=r[k]/g.diagonal[k];
                    next_rho+=r[k]*z[k]; r2+=r[k]*r[k];
                    next_energy-=0.5*(g.rhs[k]+r[k])*x[k];
                }
            out.timing[EXACT]+=MPI_Wtime()-t;
            double exact[3]={next_rho,r2,next_energy};
            sum(exact,3,g.comm,out.timing[REDUCE]);
            next_rho=exact[0]; r2=exact[1]; next_energy=g.area*exact[2];
            out.converged=!increased && std::sqrt(r2/b2)<=s.relative_residual;
            restart=!out.converged;
            if (restart) ++out.restarts;
        }
        out.relative_residual=std::sqrt(r2/b2); energy=next_energy;
        if (history) out.history.push_back({iteration,out.step_norm,out.relative_residual,energy,restart});
        if (out.converged) break;
        const double beta=restart ? 0.0 : next_rho/rho;
        t=MPI_Wtime();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i=1; i<=g.nx; ++i)
            for (int j=1; j<=g.ny; ++j) {
                const std::size_t k=g.index(i,j); p[k]=z[k]+beta*p[k];
            }
        out.timing[DIRECTION]+=MPI_Wtime()-t;
        rho=next_rho;
    }
    out.energy=energy;
    const double elapsed=MPI_Wtime()-start;
    MPI_Allreduce(&elapsed,&out.seconds,1,MPI_DOUBLE,MPI_MAX,g.comm);
    t=MPI_Wtime();
    std::vector<double>().swap(r);
    std::vector<double>().swap(z);
    std::vector<double>().swap(p);
    std::vector<double>().swap(ap);
    out.timing[RELEASE]=MPI_Wtime()-t;
    return out;
}

Diagnostics diagnose(Grid& g, Result& r) {
    double t=MPI_Wtime();
    g.exchange(r.correction);
    r.timing[DIAG_COMM]+=MPI_Wtime()-t;
    long double residual2=0.0L, rhs2=0.0L, area=0.0L, norm2=0.0L;
    double low=std::numeric_limits<double>::infinity(), high=-low;
    t=MPI_Wtime();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:residual2,rhs2,area,norm2) reduction(min:low) reduction(max:high)
#endif
    for (int i=1; i<=g.nx; ++i)
        for (int j=1; j<=g.ny; ++j) {
            const std::size_t k=g.index(i,j);
            const double residual=g.rhs[k]-g.apply(r.correction,k);
            const double fraction=cell_fraction(g.x(i),g.y(j),g.hx,g.hy);
            const double w=std::sin(g.x(i)+g.y(j))+r.correction[k];
            residual2+=static_cast<long double>(residual)*residual;
            rhs2+=static_cast<long double>(g.rhs[k])*g.rhs[k];
            area+=fraction*g.area;
            norm2+=static_cast<long double>(fraction)*w*w*g.area;
            if (inside_triangle(g.x(i),g.y(j))) { low=std::min(low,w); high=std::max(high,w); }
        }
    r.timing[DIAGNOSE]+=MPI_Wtime()-t;
    long double local[4]={residual2,rhs2,area,norm2}, global[4];
    t=MPI_Wtime();
    MPI_Allreduce(local,global,4,MPI_LONG_DOUBLE,MPI_SUM,g.comm);
    Diagnostics d;
    MPI_Allreduce(&low,&d.minimum,1,MPI_DOUBLE,MPI_MIN,g.comm);
    MPI_Allreduce(&high,&d.maximum,1,MPI_DOUBLE,MPI_MAX,g.comm);
    r.timing[DIAG_COMM]+=MPI_Wtime()-t;
    d.residual=std::sqrt(static_cast<double>(global[0]/(global[1] ? global[1] : 1.0L)));
    d.triangle_area=static_cast<double>(global[2]);
    d.norm=std::sqrt(static_cast<double>(global[3]));
    return d;
}

void write_field(const std::string& path, const Grid& g, const Result& r) {
    if (static_cast<long long>(g.nx)*g.ny>std::numeric_limits<int>::max())
        throw std::runtime_error("Local output block exceeds MPI element count");
    std::vector<double> block(static_cast<std::size_t>(g.nx)*g.ny);
    for (int i=1; i<=g.nx; ++i)
        for (int j=1; j<=g.ny; ++j)
            block[static_cast<std::size_t>(i-1)*g.ny+j-1]=r.correction[g.index(i,j)];
    if (g.rank!=0) {
        MPI_Send(block.data(),static_cast<int>(block.size()),MPI_DOUBLE,0,20,g.comm);
        return;
    }
    // Only rank zero allocates the full field, and only when output is requested.
    std::vector<double> field(static_cast<std::size_t>(g.m+1)*(g.n+1),0.0);
    for (int rank=0; rank<g.processes; ++rank) {
        int coords[2]; MPI_Cart_coords(g.comm,rank,2,coords);
        const int ib=std::max(1,cut(g.m,g.dims[0],coords[0]));
        const int ie=cut(g.m,g.dims[0],coords[0]+1);
        const int jb=std::max(1,cut(g.n,g.dims[1],coords[1]));
        const int je=cut(g.n,g.dims[1],coords[1]+1);
        if (rank!=0) {
            block.resize(static_cast<std::size_t>(ie-ib)*(je-jb));
            MPI_Recv(block.data(),static_cast<int>(block.size()),MPI_DOUBLE,rank,20,g.comm,MPI_STATUS_IGNORE);
        }
        for (int i=ib; i<ie; ++i)
            for (int j=jb; j<je; ++j)
                field[static_cast<std::size_t>(i)*(g.n+1)+j]=block[static_cast<std::size_t>(i-ib)*(je-jb)+j-jb];
    }
    std::ofstream f(path.c_str(),std::ios::binary);
    if (!f) throw std::runtime_error("Cannot write solution: "+path);
    f << "SCMP1\n" << g.m << ' ' << g.n << '\n';
    for (int i=0; i<=g.m; ++i)
        for (int j=0; j<=g.n; ++j)
            write_double(f,std::sin((xmin+i*g.hx)+(ymin+j*g.hy))+field[static_cast<std::size_t>(i)*(g.n+1)+j]);
    if (!f) throw std::runtime_error("Incomplete solution write: "+path);
}

void write_metadata(const std::string& path, const Grid& g) {
    char hostname[256]={0};
    if (gethostname(hostname,sizeof(hostname)-1)!=0) throw std::runtime_error("gethostname failed");
    const std::string cpus=cpu_list();
    if (cpus.empty()) throw std::runtime_error("sched_getaffinity failed");
    std::ostringstream local;
    local << "{\"rank\":" << g.rank << ",\"coords\":[" << g.coords[0] << ',' << g.coords[1]
          << "],\"interval_begin\":[" << g.begin[0] << ',' << g.begin[1]
          << "],\"interval_end\":[" << g.end[0] << ',' << g.end[1]
          << "],\"owned_begin\":[" << g.owned_begin[0] << ',' << g.owned_begin[1]
          << "],\"owned_end\":[" << g.owned_end[0] << ',' << g.owned_end[1]
          << "],\"hostname\":" << quoted(hostname) << ",\"cpu_ids\":" << cpus;
#ifdef _OPENMP
    std::vector<std::string> masks(omp_get_max_threads());
    int threads=0;
#pragma omp parallel
    {
        const int tid=omp_get_thread_num();
        if (tid==0) threads=omp_get_num_threads();
        masks[tid]=cpu_list();
    }
    local << ",\"thread_cpu_ids\":[";
    for (int tid=0; tid<threads; ++tid) {
        if (masks[tid].empty()) throw std::runtime_error("OpenMP thread affinity query failed");
        if (tid) local << ',';
        local << masks[tid];
    }
    local << ']';
#endif
    local << '}';
    const std::string own=local.str();
    const int length=static_cast<int>(own.size());
    if (g.rank!=0) {
        MPI_Send(&length,1,MPI_INT,0,21,g.comm);
        MPI_Send(own.data(),length,MPI_CHAR,0,22,g.comm);
        return;
    }
    std::ofstream f(path.c_str());
    if (!f) throw std::runtime_error("Cannot write metadata: "+path);
    f << "{\n\"m\":" << g.m << ",\"n\":" << g.n << ",\"processes\":" << g.processes
      << ",\"proc_grid\":[" << g.dims[0] << ',' << g.dims[1] << "],\n\"domains\":[\n" << own;
    for (int rank=1; rank<g.processes; ++rank) {
        int count;
        MPI_Recv(&count,1,MPI_INT,rank,21,g.comm,MPI_STATUS_IGNORE);
        std::vector<char> text(count);
        MPI_Recv(text.data(),count,MPI_CHAR,rank,22,g.comm,MPI_STATUS_IGNORE);
        f << ",\n" << std::string(text.begin(),text.end());
    }
    f << "\n]}\n";
    if (!f) throw std::runtime_error("Incomplete metadata write: "+path);
}

} // namespace distributed
} // namespace poisson
