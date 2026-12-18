#include "cuda.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace poisson {
namespace distributed {
namespace {
const int threads = 256;

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}
#define CUDA(call) check((call), #call)

// CUDA_VISIBLE_DEVICES may give different local numbers to the same PCI
// address. Assign a GPU to restricted ranks first, then use the remaining cards.
void select_device(const Grid& g, std::size_t bytes, std::string& gpu_json) {
    MPI_Comm local;
    MPI_Comm_split_type(g.comm, MPI_COMM_TYPE_SHARED, g.rank, MPI_INFO_NULL, &local);
    int rank, size, count;
    MPI_Comm_rank(local, &rank);
    MPI_Comm_size(local, &size);
    CUDA(cudaGetDeviceCount(&count));
    std::vector<int> counts(size);
    MPI_Allgather(&count,1,MPI_INT,counts.data(),1,MPI_INT,local);
    std::vector<std::pair<int,int> > order;
    for (int i = 0; i < size; ++i) order.push_back(std::make_pair(counts[i],i));
    std::sort(order.begin(),order.end());
    int device = -1;
    std::vector<std::string> selected(size);
    for (int i = 0; i < size; ++i) {
        const int owner = order[i].second;
        char pci[32] = {};
        if (rank == owner) {
            for (int j = 0; j < count; ++j) {
                CUDA(cudaDeviceGetPCIBusId(pci, sizeof(pci), j));
                if (std::find(selected.begin(),selected.end(),pci) == selected.end()) {
                    device = j;
                    break;
                }
            }
            if (device < 0) throw std::runtime_error("No distinct GPU for each local MPI rank");
        }
        MPI_Bcast(pci,sizeof(pci),MPI_CHAR,owner,local);
        selected[owner] = pci;
    }
    MPI_Comm_free(&local);
    CUDA(cudaSetDevice(device));
    cudaDeviceProp prop;
    CUDA(cudaGetDeviceProperties(&prop, device));
    const int cc = prop.major * 10 + prop.minor;
    if (cc < 35) throw std::runtime_error("Compute capability 3.5 or later is required");
    CUDA(cudaFree(0)); // Initialise the context before querying available memory.
    std::size_t free_bytes, total_bytes;
    CUDA(cudaMemGetInfo(&free_bytes, &total_bytes));
    if (bytes > free_bytes) {
        std::ostringstream error;
        error << "Insufficient GPU memory: need " << bytes << " bytes, free " << free_bytes;
        throw std::runtime_error(error.str());
    }
    char host[MPI_MAX_PROCESSOR_NAME + 1] = {};
    int length;
    MPI_Get_processor_name(host, &length);
    char info[1024] = {};
    const int used = std::snprintf(info, sizeof(info),
        "{\"rank\":%d,\"local_rank\":%d,\"host\":\"%s\",\"name\":\"%s\","
        "\"device\":%d,\"pci\":\"%s\",\"cc\":%d,\"free_bytes\":%zu,"
        "\"total_bytes\":%zu,\"allocated_bytes\":%zu}",
        g.rank, rank, host, prop.name, device, selected[rank].c_str(), cc, free_bytes, total_bytes, bytes);
    if (used < 0 || used >= static_cast<int>(sizeof(info)))
        throw std::runtime_error("Invalid GPU description");
    std::vector<char> all(g.rank == 0 ? g.processes * sizeof(info) : 0);
    MPI_Gather(info, sizeof(info), MPI_CHAR, all.data(), sizeof(info), MPI_CHAR, 0, g.comm);
    if (g.rank == 0) {
        gpu_json = "[";
        for (int i = 0; i < g.processes; ++i) {
            if (i) gpu_json += ',';
            gpu_json += all.data() + i * sizeof(info);
        }
        gpu_json += ']';
    }
}

// One thread traverses a column in strides of gridDim.y. Adjacent threads
// work on adjacent j indices. The zero layer around the block is kept separate.
struct Block {
    int nx, ny, stride, ib, jb;
    double x0, y0, hx, hy, cx, cy, base, penalty, lambda;
    double *diag, *rhs, *x, *r, *z, *p, *ap;

    __device__ int index(int i, int j) const { return i * stride + j; }
    __device__ double X(int i) const { return x0 + (ib + i - 1) * hx; }
    __device__ double Y(int j) const { return y0 + (jb + j - 1) * hy; }
    __device__ double apply(const double* v, int k) const {
        return diag[k] * v[k] - cx * (v[k - stride] + v[k + stride])
                              - cy * (v[k - 1] + v[k + 1]);
    }
};

struct CutCell {
    int k;
    double diagonal, rhs;
};

// Away from the triangle sides the area fraction is exactly zero or one.
// Only O(M+N) cells need polygon clipping. Use the same routine as on the CPU.
// The upper boundary min(3*x+3, 3-1.5*x) has slope at most 3 in magnitude.
std::vector<CutCell> cut_cells(const Grid& g, const Block& a) {
    std::vector<CutCell> cells;
    for (int i = 1; i <= g.nx; ++i) {
        const double x = g.x(i);
        const double top = std::min(3.0*x + 3.0, 3.0 - 1.5*x);
        if (top + 1.5*g.hx < -g.hy) continue;
        int next = 1;
        for (int side = 0; side < 2; ++side) {
            const double line = side == 0 ? 0.0 : top;
            const double band = side == 0 ? g.hy : (g.hy + 1.5*g.hx);
            const int lo = static_cast<int>(std::floor((line-band-ymin)/g.hy)) - a.jb + 1;
            const int hi = static_cast<int>(std::ceil((line+band-ymin)/g.hy)) - a.jb + 1;
            for (int j = std::max(next, lo); j <= std::min(g.ny, hi); ++j) {
                const double y = g.y(j);
                const double f = cell_fraction(x, y, g.hx, g.hy);
                cells.push_back({static_cast<int>(g.index(i,j)), a.base + (1.0-f)*a.penalty,
                                 f - a.lambda*std::sin(x+y)});
            }
            next = std::max(next, hi+1);
        }
    }
    return cells;
}

__global__ void assemble(Block a) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (j > a.ny) return;
    for (int i = blockIdx.y + 1; i <= a.nx; i += gridDim.y) {
        const int k = a.index(i, j);
        const double x = a.X(i), y = a.Y(j);
        const bool inside = y >= 0.0 && 3.0*x-y+3.0 >= 0.0 && 6.0-3.0*x-2.0*y >= 0.0;
        a.diag[k] = inside ? a.base : a.base + a.penalty;
        a.rhs[k] = (inside ? 1.0 : 0.0) - a.lambda * sin(x+y);
    }
}

__global__ void apply_cuts(Block a, const CutCell* cells, int n) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n) {
        const int k = cells[t].k;
        a.diag[k] = cells[t].diagonal;
        a.rhs[k] = cells[t].rhs;
    }
}

// Warp reductions use registers only. Shuffle the two halves of a double
// without rounding, including when targeting Kepler (sm_35).
__device__ double neighbour(double value, int offset) {
    const int hi = __shfl_down_sync(0xffffffffu, __double2hiint(value), offset);
    const int lo = __shfl_down_sync(0xffffffffu, __double2loint(value), offset);
    return __hiloint2double(hi, lo);
}

// The last two components of a six-component diagnostic are min and max.
// Every lane participates in a shuffle, even on an incomplete row.
template<int N> struct Sums {
    double v[N];
    __device__ Sums() {
        #pragma unroll
        for (int q = 0; q < N; ++q)
            v[q] = q == 4 ? DBL_MAX : (q == 5 ? -DBL_MAX : 0.0);
    }
    __device__ void combine(int q, double value) {
        if (q == 4) v[q] = fmin(v[q], value);
        else if (q == 5) v[q] = fmax(v[q], value);
        else v[q] += value;
    }
    __device__ void store(double* partial) {
        #pragma unroll
        for (int offset = 16; offset; offset /= 2) {
            #pragma unroll
            for (int q = 0; q < N; ++q) combine(q, neighbour(v[q], offset));
        }
        const int warp = ((blockIdx.y*gridDim.x + blockIdx.x)*blockDim.x + threadIdx.x)/32;
        if ((threadIdx.x & 31) == 0) {
            #pragma unroll
            for (int q = 0; q < N; ++q) partial[N*warp + q] = v[q];
        }
    }
};

template<int N>
__global__ void reduce_warps(const double* input, int count, double* output) {
    Sums<N> sum;
    for (int k = blockIdx.x*32 + threadIdx.x; k < count; k += gridDim.x*32) {
        #pragma unroll
        for (int q = 0; q < N; ++q) sum.combine(q, input[N*k + q]);
    }
    sum.store(output);
}

__global__ void initialise(Block a, double* partial) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    Sums<2> sum;
    for (int i = blockIdx.y + 1; i <= a.nx && j <= a.ny; i += gridDim.y) {
        const int k = a.index(i, j);
        const double r = a.rhs[k], z = r / a.diag[k];
        a.r[k] = r;
        a.p[k] = z;
        sum.v[0] += r*z;
        sum.v[1] += r*r;
    }
    sum.store(partial);
}

__global__ void matvec(Block a, double* partial) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    Sums<1> sum;
    for (int i = blockIdx.y + 1; i <= a.nx && j <= a.ny; i += gridDim.y) {
        const int k = a.index(i, j);
        const double ap = a.apply(a.p,k);
        a.ap[k] = ap;
        sum.v[0] += a.p[k]*ap;
    }
    sum.store(partial);
}

// Reuse the same reductions for the ordinary step and residual replacement.
template<bool exact>
__global__ void update(Block a, double alpha, double* partial) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    Sums<4> sum;
    for (int i = blockIdx.y + 1; i <= a.nx && j <= a.ny; i += gridDim.y) {
        const int k = a.index(i, j);
        const double dx = exact ? 0.0 : alpha*a.p[k];
        const double x = a.x[k] + dx, b = a.rhs[k];
        const double r = exact ? b-a.apply(a.x,k) : a.r[k]-alpha*a.ap[k];
        const double z = r/a.diag[k];
        if (!exact) a.x[k] = x;
        a.r[k] = r;
        a.z[k] = z;
        sum.v[0] += r*z;
        sum.v[1] += r*r;
        sum.v[2] += dx*dx;
        sum.v[3] -= 0.5*(b+r)*x;
    }
    sum.store(partial);
}

__global__ void rollback(Block a, double alpha) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (j > a.ny) return;
    for (int i = blockIdx.y + 1; i <= a.nx; i += gridDim.y) {
        const int k = a.index(i, j);
        a.x[k] -= alpha*a.p[k];
    }
}

__global__ void direction(Block a, double beta) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (j > a.ny) return;
    for (int i = blockIdx.y + 1; i <= a.nx; i += gridDim.y) {
        const int k = a.index(i, j);
        a.p[k] = a.z[k] + beta*a.p[k];
    }
}

__global__ void diagnostics(Block a, double* partial) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    Sums<6> sum;
    for (int i = blockIdx.y + 1; i <= a.nx && j <= a.ny; i += gridDim.y) {
        const int k = a.index(i, j);
        const double x = a.X(i), y = a.Y(j);
        const double r = a.rhs[k] - a.apply(a.x,k);
        const double w = sin(x+y) + a.x[k];
        const double f = fmin(1.0, fmax(0.0, 1.0-(a.diag[k]-a.base)/a.penalty));
        sum.v[0] += r*r;
        sum.v[1] += a.rhs[k]*a.rhs[k];
        sum.v[2] += f;
        sum.v[3] += f*w*w;
        const double tol = 64.0*DBL_EPSILON*(1.0+3.0*fabs(x)+2.0*fabs(y));
        if (y >= -tol && 3.0*x-y+3.0 >= -tol && 6.0-3.0*x-2.0*y >= -tol) {
            sum.combine(4,w);
            sum.combine(5,w);
        }
    }
    sum.store(partial);
}

// Order of the sides: left, right, down, up. Missing neighbours consume no space.
struct Faces {
    int count[4], offset[4], send[4], recv[4], step[4], size;
    explicit Faces(const Grid& g) : size(0) {
        const int peer[4] = {g.left, g.right, g.down, g.up};
        for (int q = 0; q < 4; ++q) {
            offset[q] = size;
            count[q] = peer[q] == MPI_PROC_NULL ? 0 : (q < 2 ? g.ny : g.nx);
            size += count[q];
            step[q] = q < 2 ? 1 : g.stride;
            send[q] = static_cast<int>(g.index(q == 1 ? g.nx : 1, q == 3 ? g.ny : 1));
            const int shift = q < 2 ? g.stride : 1;
            recv[q] = send[q] + (q % 2 ? shift : -shift);
        }
    }
};

template<bool unpack>
__global__ void transfer(Faces f, double* v, double* message) {
    const int q = blockIdx.y, k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= f.count[q]) return;
    if (unpack) v[f.recv[q]+k*f.step[q]] = message[f.offset[q]+k];
    else message[f.offset[q]+k] = v[f.send[q]+k*f.step[q]];
}

struct Work {
    const Grid& g;
    double* time;
    Block a;
    Faces faces;
    dim3 grid;
    int warps, groups;
    double *partial, *scratch, *message, *host;
    cudaEvent_t start, finish;

    void begin() { CUDA(cudaEventRecord(start)); }
    void end(Phase phase) {
        CUDA(cudaGetLastError());
        CUDA(cudaEventRecord(finish));
        CUDA(cudaEventSynchronize(finish));
        float ms;
        CUDA(cudaEventElapsedTime(&ms, start, finish));
        time[phase] += 0.001 * ms;
    }
    void copy(void* dst, const void* src, std::size_t bytes, cudaMemcpyKind kind, bool halo=false) {
        const double t = MPI_Wtime();
        CUDA(cudaMemcpy(dst, src, bytes, kind));
        // A pageable host-to-device copy may return after staging on the host.
        if (kind == cudaMemcpyHostToDevice) CUDA(cudaStreamSynchronize(0));
        const double elapsed = MPI_Wtime()-t;
        time[kind == cudaMemcpyHostToDevice ? H2D : D2H] += elapsed;
        if (halo) time[kind == cudaMemcpyHostToDevice ? HALO_H2D : HALO_D2H] += elapsed;
    }

    Work(const Grid& g_, double* timing, std::string& gpu_json)
        : g(g_), time(timing), a(), faces(g), host(nullptr) {
        const double setup = MPI_Wtime();
        grid.x = (g.ny + threads - 1) / threads;
        grid.y = std::min(g.nx, std::max(1, 2048 / static_cast<int>(grid.x)));
        warps = grid.x * grid.y * (threads/32);
        groups = (warps+255)/256;
        a.nx = g.nx; a.ny = g.ny; a.stride = g.stride;
        a.ib = g.owned_begin[0]; a.jb = g.owned_begin[1];
        a.x0 = xmin; a.y0 = ymin;
        a.hx = g.hx; a.hy = g.hy; a.cx = g.cx; a.cy = g.cy;
        a.base = 2.0*g.cx + 2.0*g.cy;
        a.penalty = 1.0/(g.epsilon*g.epsilon);
        a.lambda = 4.0*g.cx*std::pow(std::sin(0.5*g.hx),2)
                 + 4.0*g.cy*std::pow(std::sin(0.5*g.hy),2);
        const double t = MPI_Wtime();
        const std::vector<CutCell> cuts = cut_cells(g,a);
        time[CUT_CELLS] = MPI_Wtime()-t;

        const std::size_t stride = ((g.size+15)/16)*16;
        const std::size_t data_bytes =
            (7*stride + 6*(warps+groups) + faces.size)*sizeof(double);
        const std::size_t cut_bytes = cuts.size()*sizeof(CutCell);
        select_device(g,data_bytes+cut_bytes,gpu_json);
        const double alloc = MPI_Wtime();
        CUDA(cudaEventCreate(&start));
        CUDA(cudaEventCreate(&finish));
        CUDA(cudaMalloc(reinterpret_cast<void**>(&a.diag),data_bytes));
        a.rhs = a.diag + stride;
        a.x = a.rhs + stride;
        a.r = a.x + stride;
        a.z = a.r + stride;
        a.p = a.z + stride;
        a.ap = a.p + stride;
        partial = a.ap + stride;
        scratch = partial + 6*warps;
        message = scratch + 6*groups;
        // Only x and p have a stencil. Their physical boundary stays zero.
        CUDA(cudaMemset(a.x,0,g.size*sizeof(double)));
        CUDA(cudaMemset(a.p,0,g.size*sizeof(double)));
        if (faces.size)
            CUDA(cudaMallocHost(reinterpret_cast<void**>(&host),2*faces.size*sizeof(double)));
        CutCell* device_cuts = nullptr;
        if (cut_bytes) CUDA(cudaMalloc(reinterpret_cast<void**>(&device_cuts),cut_bytes));
        CUDA(cudaStreamSynchronize(0));
        time[ALLOCATE] += MPI_Wtime()-alloc;
        begin();
        assemble<<<grid,threads>>>(a);
        end(ASSEMBLE_BULK);
        if (cut_bytes) {
            copy(device_cuts,cuts.data(),cut_bytes,cudaMemcpyHostToDevice);
            begin();
            apply_cuts<<<(cuts.size()+threads-1)/threads,threads>>>(a,device_cuts,cuts.size());
            end(APPLY_CUTS);
            CUDA(cudaFree(device_cuts));
        }
        time[ASSEMBLY] = time[CUT_CELLS] + time[ASSEMBLE_BULK] + time[APPLY_CUTS];
        time[GPU_SETUP] = MPI_Wtime()-setup;
    }
    Work(const Work&) = delete;
    Work& operator=(const Work&) = delete;
    ~Work() {
        const double t = MPI_Wtime();
        if (host) cudaFreeHost(host);
        cudaFree(a.diag);
        cudaEventDestroy(start);
        cudaEventDestroy(finish);
        time[GPU_FINISH] = MPI_Wtime()-t;
    }

    // One contiguous message in each direction across PCI/NVLink. Use pinned
    // host buffers for MPI, so the program does not require CUDA-aware MPI.
    void exchange(double* v, bool diagnostic = false) {
        if (!faces.size) return;
        const dim3 blocks((std::max(g.nx,g.ny)+threads-1)/threads,4);
        const int peer[4] = {g.left, g.right, g.down, g.up};
        begin();
        transfer<false><<<blocks,threads>>>(faces,v,message);
        end(PACK);
        copy(host,message,faces.size*sizeof(double),cudaMemcpyDeviceToHost,true);
        double* recv = host + faces.size;
        const double t = MPI_Wtime();
        for (int q = 0; q < 4; ++q) {
            const int opposite = q ^ 1;
            if (!faces.count[q] && !faces.count[opposite]) continue;
            MPI_Sendrecv(host + faces.offset[q],faces.count[q],MPI_DOUBLE,peer[q],10+q,
                         recv + faces.offset[opposite],faces.count[opposite],MPI_DOUBLE,
                         peer[opposite],10+q,g.comm,MPI_STATUS_IGNORE);
        }
        time[diagnostic ? DIAG_COMM : HALO] += MPI_Wtime()-t;
        copy(message,recv,faces.size*sizeof(double),cudaMemcpyHostToDevice,true);
        begin();
        transfer<true><<<blocks,threads>>>(faces,v,message);
        end(UNPACK);
    }

    template<int N>
    void reduce(double (&values)[N]) {
        begin();
        if (groups > 1) {
            reduce_warps<N><<<groups,32>>>(partial,warps,scratch);
            CUDA(cudaGetLastError());
            reduce_warps<N><<<1,32>>>(scratch,groups,partial);
        } else {
            reduce_warps<N><<<1,32>>>(partial,warps,scratch);
        }
        end(GPU_REDUCE);
        copy(values, groups > 1 ? partial : scratch, sizeof(values), cudaMemcpyDeviceToHost);
        if (g.processes == 1) return;
        const double t = MPI_Wtime();
        MPI_Allreduce(MPI_IN_PLACE,values,std::min(N,4),MPI_DOUBLE,MPI_SUM,g.comm);
        if (N == 6) {
            MPI_Allreduce(MPI_IN_PLACE,values+4,1,MPI_DOUBLE,MPI_MIN,g.comm);
            MPI_Allreduce(MPI_IN_PLACE,values+5,1,MPI_DOUBLE,MPI_MAX,g.comm);
        }
        time[N == 6 ? DIAG_COMM : REDUCE] += MPI_Wtime()-t;
    }
};

void iterate(Work& w, const Settings& s, Result& out) {
    const Grid& g = w.g;
    const int unknowns = (g.m-1)*(g.n-1);
    const int limit = s.max_iterations ? std::min(s.max_iterations,unknowns) : unknowns;
    const bool history = !s.history.empty() && g.rank == 0;
    if (history) out.history.reserve(std::min(limit,4096));

    MPI_Barrier(g.comm);
    const double start = MPI_Wtime();
    w.begin();
    initialise<<<w.grid,threads>>>(w.a,w.partial);
    w.end(INIT);
    double initial[2];
    w.reduce(initial);
    double rho = initial[0], b2 = initial[1], energy = 0.0;
    out.converged = b2 == 0.0;
    if (history) out.history.push_back({0,0.0,b2 ? 1.0 : 0.0,0.0,false});

    for (int it = 1; it <= limit && !out.converged; ++it) {
        w.exchange(w.a.p);
        w.begin();
        matvec<<<w.grid,threads>>>(w.a,w.partial);
        w.end(MATVEC);
        double pap[1];
        w.reduce(pap);
        if (!(pap[0] > 0.0) || !(rho > 0.0) || !std::isfinite(pap[0]))
            throw std::runtime_error("Invalid PCG scalar product on GPU");
        const double alpha = rho/pap[0];
        w.begin();
        update<false><<<w.grid,threads>>>(w.a,alpha,w.partial);
        w.end(UPDATE);
        double values[4];
        w.reduce(values);
        out.iterations = it;
        out.step_norm = std::sqrt(g.area*values[2]);

        const bool increased = g.area*values[3] >
            energy + 1000.0*DBL_EPSILON*std::max(1.0,std::abs(energy));
        const bool candidate = out.step_norm < s.tolerance &&
                               std::sqrt(values[1]/b2) <= s.relative_residual;
        bool restart = false;
        if (increased || candidate) {
            if (increased) {
                ++out.energy_increases;
                w.begin();
                rollback<<<w.grid,threads>>>(w.a,alpha);
                w.end(ROLLBACK);
            }
            w.exchange(w.a.x);
            w.begin();
            update<true><<<w.grid,threads>>>(w.a,0.0,w.partial);
            w.end(EXACT);
            w.reduce(values);
            out.converged = !increased && std::sqrt(values[1]/b2) <= s.relative_residual;
            restart = !out.converged;
            if (restart) ++out.restarts;
        }
        out.relative_residual = std::sqrt(values[1]/b2);
        energy = g.area*values[3];
        if (history) out.history.push_back({it,out.step_norm,out.relative_residual,energy,restart});
        if (out.converged) break;

        const double beta = restart ? 0.0 : values[0]/rho;
        w.begin();
        direction<<<w.grid,threads>>>(w.a,beta);
        w.end(DIRECTION);
        rho = values[0];
    }
    out.energy = energy;
    const double elapsed = MPI_Wtime()-start;
    MPI_Allreduce(&elapsed,&out.seconds,1,MPI_DOUBLE,MPI_MAX,g.comm);
}
} // namespace

Result solve_cuda(Grid& g, const Settings& s, Diagnostics& d, std::string& gpu_json) {
    Result out;
    {
        Work w(g,out.timing,gpu_json);
        iterate(w,s,out);
        w.exchange(w.a.x,true);
        w.begin();
        diagnostics<<<w.grid,threads>>>(w.a,w.partial);
        w.end(DIAGNOSE);
        double values[6];
        w.reduce(values);
        d.residual = std::sqrt(values[0]/(values[1] ? values[1] : 1.0));
        d.triangle_area = g.area*values[2];
        d.norm = std::sqrt(g.area*values[3]);
        d.minimum = values[4];
        d.maximum = values[5];
        if (!s.output.empty()) {
            out.correction.resize(g.size);
            w.copy(out.correction.data(),w.a.x,g.size*sizeof(double),cudaMemcpyDeviceToHost);
        }
    }
    return out;
}

} // namespace distributed
} // namespace poisson
