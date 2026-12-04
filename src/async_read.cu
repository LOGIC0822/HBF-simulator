#include <cuda_runtime.h>

#include <array>
#include <cstdio>
#include <cstdlib>

void checked(cudaError_t status) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(1);
}

__global__ void initialize(uint4* data, std::size_t vectors) {
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < vectors; i += gridDim.x * blockDim.x) {
        const auto value = static_cast<unsigned>(i) * 0x9e3779b9u;
        data[i] = make_uint4(value, ~value, value ^ 0xe29372e5u, value + i);
    }
}

template<unsigned Stages, unsigned WarpBytes>
__global__ void copy_to_shared(const uint4* data, std::size_t vectors, unsigned* result) {
    extern __shared__ __align__(16) uint4 staging[];
    const auto cta_vectors = blockDim.x * WarpBytes / (32 * sizeof(uint4));
    const auto chunks = vectors / cta_vectors;
    unsigned stage = 0;
    for (std::size_t chunk = blockIdx.x; chunk < chunks; chunk += gridDim.x) {
        for (unsigned i = threadIdx.x; i < cta_vectors; i += blockDim.x) {
            const auto destination = static_cast<unsigned>(__cvta_generic_to_shared(&staging[stage * cta_vectors + i]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(destination), "l"(data + chunk*cta_vectors+i));
        }
        asm volatile("cp.async.commit_group;");
        asm volatile("cp.async.wait_group %0;" :: "n"(Stages-2));
        stage = (stage+1) % Stages;
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) result[blockIdx.x] = staging[0].x;
}

template<unsigned Stages, unsigned WarpBytes>
void measure(const uint4* data, unsigned* output, unsigned blocks, unsigned occupancy, std::size_t bytes,
             cudaEvent_t begin, cudaEvent_t end) {
    constexpr unsigned threads = 128;
    constexpr unsigned used_shared = Stages * threads/32 * WarpBytes;
    // Reserve the captured CTA's shared-space occupancy. The benchmark still
    // copies its own vector schedule and has no GEMM-specific issue timings.
    const auto shared = occupancy == 1 ? 110u << 10 : 72u << 10;
    if (shared < used_shared) std::exit(3);
    checked(cudaFuncSetAttribute(copy_to_shared<Stages, WarpBytes>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
    int resident;
    checked(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, copy_to_shared<Stages, WarpBytes>, threads, shared));
    if (resident != static_cast<int>(occupancy)) std::exit(4);
    const auto vectors = bytes / sizeof(uint4);
    copy_to_shared<Stages, WarpBytes><<<blocks, threads, shared>>>(data, vectors, output);
    for (unsigned repeat = 0; repeat < 7; ++repeat) {
        constexpr unsigned launches = 16;
        checked(cudaEventRecord(begin));
        for (unsigned i = 0; i < launches; ++i)
            copy_to_shared<Stages, WarpBytes><<<blocks, threads, shared>>>(data, vectors, output);
        checked(cudaEventRecord(end));
        checked(cudaEventSynchronize(end));
        float ms;
        checked(cudaEventElapsedTime(&ms, begin, end));
        std::printf("%zu,%u,%u,%u,%u,%u,%.6f\n", bytes, blocks, occupancy, Stages, WarpBytes, repeat,
                    ms * 1000 / launches);
    }
}

template<unsigned Rows, unsigned Panel, bool Prefetch>
__global__ void copy_strided_tile(const uint4* data, unsigned k, unsigned* result) {
    extern __shared__ __align__(16) uint4 staging[];
    constexpr unsigned vectors_per_row = Panel * sizeof(short) / sizeof(uint4);
    constexpr auto vectors = Rows * vectors_per_row;
    const auto row_start = blockIdx.x * Rows;
    const auto k_start = blockIdx.y * (k/gridDim.y);
    const auto stride = k * sizeof(short) / sizeof(uint4);
    unsigned stage = 0;
    for (unsigned col = k_start; col < k_start+k/gridDim.y; col += Panel) {
        for (unsigned i = threadIdx.x; i < vectors; i += blockDim.x) {
            const auto address = data + (row_start+i/vectors_per_row)*stride + col/8 + i%vectors_per_row;
            const auto smem = static_cast<unsigned>(__cvta_generic_to_shared(&staging[stage*vectors+i]));
            if constexpr (Prefetch)
                asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" :: "r"(smem), "l"(address));
            else
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem), "l"(address));
        }
        asm volatile("cp.async.commit_group; cp.async.wait_group 4;");
        stage = (stage+1)%6;
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) result[blockIdx.y*gridDim.x+blockIdx.x] = staging[0].x;
}

template<unsigned Rows, unsigned Panel, bool Prefetch>
void measure_tile(const uint4* data, unsigned* output, unsigned n, unsigned k, unsigned splits,
                  unsigned shared, cudaEvent_t begin, cudaEvent_t end) {
    const auto bytes = std::size_t(n)*k*sizeof(short);
    const auto copies = (40ULL << 20)/bytes + 2;
    const auto vectors = bytes / sizeof(uint4);
    const dim3 grid(n/Rows, splits);
    checked(cudaFuncSetAttribute(copy_strided_tile<Rows, Panel, Prefetch>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
    int resident;
    checked(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, copy_strided_tile<Rows, Panel, Prefetch>, 128, shared));
    for (unsigned repeat = 0; repeat < 7; ++repeat) {
        constexpr unsigned launches = 24;
        checked(cudaEventRecord(begin));
        for (unsigned i = 0; i < launches; ++i)
            copy_strided_tile<Rows, Panel, Prefetch><<<grid, 128, shared>>>(data + (i%copies)*vectors, k, output);
        checked(cudaEventRecord(end));
        checked(cudaEventSynchronize(end));
        float ms;
        checked(cudaEventElapsedTime(&ms, begin, end));
        std::printf("%u,%u,%u,%u,%u,%u,%u,%d,%zu,%u,%.6f\n", n, k, Rows, Panel, splits, shared, resident,
                    Prefetch, bytes, repeat, ms * 1000 / launches);
    }
}

int main(int argc, char**) {
    cudaDeviceProp device;
    checked(cudaGetDeviceProperties(&device, 0));
    if (device.multiProcessorCount != 108 || device.l2CacheSize != (40 << 20)) return 2;
    std::fprintf(stderr, "%s, SMs=%d, L2=%d B\n", device.name, device.multiProcessorCount, device.l2CacheSize);
    constexpr std::size_t mib = 1 << 20;
    uint4* data;
    unsigned* output;
    const auto capacity = argc == 1 ? 256*mib : 512*mib;
    checked(cudaMalloc(&data, capacity));
    checked(cudaMalloc(&output, 864*sizeof(unsigned)));
    initialize<<<432, 128>>>(data, capacity/sizeof(uint4));
    cudaEvent_t begin, end;
    checked(cudaEventCreate(&begin));
    checked(cudaEventCreate(&end));
    if (argc == 1) {
        std::puts("bytes,ctas,occupancy,stages,bytes_per_warp_per_stage,repeat,kernel_us");
        for (const auto bytes : {64*mib, 128*mib, 256*mib}) {
            for (const auto blocks : {64u, 96u, 192u, 384u, 864u}) {
                for (const auto occupancy : {1u, 2u}) {
                    measure<3, 512>(data, output, blocks, occupancy, bytes, begin, end);
                    measure<6, 512>(data, output, blocks, occupancy, bytes, begin, end);
                    measure<6, 2048>(data, output, blocks, occupancy, bytes, begin, end);
                }
            }
        }
    } else {
        std::puts("n,k,tile_n,tile_k,splits,shared,resident,prefetch_128b,payload_bytes,repeat,kernel_us");
        measure_tile<64, 64, false>(data, output, 4096, 4096, 1, 96u << 10, begin, end);
        measure_tile<64, 64, true>(data, output, 4096, 4096, 1, 96u << 10, begin, end);
        measure_tile<64, 64, false>(data, output, 4096, 12288, 1, 96u << 10, begin, end);
        measure_tile<64, 64, true>(data, output, 4096, 12288, 1, 96u << 10, begin, end);
        measure_tile<128, 32, false>(data, output, 24576, 4096, 2, 72u << 10, begin, end);
        measure_tile<128, 32, true>(data, output, 24576, 4096, 2, 72u << 10, begin, end);
    }
    checked(cudaEventDestroy(begin));
    checked(cudaEventDestroy(end));
    checked(cudaFree(output));
    checked(cudaFree(data));
}
