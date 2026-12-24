// What a CUDA compiler provides without being asked, declared for clang's CUDA mode run with -nocudainc: the
// qualifiers, the block and thread indices, the barrier, and the four math functions the kernels call.
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __shared__ __attribute__((shared))
#define __forceinline__ __attribute__((always_inline))
struct nd_uint3 {
    unsigned x, y, z;
};
extern const __device__ nd_uint3 threadIdx, blockIdx, blockDim;
__device__ void __syncthreads();
__device__ float expf(float);
__device__ float logf(float);
__device__ float log1pf(float);
__device__ double log1p(double);
__device__ double exp(double);
__device__ double log(double);
