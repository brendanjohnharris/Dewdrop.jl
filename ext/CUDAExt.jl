module CUDAExt

# The GPU backend (M6). The engine's hot paths are KernelAbstractions kernels + portable
# broadcasts and its state is `Adapt`-movable, so the GPU backend is mostly the architecture
# seam: map `array_type(GPU())` to `CuArray` and teach `architecture` to recognise device arrays.
# `allocate`/`on_architecture` are generic over `array_type`, and `get_backend(::CuArray)` routes
# every kernel (scatter, monitor aggregate) to the CUDA backend, with no kernel changes needed.

using Dewdrop
using CUDA

Dewdrop.array_type(::Dewdrop.GPU) = CuArray
Dewdrop.architecture(::CuArray) = Dewdrop.GPU()
Dewdrop._device_rows(::Dewdrop.GPU, c) = isbits(CUDA.cudaconvert(c))
Dewdrop.architecture(a::CUDA.CuDeviceArray) = Dewdrop.GPU()

# `scatter = :auto` (Engine.jl) sizes the edge↔compacted GPU crossover against the device L2 cache; query
# the real L2 here (the core uses a conservative fallback when CUDA is unloaded or the query fails).
function Dewdrop._l2_cache_bytes(::Dewdrop.GPU)
    try
        return Int(CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_L2_CACHE_SIZE))
    catch
        return Dewdrop._DEFAULT_L2_BYTES
    end
end

# Preserve the separate roundings of the product and sum in Base.log.
@inline Dewdrop._product(::CUDA.CuDeviceArray, x::Float64, y::Float64) =
    ccall("llvm.nvvm.mul.rn.d", llvmcall, Float64, (Float64, Float64), x, y)

end # module CUDAExt
