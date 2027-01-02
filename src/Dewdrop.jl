"""
Simulate networks of spiking neurons on CPUs and GPUs.

Build a network with [`network`](@ref), [`population!`](@ref), and [`project!`](@ref), or directly as a
[`DewdropNetwork`](@ref), then run it with [`solve`](@ref) and a [`FixedStep`](@ref).
"""
module Dewdrop

# Dewdrop.jl: a generic, GPU-aware spiking neural network simulator.
#
# Built CPU-first on a GPU-aware architecture: a custom fixed-step, clock-driven,
# struct-of-arrays engine. Optional dependencies (CUDA, DimensionalData, Makie, ...)
# live behind package extensions in `ext/`.

using Adapt: Adapt, adapt
using StructArrays: StructArray
using CommonSolve: CommonSolve

include("Units.jl")
include("Architecture.jl")
include("Population.jl")
include("RNG.jl")
include("Connectivity.jl")
include("Spatial.jl")
include("Rules.jl")
include("Delays.jl")
include("Scatter.jl")
include("Schedule.jl")
include("Rebuild.jl")
include("Neurons.jl")
include("Adaptation.jl")
include("Heterogeneous.jl")
include("MultiModel.jl")
include("Synapses.jl")
include("Monitors.jl")
include("TemporalReducers.jl")  # streaming on-device temporal statistics (madev / Welch); fused into recording
include("Stimuli.jl")           # unified AbstractStimulus seam (input/drive/noise + time-varying/functional)
include("Noise.jl")
include("Backends.jl")          # execution backends (Auto/Serial/Fused/Turbo); types before the integrator
include("Progress.jl")          # host-side progress reporting (ProgressLogging convention) for solve!
include("Engine.jl")
include("Fused.jl")
include("Compaction.jl")
include("Differentiable.jl")    # surrogate-gradient backend (autodiff-able CPU step); after Fused/Compaction
include("Batch.jl")
include("Plasticity.jl")
include("Advisor.jl")
include("Macro.jl")
include("Builder.jl")
include("PoissonSource.jl")     # generic streaming Poisson drive: PoissonSource{Synapse} over any synapse
include("SynapticInput.jl")     # a stimulus through a synapse: SynapticInput{Synapse, Stimulus}
include("NetworkSpec.jl")       # deferred network spec: specify a network without building the connectome
include("BlockBatch.jl")        # batching: run B members together (block-diagonal general path; batch(...) forms)
include("SharedSynapses.jl")    # one synaptic state for all projections that share a synapse
include("Calculated.jl")
include("Stats.jl")             # statistical observables (host-side spatial-network analysis)
include("Plotting.jl")          # plotting front-end stubs; methods in the weak-dep TimeseriesMakie ext
include("Show.jl")              # hierarchical REPL rendering (Base.show); included last, so it renders every type above
include("Precompile.jl")

end # module Dewdrop
