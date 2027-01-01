@testitem "Targets in the simulator comparison draw independent sources" tags = [:fast] begin
    include(joinpath(@__DIR__, "simulator_comparisons", "connectome.jl"))

    function mean_shared(sources, lag)
        n = size(sources, 1)
        shared = 0
        for j in 1:(n - lag), i in 1:n
            shared += sources[i, j] & sources[i, j + lag]
        end
        return shared / (n - lag)
    end

    N = 1000
    K = SPEC["network"]["K"]
    pre, post = connectome(N, K, SPEC["network"]["seed"])
    @test length(pre) == length(post) == N * K
    sources = fill(false, N, N)
    for e in eachindex(pre)
        sources[pre[e] + 1, post[e] + 1] = true
    end
    @test all(j -> !sources[j, j] && count(view(sources, :, j)) == K, 1:N)
    for lag in (1, 2, 10, 100)
        @test abs(mean_shared(sources, lag) - K^2 / N) < 0.5
    end
    @test_throws ArgumentError connectome(K, K, 1234)

    ref = SPEC["connectome"]
    pre, post, w = signed_edges(ref["reference_N"], Float32)
    checksum = edge_checksum(pre, post, w)
    @test checksum == ref["reference_checksum"]
    @test edge_checksum(reverse(pre), reverse(post), reverse(w)) == checksum
    @test edge_checksum(reverse(pre), post, w) != checksum
    @test edge_checksum(pre, reverse(post), w) != checksum
    w[1] = -w[1]
    @test edge_checksum(pre, post, w) != checksum
end
