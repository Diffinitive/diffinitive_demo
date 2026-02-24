### A Pluto.jl notebook ###
# v0.20.21

using Markdown
using InteractiveUtils

# ╔═╡ 70441495-6903-4929-a322-90419ff19042
begin
	import Pkg
	Pkg.activate(".")
	
	using Diffinitive#curvilinear
	using Diffinitive.Grids
	using Diffinitive.SbpOperators
	using CairoMakie
	using StaticArrays
	using LinearAlgebra
	using ForwardDiff
	using PlutoUI
end

# ╔═╡ 7fe19dc3-8c4a-4722-8c4e-ab4f6892bebb
md"""
# Diffinitive.jl demo
"""

# ╔═╡ 5c41b08e-373e-4da9-beac-fd0238df6efd
md"""
### Questions to answer
* What are the goals of Diffinitive?
	- Easy to experiment
	- Easy to compose different parts
    - Performant
* Philosophy
   - Lazy operators
   - Cell based indexing
* Why use Diffinitive?
   * Designed to be flexible
   * Designed to be performant
* What can Diffinitive do?
* What can Diffinitive not do?
* What are we working on?
    - Elastisk operator
    - Elastisk/Akustisk koppling
    - Multiblock grids/grid functions
* What could be contributed?
   - Performance, GPU


### Things to show off
* Grids
   - Regular
   - Charts
   - Curvilinear
      - Creation
      - Normals
   - Grid functions
      - Mapping
      - 
* SbpOperators
   - Operator format
   - Creation
   - Lazyness
   - The motivation for lazyness and indexing
   - H, Hᵧ, e, d
   - Example implementations
      - D1, D2, in 1d (maybe show extension to 2d?)
      - Laplace
      - Elastic operator?
   - Getting a matrix representation
* Boundary conditions
   - Projection
   - Hand made SATs
   - Injection
* Integration with OrdinaryDiffEqs
* Performance
   - The compiler inlines everything!
   - There are no allocations
   - Threading?
"""

# ╔═╡ 5f21c1c8-f0c9-4d25-9c5f-e5a0892022b5
md"""
## Grids
"""

# ╔═╡ 387b67e1-87a4-472a-a560-a8f44d077826
Grids.jacobian(c::Function, x::Float64) = ForwardDiff.derivative(c, x)

# ╔═╡ 9fbb9753-4ca6-4095-a3c9-b9ed0b98aa5a
md"""
## Functions
"""

# ╔═╡ b1a9bb25-e1f2-4142-854e-419ab3d1b0a1
begin
	gaussian(x; x₀, σ=1, A=1) = exp(-norm(x-x₀)^2/σ^2)
	gaussian(; x₀, σ=1, A=1) = x -> gaussian(x; x₀, σ, A)
end

# ╔═╡ 7c2667cd-aefd-458f-aff4-44e8559db226
let
	g = equidistant_grid(0, 2, 41)
	gf = map(gaussian(x₀=1.2, σ=0.25), g)
	scatter(g,gf)
end

# ╔═╡ 03c27b5a-78f1-45db-8126-da91b2a511bf
let
	g = equidistant_grid((0,0), (3,2), 41,31)
	gf = map(gaussian(x₀=@SVector[2.2,1.3], σ=0.25), g)
	
	plot(g,gf, axis=(;aspect=DataAspect()))
end

# ╔═╡ 18659bfe-03ec-4fc0-8a28-a11ef6f382b5
bathymetry(x) = -1 +0.1sin(4x) + 0.07*sin(2x) + 0.2sin(x+7) + 0.7gaussian(x; x₀=4, σ=1)

# ╔═╡ ef987bd8-a160-4d5c-8869-f074a9512ff0
g = let
	c₁(t) = @SVector[t*10, bathymetry(t*10)]
	A = @SVector[c₁(0)[1],0]
	B = @SVector[c₁(1)[1],0]
	c₂,c₃,c₄ = Grids.linesegments(c₁(1),B,A,c₁(0))
	
	chart = Chart(
		Grids.TransfiniteInterpolationSurface(c₁,c₂,c₃,c₄),
		unitsquare(),
	)

	chart isa Chart
	equidistant_grid(chart, 100,15)
end

# ╔═╡ 669a569d-0188-44b0-9ff4-ffac82bd6d0c
let
	gf = map(g) do x
		x₀ = @SVector[2,-0.5]
		sin(5norm(x-x₀))
	end

	fig = Figure(size=(1200,400))
	ax = Axis(fig[1,1];
		aspect=DataAspect(),
	)
	scatter!(ax,g)

	ax = Axis(fig[2,1];
		aspect=DataAspect(),
	)
	plot!(ax,g,gf)

	fig
end |> WideCell

# ╔═╡ 93f31307-f4e0-4ee2-927e-e9215f5a8fa0
let
	bid =  Grids.CartesianBoundary{2,LowerBoundary}()
	n = normal(g,bid)
	I = boundary_indices(g, bid)

	x = map(i->g[i], I)

	fig = Figure(size=(1200,400))
	ax = Axis(fig[1,1];
		aspect=DataAspect(),
	)
	scatter!(ax,g)
	arrows2d!(x,0.2n)

	fig
end |> WideCell

# ╔═╡ 7c0b94c4-df23-4381-adf0-441df644fd5e


# ╔═╡ e3c3dd63-beff-4204-9524-56219b75067d
let
	xs = range(0,10,200)
	ys = map(bathymetry,xs)

	fig = Figure()
	ax = Axis(fig[1,1];
		aspect=DataAspect(),
		limits=(nothing, (-1.3, 0.1)),
	)
	lines!(xs,ys)

	fig
end

# ╔═╡ ba9a5f3c-116f-11f1-9e9b-95257ff43cba
md"""
## Appendix
"""

# ╔═╡ 28e8ac28-60e8-41f9-bc21-13b7f9fd7772
PlutoUI.TableOfContents()

# ╔═╡ Cell order:
# ╟─7fe19dc3-8c4a-4722-8c4e-ab4f6892bebb
# ╠═5c41b08e-373e-4da9-beac-fd0238df6efd
# ╟─5f21c1c8-f0c9-4d25-9c5f-e5a0892022b5
# ╠═7c2667cd-aefd-458f-aff4-44e8559db226
# ╠═03c27b5a-78f1-45db-8126-da91b2a511bf
# ╠═387b67e1-87a4-472a-a560-a8f44d077826
# ╠═ef987bd8-a160-4d5c-8869-f074a9512ff0
# ╠═669a569d-0188-44b0-9ff4-ffac82bd6d0c
# ╟─93f31307-f4e0-4ee2-927e-e9215f5a8fa0
# ╟─9fbb9753-4ca6-4095-a3c9-b9ed0b98aa5a
# ╠═b1a9bb25-e1f2-4142-854e-419ab3d1b0a1
# ╠═18659bfe-03ec-4fc0-8a28-a11ef6f382b5
# ╠═7c0b94c4-df23-4381-adf0-441df644fd5e
# ╠═e3c3dd63-beff-4204-9524-56219b75067d
# ╟─ba9a5f3c-116f-11f1-9e9b-95257ff43cba
# ╠═70441495-6903-4929-a322-90419ff19042
# ╠═28e8ac28-60e8-41f9-bc21-13b7f9fd7772
