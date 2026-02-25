### A Pluto.jl notebook ###
# v0.20.23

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
	using OrdinaryDiffEq
	using BenchmarkTools
end

# ╔═╡ ba825d17-2914-49bd-841a-e5c262308796
begin
	using Tokens
	using SparseArrays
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
   - Performant (how performant? at the moment vs potential)
* Philosophy
   - Lazy operators
   - Cell based indexing
* Why use Diffinitive?
   * Designed to be flexible
   * Designed to be performant
* Architecture
* What are we working on?
    - Elastic operator
    - Elastic-Acoustic coupling
    - Moving Multiblock grids/grid functions into the package.
* What could be contributed?
   - Performance, GPU
   - More operators
      - Optimized grids
      - Block inner products
   - Domain truncation SuperGrid/PML
   - Different couplings
   - Projection operators
"""

# ╔═╡ 5f21c1c8-f0c9-4d25-9c5f-e5a0892022b5
md"""
## Grids
"""

# ╔═╡ 387b67e1-87a4-472a-a560-a8f44d077826
Grids.jacobian(c::Function, x::Float64) = ForwardDiff.derivative(c, x)

# ╔═╡ e05fa744-83e2-486c-9409-3d4e1679fc26
md"""
## SbpOperators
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
"""

# ╔═╡ 55f726bc-5e4b-466c-876a-a744d6b383f8
md"""
### Stencil sets
"""

# ╔═╡ aad9cc2f-b181-4094-baa0-032cc758e2e6
stencil_set = let
	fn = SbpOperators.sbp_operators_path()*"standard_diagonal.toml"
	
	read_stencil_set(fn, order = 4)
end

# ╔═╡ 5fbdcd21-b2d2-47c5-a0e8-5dc7f402649e
md"""
### Creation
"""

# ╔═╡ 6d161e75-d7c3-4a59-852e-cfc59ec451da
let
	g = equidistant_grid(0,10, 11)
	∂ = first_derivative(g, stencil_set)
end

# ╔═╡ e44bd4eb-5f37-4b45-b7ea-5d05cc8559cc
let
	g = equidistant_grid(0,10, 11)
	∂² = second_derivative(g, stencil_set)
end

# ╔═╡ c68b294c-13a2-4d0b-8a08-29495436bf11
md"""
Both operators are represented as the same kind of object with different interior and closure stencils.
"""

# ╔═╡ df62465e-2e84-4d9e-a659-0e82145f9c34
let
	g = equidistant_grid(0,10, 11)
	∂² = second_derivative(g, stencil_set)
	sparse(∂²)
end

# ╔═╡ 909536ac-5504-4b98-8a38-acf282936964
md"""
### Application
"""

# ╔═╡ 3122c6af-d6b0-48fe-bf57-3aaf5f72f94b
md"""
The application of `∂` on `u` is lazy and returns a `TensorApplication`. Nothing is computed until we index the object.
"""

# ╔═╡ 9928d201-7961-4d3d-bb89-90884fb569c9
md"""
### Higher dimensions
"""

# ╔═╡ 2acab9cf-94f9-46dc-9f25-36494571f57e
let
	g = equidistant_grid((0,0), (1,1), 40, 40)
	∂₁ = first_derivative(g, stencil_set, 1)
	∂₂ = first_derivative(g, stencil_set, 2)

	u = map(g) do x
		sin(20norm(x))
	end

	v = ∂₁*u

	
	fig = Figure()

	ax = Axis(fig[1,1];
		title="u",
		aspect=DataAspect(),
		limits=((0,1),(0,1)),
	)
	plot!(ax, g, u, colorrage=(-1,1))

	ax = Axis(fig[1,2];
		title="∂₁u",
		aspect=DataAspect(),
		limits=((0,1),(0,1)),
	)
	plot!(ax, g,v, colorrage=(-1,1))

	fig
end

# ╔═╡ 720c9f3a-06cd-4768-b050-c5b19bf76bc2
md"""
### Other operators
"""

# ╔═╡ 38ba2fdc-d2a1-4aec-858d-f61c0695a7f9
let
	g = equidistant_grid((0,0), (1,1), 40, 40)

	(
		inner_product(g, stencil_set),
		laplace(g, stencil_set),
		normal_derivative(g, stencil_set, CartesianBoundary{1,LowerBoundary}())
	)
end

# ╔═╡ 2ca95a49-8869-4b9d-a05e-7e1b727b17b7
md"""
All operators needed to implement a scheme can be constructed as LazyTensors, either as a specialized struct or as a composition of already defined operators.
"""

# ╔═╡ a56fb5bd-1b90-471d-8fc3-dbb882fd6e01
# @edit laplace(g,stencil_set)

# ╔═╡ f502399d-e04e-4146-be6f-474f55b80977
md"""
## Implementing the wave equation
"""

# ╔═╡ 917691bc-77e9-4d73-9b6f-39577a5cd425
md"""
* Dirchlet at left, right, and surface.
* Neumann at bottom.
"""

# ╔═╡ 1ad1c41e-a09e-48e9-8bbb-f2c0a6c3b66f
md"""
### Needed operators
"""

# ╔═╡ 81d57b0f-1482-43a8-93a3-19d014c09952
function fullapply1!(Au, A, u)
	Au .= A*u
end

# ╔═╡ a5171d1a-a6f9-4a57-a28b-5b029b33174a
function fullapply2!(Au, A, u)
	for I ∈ CartesianIndices(Au)
		Au[I] = (A*u)[I]
	end
end

# ╔═╡ 05fddef1-530b-4965-950b-761bfecf3a22
md"""
Here, the details of the curvilinear mapping are hidden in the implementation of these methods.
"""

# ╔═╡ de920e8e-1594-4a5e-a58a-65519149c933
# @edit normal_derivative(g, stencil_set, b_bottom)

# ╔═╡ 078a2b1b-207f-4efe-8f1c-9f79eaeefd3f
md"""
### The right hand side
"""

# ╔═╡ 14e43ab8-b9c3-4ffd-8b76-623c7b9dc30a
md"""

## Integration with OrdinaryDiffEqs

"""

# ╔═╡ 052455c2-0b96-460e-8d66-ae188918b54d
md"""
## Performance
   - The compiler inlines everything!
   - There are no allocations
   - Threading?
"""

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

# ╔═╡ de36950b-a1e8-4a4b-b078-7daf698cecb1
let
	g = equidistant_grid(0,1, 40)
	u = map(gaussian(x₀=0.4, σ=0.2), g)
	∂ = first_derivative(g, stencil_set)
	∂u = ∂*u
end

# ╔═╡ c35802c5-a364-4d5e-a3a4-9acaf4b182fe
let
	g = equidistant_grid(0,1, 40)
	u = map(gaussian(x₀=0.4, σ=0.2), g)
	∂ = first_derivative(g, stencil_set)
	∂u = ∂*u
	
	fig = Figure()
	ax = Axis(fig[1,1])

	scatter!(ax,g,u, label="u")
	scatter!(ax,g,∂u, label="∂u")

	Legend(fig[1,2], ax)
	fig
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

	equidistant_grid((0,-1),(10,0), 100, 15)
	# equidistant_grid(0,10, 100)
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

# ╔═╡ 38526021-01d8-4bf6-b308-2bbbb46714af
let
	fig = Figure(size=(800,400))
	ax = Axis(fig[1,1];
		aspect=DataAspect(),
	)
	scatter!(ax,g, markersize=5)
	fig
end |> WideCell

# ╔═╡ 5527e5a6-1054-4f2e-b341-fa74c6ce16f3
begin
	Δ = laplace(g, stencil_set)

	H⁻¹ = inverse_inner_product(g, stencil_set)

	b_bottom = CartesianBoundary{2, LowerBoundary}()
	b_surface = CartesianBoundary{2, UpperBoundary}()
	b_left = CartesianBoundary{1, LowerBoundary}()
	b_right = CartesianBoundary{1, UpperBoundary}()
	
	e_bottom = boundary_restriction(g, stencil_set, b_bottom)
	d_bottom = normal_derivative(g, stencil_set, b_bottom)
	# Hᵧ_bottom = inner_product(boundary_grid(g,b_bottom), stencil_set)

	L = Δ# - H⁻¹∘e_bottom'∘Hᵧ_bottom∘d_bottom
end;

# ╔═╡ 67b9d48f-b00c-4b4d-aa11-cd5d1fe29773
begin
	u = map(x->rand(),g)
	u̇ = similar(u)
	ü = similar(u)
end;

# ╔═╡ 656f21a7-85b6-40c2-b84b-4f86bac7e630
@benchmark fullapply1!($ü, $Δ, $u)

# ╔═╡ 18b5a43c-9e01-45a4-9daf-b4e1e3ed3b1b
@benchmark fullapply2!($ü, $Δ, $u)

# ╔═╡ ffb13603-e256-48be-98f8-683d5e23493c
function blerg()
	Δ = laplace(g, stencil_set)
	return function(ü, u̇, u, p, t)

		ü[50, 10] = (Δ*u)[50,10]
		# for I ∈ CartesianIndices(ü)
			# ü[I] = (Δ*u)[I]
		# end
		# ü .= L*u
	
		# for bid ∈ (b_surface, b_left, b_right)
		# 	Is = boundary_indices(g, bid)
		# 	ü[Is] .= 0.
		# end
	end
end

# ╔═╡ d7748065-4aae-4d3f-aca4-12f6bb96c1d7
rhs2! = blerg()

# ╔═╡ 56f5f90b-19a5-449d-87d5-0f2e801115f9
begin
	
	
	@benchmark $(rhs2!)($ü, $u̇, $u, nothing, 0.)
	# @benchmark $(ü)[50, 10] = ($(Δ*u))[50,10]
	# @benchmark $ü .= $Δ*$u
	# rhs2!(ü, u̇, u, nothing, 0.)
end

# ╔═╡ 3ac5a94c-3222-4005-8b61-16aaddbc28d0
function rhs!(ü, u̇, u, p, t)
	Δ = laplace(g, stencil_set)
	ü .= Δ*u
	
	# ü .= L*u

	# for bid ∈ (b_surface, b_left, b_right)
	# 	Is = boundary_indices(g, bid)
	# 	ü[Is] .= 0.
	# end
end

# ╔═╡ cb254d7f-133b-44f9-9948-d5ac850803b0
begin
	u₀ = map(g) do x
		gaussian(x, x₀=@SVector[4,-0.4], σ=0.1)
	end
	u̇₀ = map(x->0., g)
	
	ode_problem = SecondOrderODEProblem{true}(rhs!,u̇₀,u₀,[0,10])
end

# ╔═╡ 1baf00f3-3876-4548-aa34-86d4fac1e7d9
min_spacing(g)

# ╔═╡ 032a5cd6-a8a7-4a68-9b57-369f3557ce7b
let
	h = min_spacing(g)
	solve(ode_problem, dt=1, Nystrom4())
end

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

# ╔═╡ 100fcf7a-0078-4c59-af91-170f3a072941
let
	sz(d) = ntuple(i->100, d)
	ll(d) = ntuple(i->0., d)
	lu(d) = ntuple(i->1., d)
	
	g1 = equidistant_grid(ll(1)[1], lu(1)[1], sz(1)...)
	g2 = equidistant_grid(ll(2), lu(2), sz(2)...)
	g3 = equidistant_grid(ll(3), lu(3), sz(3)...)
	
	v1 = rand(sz(1)...)
	v2 = rand(sz(2)...)
	v3 = rand(sz(3)...)
	
	u1 = rand(sz(1)...)
	u2 = rand(sz(2)...)
	u3 = rand(sz(3)...)
	
	stencil_set = read_stencil_set(joinpath(sbp_operators_path(),"standard_diagonal.toml"); order=4)

end

# ╔═╡ Cell order:
# ╟─7fe19dc3-8c4a-4722-8c4e-ab4f6892bebb
# ╠═5c41b08e-373e-4da9-beac-fd0238df6efd
# ╟─5f21c1c8-f0c9-4d25-9c5f-e5a0892022b5
# ╠═7c2667cd-aefd-458f-aff4-44e8559db226
# ╠═03c27b5a-78f1-45db-8126-da91b2a511bf
# ╠═387b67e1-87a4-472a-a560-a8f44d077826
# ╠═ef987bd8-a160-4d5c-8869-f074a9512ff0
# ╠═669a569d-0188-44b0-9ff4-ffac82bd6d0c
# ╠═93f31307-f4e0-4ee2-927e-e9215f5a8fa0
# ╠═e05fa744-83e2-486c-9409-3d4e1679fc26
# ╟─55f726bc-5e4b-466c-876a-a744d6b383f8
# ╠═aad9cc2f-b181-4094-baa0-032cc758e2e6
# ╟─5fbdcd21-b2d2-47c5-a0e8-5dc7f402649e
# ╠═6d161e75-d7c3-4a59-852e-cfc59ec451da
# ╠═e44bd4eb-5f37-4b45-b7ea-5d05cc8559cc
# ╟─c68b294c-13a2-4d0b-8a08-29495436bf11
# ╠═ba825d17-2914-49bd-841a-e5c262308796
# ╠═df62465e-2e84-4d9e-a659-0e82145f9c34
# ╟─909536ac-5504-4b98-8a38-acf282936964
# ╠═de36950b-a1e8-4a4b-b078-7daf698cecb1
# ╠═3122c6af-d6b0-48fe-bf57-3aaf5f72f94b
# ╟─c35802c5-a364-4d5e-a3a4-9acaf4b182fe
# ╟─9928d201-7961-4d3d-bb89-90884fb569c9
# ╠═2acab9cf-94f9-46dc-9f25-36494571f57e
# ╟─720c9f3a-06cd-4768-b050-c5b19bf76bc2
# ╠═38ba2fdc-d2a1-4aec-858d-f61c0695a7f9
# ╟─2ca95a49-8869-4b9d-a05e-7e1b727b17b7
# ╠═a56fb5bd-1b90-471d-8fc3-dbb882fd6e01
# ╟─f502399d-e04e-4146-be6f-474f55b80977
# ╟─38526021-01d8-4bf6-b308-2bbbb46714af
# ╟─917691bc-77e9-4d73-9b6f-39577a5cd425
# ╟─1ad1c41e-a09e-48e9-8bbb-f2c0a6c3b66f
# ╠═5527e5a6-1054-4f2e-b341-fa74c6ce16f3
# ╠═67b9d48f-b00c-4b4d-aa11-cd5d1fe29773
# ╠═81d57b0f-1482-43a8-93a3-19d014c09952
# ╠═a5171d1a-a6f9-4a57-a28b-5b029b33174a
# ╠═656f21a7-85b6-40c2-b84b-4f86bac7e630
# ╠═18b5a43c-9e01-45a4-9daf-b4e1e3ed3b1b
# ╠═56f5f90b-19a5-449d-87d5-0f2e801115f9
# ╟─05fddef1-530b-4965-950b-761bfecf3a22
# ╠═de920e8e-1594-4a5e-a58a-65519149c933
# ╟─078a2b1b-207f-4efe-8f1c-9f79eaeefd3f
# ╠═d7748065-4aae-4d3f-aca4-12f6bb96c1d7
# ╠═ffb13603-e256-48be-98f8-683d5e23493c
# ╠═3ac5a94c-3222-4005-8b61-16aaddbc28d0
# ╠═14e43ab8-b9c3-4ffd-8b76-623c7b9dc30a
# ╠═cb254d7f-133b-44f9-9948-d5ac850803b0
# ╠═1baf00f3-3876-4548-aa34-86d4fac1e7d9
# ╠═032a5cd6-a8a7-4a68-9b57-369f3557ce7b
# ╠═052455c2-0b96-460e-8d66-ae188918b54d
# ╟─9fbb9753-4ca6-4095-a3c9-b9ed0b98aa5a
# ╠═b1a9bb25-e1f2-4142-854e-419ab3d1b0a1
# ╠═18659bfe-03ec-4fc0-8a28-a11ef6f382b5
# ╠═7c0b94c4-df23-4381-adf0-441df644fd5e
# ╠═e3c3dd63-beff-4204-9524-56219b75067d
# ╟─ba9a5f3c-116f-11f1-9e9b-95257ff43cba
# ╠═70441495-6903-4929-a322-90419ff19042
# ╠═28e8ac28-60e8-41f9-bc21-13b7f9fd7772
# ╠═100fcf7a-0078-4c59-af91-170f3a072941
