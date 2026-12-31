### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ c14a1548-e1a8-11ec-1929-b7d3e09b5073
using Pkg

# ╔═╡ b946d309-326d-4439-8833-1e663debd3a8
Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesDHMCPluto"))

# ╔═╡ 6fd3283b-4e12-4b39-96ac-958dfbdb7d4f
begin
	using Optim
	

	using CairoMakie
	
	using RegressionAndOtherStories, DynamicHMC, TransformVariables
end

# ╔═╡ b9f119cd-4a71-490b-8d1c-95a9fea11aa5
md"###### The Stan program of the RegressionAndOtherStoriesCmdStanPluto notebook, maximized with DynamicHMC.jl's mode finder (`dhmc_quap`) instead of Stan's optimize; Stan's result is shown at the end of the notebook."

# ╔═╡ 4e858c0e-af1b-44fa-9e9b-663ade98ab1b
stan_a7 = "
parameters {
	real x;
}
model {
	target += 15 + 10*x - 2*x^2;
}
";

# ╔═╡ 71e502d8-6faa-4336-b13f-0d617f2f987b
begin
	# stan_a7 as a log density; Stan's optimize finds its maximum
	a7(θ) = 15 + 10 * θ.x - 2 * θ.x^2
	q_a7 = dhmc_quap(a7, as((x = asℝ,)))
end;

# ╔═╡ 40d7fb2c-581c-496f-a967-1fac1f73b1d5
begin
	# the mode and the log density there, as the columns x and lp__ of Stan's optimize output
	optim = DataFrame(x = [q_a7.mode[1]], lp__ = [15 + 10 * q_a7.mode[1] - 2 * q_a7.mode[1]^2])
	optim
end

# ╔═╡ 287fa913-1eaa-4828-bf5c-8ad6655b60c7
names(optim)

# ╔═╡ a9df804b-4883-45e0-b854-919ad7c4f18f
x̄ = optim.x

# ╔═╡ b7cca360-b1f1-48b6-95b8-ba938e6ab363
ȳ = optim.lp__

# ╔═╡ fc1123df-6e28-41f3-ac5b-8eab96038b80
function fun(x)
	return 15 + 10 * x - 2 * x^2
end

# ╔═╡ 8425aace-93a2-4685-88e8-5313a27d3b2c
md" #### Using Julia's Optim.jl package"

# ╔═╡ 06c8b4f9-89cb-4b4b-9be0-1a5454d1404e
begin
	f1(x::Vector) = -(15 .+ 10 .* x[1] .- 2 .* x[1].^2)
	res = optimize(f1, [5.0])
end

# ╔═╡ 369bc376-3fb7-46ab-886d-261d7eb2f624
Optim.minimizer(res)

# ╔═╡ 884a3c1f-e1b3-4110-b4ca-8194f5d7b17d
begin
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="Apendix A.7 optimization")
	x = collect(LinRange(-2.0, 5.0, 100))
	lines!(x, [fun(v) for v in x])
	vlines!(ax, [optim.x[1]]; color=:red)
	hlines!(ax, [optim.lp__[1]]; color=:grey, xmin=[0.50], xmax=[0.8])
	text!(-2,24; text="x̄ = $(optim.x)", fontsize=15)
	text!(-2, 22; text="fun(x̄) = $(optim.lp__)", fontsize=15)
	f
end

# ╔═╡ d1aa97f9-7c50-4a1d-a828-06d89b0d66d5
md" ## Comparison with Stan.\n\n###### The Stan program of the CmdStan notebook, run with CmdStan.jl's optimize, next to the mode found here. Set `ROS_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 7679305d-8121-40a8-a65c-91475b228006
# Set to true to run the Stan program and compare it with the result here
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable ROS_STAN=true.
compare_stan = get(ENV, "ROS_STAN", "false") == "true"

# ╔═╡ e38170ba-b9aa-4b18-96c5-6d9e154dc4f7
if compare_stan
	using CmdStan
end

# ╔═╡ f3878d41-64fa-4074-8fd7-dca53c2e38f8
if compare_stan
	# Stan's optimize next to the mode found here
	stan_optim = DataFrame(stan(StanModel("A.7", stan_a7), Optimize()))
	DataFrame(method = ["Stan optimize", "this notebook"], x = [stan_optim.x[1], optim.x[1]], lp__ = [stan_optim.lp__[1], optim.lp__[1]])
end

# ╔═╡ Cell order:
# ╠═c14a1548-e1a8-11ec-1929-b7d3e09b5073
# ╠═b946d309-326d-4439-8833-1e663debd3a8
# ╠═6fd3283b-4e12-4b39-96ac-958dfbdb7d4f
# ╟─b9f119cd-4a71-490b-8d1c-95a9fea11aa5
# ╠═4e858c0e-af1b-44fa-9e9b-663ade98ab1b
# ╠═71e502d8-6faa-4336-b13f-0d617f2f987b
# ╠═40d7fb2c-581c-496f-a967-1fac1f73b1d5
# ╠═287fa913-1eaa-4828-bf5c-8ad6655b60c7
# ╠═a9df804b-4883-45e0-b854-919ad7c4f18f
# ╠═b7cca360-b1f1-48b6-95b8-ba938e6ab363
# ╠═fc1123df-6e28-41f3-ac5b-8eab96038b80
# ╟─8425aace-93a2-4685-88e8-5313a27d3b2c
# ╠═06c8b4f9-89cb-4b4b-9be0-1a5454d1404e
# ╠═369bc376-3fb7-46ab-886d-261d7eb2f624
# ╠═884a3c1f-e1b3-4110-b4ca-8194f5d7b17d
# ╟─d1aa97f9-7c50-4a1d-a828-06d89b0d66d5
# ╠═7679305d-8121-40a8-a65c-91475b228006
# ╠═e38170ba-b9aa-4b18-96c5-6d9e154dc4f7
# ╠═f3878d41-64fa-4074-8fd7-dca53c2e38f8
