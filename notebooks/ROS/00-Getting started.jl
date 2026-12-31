### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 5ddad239-f869-4cfe-9b48-569ec140f7af
using Pkg

# ╔═╡ 7d93cce1-80bf-4373-b386-29bd71214486
Pkg.activate(expanduser("~/.julia/dev/RegressionAndOtherStoriesDHMCPluto"))

# ╔═╡ cdf4e21c-fb51-4b2f-873a-a674fea8dcbc
begin
	using GLM
	using CairoMakie
	# Support functions, ROS data and DynamicHMC.jl
	using RegressionAndOtherStories, DynamicHMC, TransformVariables
end

# ╔═╡ 6e0a2cee-9589-4bca-bbf7-a229309069cf
md"## Getting started: a Regression and Other Stories model with DynamicHMC.jl

###### This project will translate the Stan models of the RegressionAndOtherStoriesCmdStanPluto notebooks to DynamicHMC.jl, chapter by chapter. The chapter notebooks are not there yet; this notebook shows the pattern they will follow, with the election model of chapter 7."

# ╔═╡ 201b6f43-6171-4e4b-b21f-1710ae65b980
notebook_layout()

# ╔═╡ 23aa3409-8eba-4d3d-a513-7867fb73d405
md" ###### Incumbent party's vote share and economic growth in US presidential elections (ROS section 7.1)."

# ╔═╡ b4b1ba28-1eb5-4dd1-913e-39e1799896fe
hibbs = CSV.read(ros_datadir("ElectionsEconomy", "hibbs.csv"), DataFrame)

# ╔═╡ 76c6dd1a-0539-4b28-b0e3-738ce3563453
md" ###### Least squares, for comparison:"

# ╔═╡ 060f991b-b78b-4822-acd9-2e28f1550e62
hibbs_lm = lm(@formula(vote ~ growth), hibbs)

# ╔═╡ 948f886c-a425-4b81-9d12-ce92b962fe8c
md"""###### The Stan model of the CmdStan notebook (`stan7_1`, with rstanarm-like priors):
```stan
data {
	int<lower=1> N;
	vector[N] growth;
	vector[N] vote;
}
parameters {
	real b;
	real a;
	real<lower=0> sigma;
}
model {
	a ~ normal(50, 20);
	b ~ normal(2, 10);
	sigma ~ exponential(1 / sd(vote));
	vote ~ normal(a + b * growth, sigma);
}
```
###### The DynamicHMC translation: the `data` block becomes the fields of a struct and the `model` block its log density. Stan's `<lower=0>` becomes `asℝ₊` in the transformation. Stan's `exponential` takes a rate, Julia's `Exponential` a scale."""

# ╔═╡ 73cc685d-7acb-44ee-8b46-acf23df3b826
begin
	struct M7_1
		growth::Vector{Float64}
		vote::Vector{Float64}
	end
	function (m::M7_1)(θ)
		(; a, b, sigma) = θ
		lp = logpdf(Normal(50, 20), a) + logpdf(Normal(2, 10), b) +
			logpdf(Exponential(std(m.vote)), sigma)
		lp + sum(i -> logpdf(Normal(a + b * m.growth[i], sigma), m.vote[i]), eachindex(m.vote))
	end
	t7_1 = as((a = asℝ, b = asℝ, sigma = asℝ₊))
end;

# ╔═╡ b14b2729-22a7-4494-afd0-39c31377868c
begin
	m7_1 = M7_1(hibbs.growth, hibbs.vote)
	r7_1 = dhmc_sample(m7_1, t7_1; rng = Xoshiro(1))
	dhmc_summary(r7_1)
end

# ╔═╡ e9b79211-caa5-48ca-919b-2fe9f3c805e5
tree_summary(r7_1)

# ╔═╡ 489a709d-2723-43bf-a836-e09818bda669
begin
	post7_1 = posterior_df(r7_1)
	ms7_1 = model_summary(post7_1, [:a, :b, :sigma])
end

# ╔═╡ cb7d2008-8336-4972-b113-1d282f9888f7
md" ###### Figure 7.2b: the data and the fitted line, with 50 posterior draws (book: 46.3 + 3.0 x)."

# ╔═╡ 47ad9390-e0c7-41b1-8c38-3d70f85da59f
let
	â, b̂ = summary_value(ms7_1, :a, :median), summary_value(ms7_1, :b, :median)
	f = Figure(; size = (650, 450))
	ax = Axis(f[1, 1]; title = "Data and linear fit", xlabel = "Average recent growth in personal income [%]",
		ylabel = "Incumbent party's vote share [%]")
	x = range(extrema(hibbs.growth)...; length = 100)
	for i in 1:50
		lines!(ax, x, post7_1.a[i] .+ post7_1.b[i] .* x; color = (:grey, 0.3))
	end
	scatter!(ax, hibbs.growth, hibbs.vote; color = :black)
	lines!(ax, x, â .+ b̂ .* x; color = :darkred, linewidth = 2)
	text!(ax, 0.5, 45; text = "vote = $(round(â; digits = 1)) + $(round(b̂; digits = 1)) * growth")
	f
end

# ╔═╡ 57e49b03-a198-49b5-89af-b98f52898df2
md" ### Comparison with Stan.

###### The chapter notebooks will end like this: the Stan model of the CmdStan notebook, run with CmdStan.jl, and both posteriors side by side. Set `ROS_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 0f2e1d17-a38e-4a73-a939-98a2cf11951b
stan7_1 = "
data {
	int<lower=1> N;
	vector[N] growth;
	vector[N] vote;
}
parameters {
	real b;
	real a;
	real<lower=0> sigma;
}
model {
	a ~ normal(50, 20);
	b ~ normal(2, 10);
	sigma ~ exponential(1 / sd(vote));  // scaled to the data, as in rstanarm
	vote ~ normal(a + b * growth, sigma);
}";

# ╔═╡ 6a3a47b3-f7d9-4d91-bc85-c1259eab5f2c
# Set to true to fit the Stan model and compare it with the DynamicHMC result
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable ROS_STAN=true.
compare_stan = get(ENV, "ROS_STAN", "false") == "true"

# ╔═╡ 7b6eebc5-e743-4070-8d15-7ba0eefb1575
if compare_stan
	using CmdStan
end

# ╔═╡ 8c6731ec-8938-4225-975e-691b95cc23e2
if compare_stan
	begin
		data = (N = nrow(hibbs), growth = hibbs.growth, vote = hibbs.vote)
		res7_1 = compare_with_stan("m7.1", stan7_1, data, post7_1)
		res7_1.comparison
	end
end

# ╔═╡ 196179e0-05d5-4f3e-879d-ee41632d9bdd
if compare_stan
	stan_timing = DataFrame([res7_1.timing])
end

# ╔═╡ Cell order:
# ╠═5ddad239-f869-4cfe-9b48-569ec140f7af
# ╠═7d93cce1-80bf-4373-b386-29bd71214486
# ╠═cdf4e21c-fb51-4b2f-873a-a674fea8dcbc
# ╟─6e0a2cee-9589-4bca-bbf7-a229309069cf
# ╠═201b6f43-6171-4e4b-b21f-1710ae65b980
# ╟─23aa3409-8eba-4d3d-a513-7867fb73d405
# ╠═b4b1ba28-1eb5-4dd1-913e-39e1799896fe
# ╟─76c6dd1a-0539-4b28-b0e3-738ce3563453
# ╠═060f991b-b78b-4822-acd9-2e28f1550e62
# ╟─948f886c-a425-4b81-9d12-ce92b962fe8c
# ╠═73cc685d-7acb-44ee-8b46-acf23df3b826
# ╠═b14b2729-22a7-4494-afd0-39c31377868c
# ╠═e9b79211-caa5-48ca-919b-2fe9f3c805e5
# ╠═489a709d-2723-43bf-a836-e09818bda669
# ╟─cb7d2008-8336-4972-b113-1d282f9888f7
# ╠═47ad9390-e0c7-41b1-8c38-3d70f85da59f
# ╟─57e49b03-a198-49b5-89af-b98f52898df2
# ╠═0f2e1d17-a38e-4a73-a939-98a2cf11951b
# ╠═6a3a47b3-f7d9-4d91-bc85-c1259eab5f2c
# ╠═7b6eebc5-e743-4070-8d15-7ba0eefb1575
# ╠═8c6731ec-8938-4225-975e-691b95cc23e2
# ╠═196179e0-05d5-4f3e-879d-ee41632d9bdd
