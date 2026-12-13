using JuMP, NLPModels, NLPModelsJuMP, NLPModelsTest
using LinearAlgebra
using Test, Printf

nlp_problems = setdiff(NLPModelsTest.nlp_problems, ["MGH01Feas"])

extra_nlp_problems = ["nohesspb", "hs61", "hs100", "hs219", "quadcon", "operatorspb", "nf"]

nlp_oracle_problems = ["hs10_oracle", "hs14_oracle"]
extra_nlp_oracle_problems = ["hs10_oracle", "hs14_oracle", "hs61_oracle", "hs100_oracle"]

for problem in lowercase.(nlp_problems ∪ extra_nlp_problems)
  include(joinpath("nlp_problems", "$problem.jl"))
end

include("test_moi_nlp_model.jl")
include("test_moi_nls_model.jl")

include("test_moi_nlp_oracle.jl")

include("nlp_consistency.jl")
include("nls_consistency.jl")

include("ad_backend.jl")
include("incremental.jl")
include("MOI_wrapper.jl")
include("formats.jl")
include("quadratic.jl")
