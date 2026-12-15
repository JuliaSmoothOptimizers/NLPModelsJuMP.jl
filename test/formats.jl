module TestFormats

using Test
using JuMP
import MathOptInterface as MOI
import NLPModels
import NLPModelsJuMP
import SolverCore

include("ipopt.jl")

NLPModelsJuMP.model_format(::typeof(ipopt)) = NLPModelsJuMP.NLSFormat()

function runtests()
  for name in names(@__MODULE__; all = true)
    if startswith("$(name)", "test_")
      @testset "$(name)" begin
        getfield(@__MODULE__, name)()
      end
    end
  end
  return
end

function test_default_format()
  @test NLPModelsJuMP.model_format(nothing) == NLPModelsJuMP.NLPFormat()
  @test NLPModelsJuMP.model_format(ipopt) == NLPModelsJuMP.NLSFormat()
  return
end

function test_add_rows_after_copy()
  model = Model()
  @variable(model, x, start = 2)
  c = @constraint(model, 3x >= 1)
  ad = NLPModelsJuMP.LinAD(MOI.Nonlinear.SparseReverseMode())
  dest = MOI.Nonlinear.model(ad)
  function add_slack(dest, index_map)
    slack, _ = MOI.add_constrained_variable(dest.inner, MOI.GreaterThan(0.0))
    y = index_map[index(x)]
    f = MOI.ScalarNonlinearFunction(:-, Any[slack, y])
    ci = MOI.add_constraint(dest.inner, f, MOI.EqualTo(0.0))
    @test MOI.Utilities.rows(dest, ci) == 2
    return
  end
  nlp, indices = NLPModelsJuMP.nlp_model(
    NLPModelsJuMP.NLPFormat(),
    JuMP.backend(model),
    dest,
    ad;
    after_copy = add_slack,
  )
  @test MOI.Utilities.rows(dest, indices[index(c)]) == 1
  @test nlp.meta.x0 == [2.0, 0.0]
  @test nlp.meta.lin == [1]
  @test nlp.meta.nln == [2]
  @test NLPModels.cons(nlp, [2.0, 3.0]) == [6.0, 1.0]
  return
end

function bound_solver end
NLPModelsJuMP.model_format(::typeof(bound_solver)) = NLPModelsJuMP.NLSFormat()
NLPModelsJuMP.supports_constraint(::typeof(bound_solver), F, S) = F == MOI.VariableIndex

function test_solver_constraints()
  opt = NLPModelsJuMP.Optimizer()
  solver = MOI.RawOptimizerAttribute("solver")
  S = MOI.GreaterThan{Float64}
  MOI.set(opt, solver, bound_solver)
  @test MOI.supports_constraint(opt, MOI.VariableIndex, S)
  @test !MOI.supports_constraint(opt, MOI.VariableIndex, MOI.Integer)
  @test !MOI.supports_constraint(opt, MOI.ScalarAffineFunction{Float64}, S)
  @test !MOI.supports_constraint(opt, MOI.ScalarNonlinearFunction, S)
  MOI.set(opt, solver, ipopt)
  @test MOI.supports_constraint(opt, MOI.ScalarAffineFunction{Float64}, S)
  @test MOI.supports_constraint(opt, MOI.ScalarNonlinearFunction, S)
  return
end

struct ComplementarityFormat <: NLPModelsJuMP.AbstractFormat end

function complementarity_solver end
NLPModelsJuMP.model_format(::typeof(complementarity_solver)) = ComplementarityFormat()
function NLPModelsJuMP.supports_constraint(
  ::ComplementarityFormat,
  model,
  ::Type{MOI.VectorOfVariables},
  ::Type{MOI.Complements},
)
  return true
end

function test_format_constraints()
  opt = NLPModelsJuMP.Optimizer()
  F, S = MOI.VectorOfVariables, MOI.Complements
  @test !MOI.supports_constraint(opt, F, S)
  MOI.set(opt, MOI.RawOptimizerAttribute("solver"), complementarity_solver)
  @test MOI.supports_constraint(opt, F, S)
  @test MOI.supports_constraint(opt, MOI.VariableIndex, MOI.GreaterThan{Float64})
  MOI.set(opt, MOI.RawOptimizerAttribute("solver"), ipopt)
  @test !MOI.supports_constraint(opt, F, S)
  return
end

# Like RegularizedNLPModel, this format wraps an NLP without a meta field of its own.
struct WrappedFormat <: NLPModelsJuMP.AbstractFormat end

function NLPModelsJuMP.nlp_model(::WrappedFormat, src, dest, backend)
  model, index_map = NLPModelsJuMP.nlp_model(NLPModelsJuMP.NLPFormat(), src, dest, backend)
  return (; model), index_map
end

wrapped_solver(nlp; kwargs...) = SolverCore.GenericExecutionStats(nlp.model)
NLPModelsJuMP.model_format(::typeof(wrapped_solver)) = WrappedFormat()

function test_wrapped_model()
  model = Model(NLPModelsJuMP.Optimizer)
  set_attribute(model, "solver", wrapped_solver)
  @variable(model, x)
  @objective(model, Min, x^2)
  optimize!(model)
  @test dual_status(model) == MOI.NO_SOLUTION
  return
end

function test_partial_multipliers_with_wrapped_metadata()
  # Like MPCCModel, the wrapper exposes NLPModels metadata without subtyping AbstractNLPModel.
  model = (; meta = NLPModels.NLPModelMeta(1))
  stats = (;
    status = :first_order,
    solution_reliable = true,
    multipliers_reliable = true,
    bounds_multipliers_reliable = false,
  )
  bounds = NLPModelsJuMP._bound_multipliers(model, stats)
  @test isnothing(bounds)
  @test NLPModelsJuMP._dual_status(model, stats, !isnothing(bounds)) == MOI.FEASIBLE_POINT
  return
end

function _nls_model()
  model = Model(NLPModelsJuMP.Optimizer)
  set_attribute(model, "solver", ipopt)
  set_silent(model)
  @variable(model, x, start = 0.5)
  @variable(model, y, start = 0.5)
  return model, x, y
end

function test_scalar_sum_of_squares()
  model, x, y = _nls_model()
  @objective(model, Min, (x * y - 2)^2 + (exp(x - 1) - 1)^2)
  nls, _ = NLPModelsJuMP.nlp_model(NLPModelsJuMP.NLSFormat(), model)
  @test nls isa NLPModelsJuMP.MathOptNLSModel
  @test nls.nls_meta.nequ == 2
  z = [0.3, -0.7]
  F = NLPModels.residual(nls, z)
  @test NLPModels.obj(nls, z) ≈ 0.5 * sum(abs2, F)
  @test F ≈ sqrt(2) * [z[1] * z[2] - 2, exp(z[1] - 1) - 1]
  @test NLPModels.grad(nls, z) ≈ NLPModels.jtprod_residual(nls, z, F)
  optimize!(model)
  @test termination_status(model) == MOI.LOCALLY_SOLVED
  @test value(x) ≈ 1 atol = 1e-4
  @test value(y) ≈ 2 atol = 1e-4
  @test objective_value(model) ≈ 0 atol = 1e-8
  return
end

function test_single_square()
  model, x, _ = _nls_model()
  @objective(model, Min, sin(x)^2)
  nls, _ = NLPModelsJuMP.nlp_model(NLPModelsJuMP.NLSFormat(), model)
  @test nls.nls_meta.nequ == 1
  optimize!(model)
  @test value(x) ≈ 0 atol = 1e-4
  return
end

# Mimics `ArrayDiff.ArrayNonlinearFunction`.
struct _ArrayFunction <: MOI.AbstractVectorFunction
  head::Symbol
  args::Vector{Any}
  broadcasted::Bool
end

function test_array_sum_of_squares()
  r = _ArrayFunction(:-, Any[MOI.VariableIndex(1), [1.0, 2.0]], true)
  f = MOI.ScalarNonlinearFunction(:sum, Any[_ArrayFunction(:^, Any[r, 2], true)])
  @test NLPModelsJuMP._squared(f) == Any[r]
  # Matrix power instead of an elementwise square
  f = MOI.ScalarNonlinearFunction(:sum, Any[_ArrayFunction(:^, Any[r, 2], false)])
  @test isnothing(NLPModelsJuMP._squared(f))
  return
end

function test_not_sum_of_squares()
  model, x, y = _nls_model()
  @objective(model, Min, (x * y - 2)^2 + exp(x))
  @test_throws ErrorException(
    "`NLSFormat` requires the minimization of a nonlinear objective of the form `sum(r .^ 2)` or `r₁^2 + r₂^2 + ⋯`.",
  ) optimize!(model)
  # JuMP expands the square of an affine residual into a `QuadExpr`.
  @objective(model, Min, (x - 1)^2 + sin(y)^2)
  @test_throws ErrorException optimize!(model)
  @objective(model, Max, (x * y - 2)^2)
  @test_throws ErrorException optimize!(model)
  return
end

end  # module

TestFormats.runtests()
