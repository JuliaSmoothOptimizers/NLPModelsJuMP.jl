module TestQuadratic

using Test
using JuMP
import NLPModels
import NLPModelsJuMP
import Percival
import QuadraticModels

# A QP solver for the tests
struct _QPSolver end

(::_QPSolver)(nlp; kwargs...) = Percival.percival(nlp; kwargs...)

NLPModelsJuMP.model_format(::_QPSolver) = NLPModelsJuMP.QuadraticFormat()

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

function _qp(sense = MIN_SENSE)
  model = Model(NLPModelsJuMP.Optimizer)
  set_attribute(model, "solver", _QPSolver())
  set_silent(model)
  @variable(model, x[1:3] >= 0, start = 1.0)
  set_upper_bound(x[3], 4)
  @constraint(model, x[1] + x[2] + x[3] == 3)
  @constraint(model, [x[1] - x[2]] in MOI.Zeros(1))
  @objective(model, sense, 2x[1]^2 + x[1] * x[2] + x[2]^2 + 0.5x[3]^2 - x[1] + 3x[3] + 1)
  return model, x
end

_copy(model) = NLPModelsJuMP.nlp_model(NLPModelsJuMP.QuadraticFormat(), model)[1]

function test_consistency()
  model, x = _qp()
  qp = _copy(model)
  @test qp isa QuadraticModels.QuadraticModel
  nlp = NLPModelsJuMP.MathOptNLPModel(model)
  @test qp.meta.x0 == nlp.meta.x0 == ones(3)
  @test qp.meta.lvar == nlp.meta.lvar
  @test qp.meta.uvar == nlp.meta.uvar
  @test qp.meta.lcon == nlp.meta.lcon
  @test qp.meta.ucon == nlp.meta.ucon
  z = [0.3, -1.2, 2.5]
  y = [1.5, -0.5]
  @test NLPModels.obj(qp, z) ≈ NLPModels.obj(nlp, z)
  @test NLPModels.grad(qp, z) ≈ NLPModels.grad(nlp, z)
  @test NLPModels.cons(qp, z) ≈ NLPModels.cons(nlp, z)
  @test Matrix(NLPModels.jac(qp, z)) ≈ Matrix(NLPModels.jac(nlp, z))
  @test Matrix(NLPModels.hess(qp, z, y)) ≈ Matrix(NLPModels.hess(nlp, z, y))
  return
end

function test_solve()
  model, x = _qp()
  optimize!(model)
  @test termination_status(model) == MOI.LOCALLY_SOLVED
  # With x₁ = x₂ = t and x₃ = 3 - 2t, the objective is 6t² - 13t + 29/2.
  @test value(x[1]) ≈ 13 / 12 atol = 1e-3
  @test value(x[2]) ≈ 13 / 12 atol = 1e-3
  @test value(x[3]) ≈ 5 / 6 atol = 1e-3
  @test objective_value(model) ≈ 179 / 24 atol = 1e-4
  return
end

function test_maximize()
  model, _ = _qp(MAX_SENSE)
  qp = _copy(model)
  @test qp.meta.minimize
  @test NLPModels.obj(qp, ones(3)) ≈ -(2 + 1 + 1 + 0.5 - 1 + 3 + 1)
  set_objective_function(model, -objective_function(model))
  optimize!(model)
  @test termination_status(model) == MOI.LOCALLY_SOLVED
  @test objective_value(model) ≈ -179 / 24 atol = 1e-4
  return
end

function test_feasibility()
  model, x = _qp()
  set_objective_sense(model, FEASIBILITY_SENSE)
  qp = _copy(model)
  @test NLPModels.obj(qp, [0.3, -1.2, 2.5]) == 0
  return
end

function test_unsupported()
  model, x = _qp()
  @constraint(model, x[1]^2 <= 1)
  @test_throws ErrorException("`QuadraticFormat` only supports linear constraints.") optimize!(
    model,
  )
  model, x = _qp()
  @objective(model, Min, exp(x[1]))
  @test_throws ErrorException("`QuadraticFormat` only supports a linear or quadratic objective.") optimize!(
    model,
  )
  return
end

end  # module

TestQuadratic.runtests()
