module TestADBackend

using Test
import JuMP
import MathOptInterface as MOI
import NLPModels
import NLPModelsJuMP
import Percival

mutable struct CustomAD <: MOI.Nonlinear.AbstractAutomaticDifferentiation
  models::Vector{MOI.Nonlinear.Model}
  model_calls::Int
end

CustomAD() = CustomAD(MOI.Nonlinear.Model[], 0)

function MOI.Nonlinear.model(backend::CustomAD)
  backend.model_calls += 1
  return MOI.Nonlinear.ModelWithOracles(MOI.Nonlinear.ModelWithQuad(MOI.Nonlinear.Model()))
end

function MOI.Nonlinear.Evaluator(
  model::MOI.Nonlinear.Model,
  backend::CustomAD,
  vars::Vector{MOI.VariableIndex},
)
  push!(backend.models, model)
  return MOI.Nonlinear.Evaluator(model, MOI.Nonlinear.SparseReverseMode(), vars)
end

@testset "Custom AD backend" begin
  src = JuMP.Model()
  unused = JuMP.@variable(src)
  x = JuMP.@variable(src)
  JuMP.delete(src, unused)
  JuMP.set_start_value(x, 1.5)
  JuMP.@operator(src, op_square, 1, x -> x^2)
  JuMP.@objective(src, Min, op_square(x - 2))
  JuMP.@constraint(src, exp(x) == exp(2))

  opt = NLPModelsJuMP.Optimizer()
  attr = MOI.AutomaticDifferentiationBackend()
  default = MOI.Nonlinear.SparseReverseMode()
  @test MOI.supports(opt, attr)
  @test MOI.get(opt, attr) === default
  @test MOI.is_empty(opt)
  MOI.set(opt, MOI.RawOptimizerAttribute("solver"), Percival.PercivalSolver)
  MOI.set(opt, MOI.Silent(), true)
  MOI.copy_to(opt, JuMP.backend(src))
  default_evaluator = opt.nlp.eval

  backend = CustomAD()
  MOI.set(opt, attr, backend)
  @test MOI.get(opt, attr) === backend
  @test opt.nlp.eval === default_evaluator
  for _ = 1:2
    @test MOI.supports(opt, MOI.ObjectiveFunction{MOI.ScalarNonlinearFunction}())
    @test !MOI.supports(opt, MOI.NLPBlock())
    @test MOI.supports_constraint(opt, MOI.ScalarNonlinearFunction, MOI.LessThan{Float64})
    @test MOI.supports_constraint(opt, MOI.VectorAffineFunction{Float64}, MOI.Nonnegatives)
  end
  @test backend.model_calls == 1
  index_map = MOI.copy_to(opt, JuMP.backend(src))
  @test !MOI.is_empty(opt)
  @test backend.model_calls == 1
  @test typeof(opt.nlp.eval) != typeof(default_evaluator)
  @test length(backend.models) == 1
  @test NLPModels.obj(opt.nlp, [1.0]) ≈ 1.0
  @test NLPModels.grad(opt.nlp, [1.0]) ≈ [-2.0]
  @test NLPModels.cons(opt.nlp, [1.0]) ≈ [exp(1.0) - exp(2.0)]
  @test Matrix(NLPModels.jac(opt.nlp, [1.0])) ≈ fill(exp(1.0), 1, 1)
  MOI.optimize!(opt)
  variable = index_map[JuMP.index(x)]
  @test MOI.get(opt, MOI.VariablePrimal(), variable) ≈ 2.0 atol = 1e-4

  first_nlp = opt.nlp
  JuMP.@objective(src, Min, 3x)
  MOI.copy_to(opt, JuMP.backend(src))
  @test backend.model_calls == 2
  @test NLPModels.obj(opt.nlp, [1.0]) == 3.0
  @test NLPModels.obj(first_nlp, [1.0]) == 1.0
  MOI.empty!(opt)
  @test MOI.is_empty(opt)
  @test MOI.get(opt, attr) === backend
end

@testset "Direct construction and legacy NLP blocks" begin
  src = JuMP.Model()
  x = JuMP.@variable(src)
  JuMP.@objective(src, Min, x)
  backend = CustomAD()
  nlp = NLPModelsJuMP.MathOptNLPModel(src; backend)
  @test length(backend.models) == 1
  @test NLPModels.grad(nlp, [1.0]) == [1.0]

  JuMP.@NLobjective(src, Min, x^3)
  @test MOI.NLPBlock() ∉ MOI.get(JuMP.backend(src), MOI.ListOfModelAttributesSet())
  @test !MOI.supports(NLPModelsJuMP.Optimizer(), MOI.NLPBlock())
  @test_throws MOI.UnsupportedAttribute{MOI.NLPBlock} NLPModelsJuMP.MathOptNLPModel(src; backend)
  @test MOI.get(JuMP.backend(src), MOI.NLPBlock()).has_objective
  @test_throws MOI.UnsupportedAttribute{MOI.NLPBlock} NLPModelsJuMP.MathOptNLPModel(
    JuMP.backend(src);
    backend,
  )

  direct = JuMP.direct_model(MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Float64}()))
  y = JuMP.@variable(direct)
  JuMP.@NLconstraint(direct, sin(y) >= 0)
  @test MOI.NLPBlock() ∉ MOI.get(JuMP.backend(direct), MOI.ListOfModelAttributesSet())
  @test_throws MOI.UnsupportedAttribute{MOI.NLPBlock} NLPModelsJuMP.MathOptNLSModel(direct, [y])
  @test length(MOI.get(JuMP.backend(direct), MOI.NLPBlock()).constraint_bounds) == 1
end

@testset "Unconstrained objective and sense" begin
  model = JuMP.Model()
  x = JuMP.@variable(model)
  JuMP.@objective(model, Max, 5 - (x - 3)^4)
  backend = CustomAD()
  nlp = NLPModelsJuMP.MathOptNLPModel(model; backend)
  @test length(backend.models) == 1
  @test !nlp.meta.minimize
  @test NLPModels.obj(nlp, [2.0]) == 4.0
  @test NLPModels.grad(nlp, [2.0]) == [4.0]
  @test NLPModels.hprod(nlp, [2.0], [1.0]) == [-12.0]
  nls = NLPModelsJuMP.MathOptNLSModel(model, [sin(x)]; backend = MOI.Nonlinear.SymbolicMode())
  @test NLPModels.obj(nls, [2.0]) ≈ sin(2.0)^2 / 2
  JuMP.set_objective_sense(model, MOI.FEASIBILITY_SENSE)
  feas = NLPModelsJuMP.MathOptNLPModel(model; backend)
  @test NLPModels.obj(feas, [2.0]) == 0.0
  @test NLPModels.grad(feas, [2.0]) == [0.0]
  # MOI allows setting an objective function while the sense is still feasibility.
  JuMP.set_objective_function(model, sin(x))
  feas = NLPModelsJuMP.MathOptNLPModel(model; backend)
  @test feas.meta.islp
  @test NLPModels.obj(feas, [2.0]) == 0.0
end

@testset "Backend derivative capabilities" begin
  src = JuMP.Model()
  x = JuMP.@variable(src)
  JuMP.@objective(src, Max, sin(x))
  JuMP.@constraint(src, exp(x) >= 1)
  nlp = NLPModelsJuMP.MathOptNLPModel(src; backend = MOI.Nonlinear.SymbolicMode())
  @test !nlp.meta.minimize
  @test NLPModels.obj(nlp, [1.0]) ≈ sin(1.0)
  @test nlp.meta.hess_available
  @test !nlp.meta.hprod_available
  @test !nlp.meta.jprod_available
  @test !nlp.meta.jtprod_available
  @test Matrix(NLPModels.hess(nlp, [1.0])) ≈ fill(-sin(1.0), 1, 1)
end

@testset "Least squares with nonlinear constraints" begin
  src = JuMP.Model()
  x = JuMP.@variable(src)
  JuMP.@constraint(src, sin(x) == 0)
  nls = NLPModelsJuMP.MathOptNLSModel(src, [x])
  @test NLPModels.residual(nls, [1.0]) == [1.0]
  @test NLPModels.cons(nls, [1.0]) ≈ [sin(1.0)]
end

@testset "Least-squares residuals use the selected backend" begin
  model = JuMP.Model()
  unused = JuMP.@variable(model)
  x = JuMP.@variable(model)
  JuMP.delete(model, unused)
  JuMP.@objective(model, Max, 3x)
  JuMP.@operator(model, op_cube, 1, t -> t^3)
  # Mix row types so that the backend stores the quadratic before the cubic.
  backend = CustomAD()
  nls = NLPModelsJuMP.MathOptNLSModel(model, Any[op_cube(x), x ^ 2 + 1, x - 1]; backend)
  @test length(backend.models) == 2
  @test JuMP.objective_sense(model) == MOI.MAX_SENSE
  @test JuMP.coefficient(JuMP.objective_function(model), x) == 3.0
  @test nls.meta.minimize
  @test nls.nls_meta.lin == [1]
  F, J, H = [1.0, 8.0, 5.0], [1.0, 12.0, 4.0], [0.0, 12.0, 2.0]
  @test NLPModels.residual(nls, [2.0]) == F
  @test vec(Matrix(NLPModels.jac_residual(nls, [2.0]))) == J
  @test NLPModels.jprod_residual(nls, [2.0], [2.0]) == 2J
  @test NLPModels.jtprod_residual(nls, [2.0], F) == [sum(J .* F)]
  @test Matrix(NLPModels.hess_residual(nls, [2.0], F)) == fill(sum(H .* F), 1, 1)
  for i in eachindex(H)
    @test NLPModels.hprod_residual(nls, [2.0], i, [3.0]) == [3H[i]]
  end
  @test NLPModels.obj(nls, [2.0]) == sum(abs2, F) / 2
  @test NLPModels.grad(nls, [2.0]) == [sum(J .* F)]
  @test NLPModels.hprod(nls, [2.0], [1.0]) == [sum(J .^ 2 + F .* H)]
end

@testset "Linear constraint layer with a custom backend" begin
  src = JuMP.Model()
  unused = JuMP.@variable(src)
  x, y = JuMP.@variable(src, [1:2])
  JuMP.delete(src, unused)
  interval = JuMP.@constraint(src, 2 <= x - y <= 4)
  vector = JuMP.@constraint(src, [2x + 3, 5 - y] in MOI.Nonnegatives(2))
  JuMP.@constraint(src, sin(x) <= 0)

  backend = CustomAD()
  opt = NLPModelsJuMP.Optimizer()
  MOI.set(opt, MOI.AutomaticDifferentiationBackend(), backend)
  MOI.set(opt, MOI.RawOptimizerAttribute("solver"), identity)
  @test opt.model isa NLPModelsJuMP.ModelWithLin
  index_map = MOI.copy_to(opt, JuMP.backend(src))
  @test backend.model_calls == 1
  @test length(backend.models) == 1
  @test index_map[JuMP.index(x)] == MOI.VariableIndex(1)
  @test index_map[JuMP.index(interval)] isa typeof(JuMP.index(interval))
  @test index_map[JuMP.index(vector)] isa typeof(JuMP.index(vector))
  @test length(MOI.Utilities.constraint_bounds(opt.model.inner).lower) == 1
  nlp = opt.nlp
  @test nlp.meta.lin == [1, 2, 3]
  # The source may list the scalar and vector constraint types in either order.
  p = sortperm(nlp.meta.lcon[nlp.meta.lin])
  @test nlp.meta.lcon[p] == [-5.0, -3.0, 2.0]
  @test nlp.meta.ucon[p] == [Inf, Inf, 4.0]
  @test NLPModels.cons_lin(nlp, [2.0, 3.0])[p] == [-3.0, 4.0, -1.0]
  @test Matrix(NLPModels.jac_lin(nlp, [2.0, 3.0]))[p, :] == [0 -1; 2 0; 1 -1]
  @test NLPModels.cons_nln(nlp, [2.0, 3.0]) ≈ [sin(2.0)]
end

@testset "Quadratic rows in the backend evaluator" begin
  for least_squares in (false, true)
    src = JuMP.Model()
    x, y = JuMP.@variable(src, [1:2])
    JuMP.@constraint(src, x + y == 5)
    JuMP.@constraint(src, [x * y + 3, x^2 - 4] in MOI.Nonnegatives(2))
    oracle = MOI.VectorNonlinearOracle(;
      dimension = 1,
      l = [-1.0],
      u = [1.0],
      eval_f = (ret, u) -> (ret[1] = u[1]^2),
      jacobian_structure = [(1, 1)],
      eval_jacobian = (ret, u) -> (ret[1] = 2u[1]),
      hessian_lagrangian_structure = [(1, 1)],
      eval_hessian_lagrangian = (ret, u, μ) -> (ret[1] = 2μ[1]),
    )
    JuMP.@constraint(src, [y] in oracle)
    JuMP.@constraint(src, sin(x) <= 0)
    if least_squares
      nlp = NLPModelsJuMP.MathOptNLSModel(src, [x^2])
      objective_hessian = 24.0
    else
      JuMP.@objective(src, Min, x^3)
      nlp = NLPModelsJuMP.MathOptNLPModel(src)
      @test length(nlp.eval.model) == 2
      objective_hessian = 12.0
    end
    u, v = [2.0, 3.0], [4.0, -1.0]
    c = [5.0, 6.0, 4.0, 9.0, sin(2.0)]
    J = [1.0 1.0; 3.0 2.0; 4.0 0.0; 0.0 6.0; cos(2.0) 0.0]
    μ = [1.0, 2.0, 3.0, 4.0, 5.0]
    H = [objective_hessian + 6 - 5sin(2.0) 2.0; 2.0 8.0]
    @test nlp.meta.lcon == [5.0, -3.0, 4.0, -1.0, -Inf]
    @test nlp.meta.ucon == [5.0, Inf, Inf, 1.0, 0.0]
    @test NLPModels.cons(nlp, u) ≈ c
    @test NLPModels.cons_lin(nlp, u) ≈ c[1:1]
    @test NLPModels.cons_nln(nlp, u) ≈ c[2:end]
    @test NLPModels.jac(nlp, u) ≈ J
    @test NLPModels.jac_lin(nlp, u) ≈ J[1:1, :]
    @test NLPModels.jac_nln(nlp, u) ≈ J[2:end, :]
    @test NLPModels.jprod(nlp, u, v) ≈ J * v
    @test NLPModels.jprod_lin(nlp, u, v) ≈ J[1:1, :] * v
    @test NLPModels.jprod_nln(nlp, u, v) ≈ J[2:end, :] * v
    @test NLPModels.jtprod(nlp, u, μ) ≈ J' * μ
    @test NLPModels.jtprod_lin(nlp, u, μ[1:1]) ≈ J[1:1, :]' * μ[1:1]
    @test NLPModels.jtprod_nln(nlp, u, μ[2:end]) ≈ J[2:end, :]' * μ[2:end]
    rows, cols = NLPModels.hess_structure(nlp)
    @test all(rows .>= cols)
    @test Matrix(NLPModels.hess(nlp, u, μ)) ≈ H
    @test NLPModels.hprod(nlp, u, μ, v) ≈ H * v
    H_obj = [objective_hessian 0.0; 0.0 0.0]
    @test Matrix(NLPModels.hess(nlp, u)) ≈ H_obj
    @test NLPModels.hprod(nlp, u, v) ≈ H_obj * v
    if !least_squares
      @test Matrix(NLPModels.jth_hess(nlp, u, 2)) ≈ [0.0 1.0; 1.0 0.0]
      @test NLPModels.jth_hprod(nlp, u, v, 2) ≈ reverse(v)
      @test Matrix(NLPModels.jth_hess(nlp, u, 4)) ≈ [0.0 0.0; 0.0 2.0]
      @test NLPModels.ghjvprod(nlp, u, u, v) ≈ [0.0, 10.0, 16.0, -6.0, -8sin(2.0)]
    end
  end
end

@testset "Vector oracle with first derivatives only" begin
  src = JuMP.Model()
  unused = JuMP.@variable(src)
  x, y = JuMP.@variable(src, [1:2])
  JuMP.delete(src, unused)
  oracle = MOI.VectorNonlinearOracle(;
    dimension = 2,
    l = [-Inf, 0.0],
    u = [3.0, Inf],
    eval_f = (ret, u) -> (ret .= [u[1] * u[2], u[1]^2]),
    jacobian_structure = [(1, 1), (1, 2), (2, 1)],
    eval_jacobian = (ret, u) -> (ret .= [u[2], u[1], 2u[1]]),
  )
  c = JuMP.@constraint(src, [y, x] in oracle)
  opt = NLPModelsJuMP.Optimizer()
  @test MOI.supports_constraint(opt, MOI.VectorOfVariables, typeof(oracle))
  MOI.set(opt, MOI.AutomaticDifferentiationBackend(), CustomAD())
  MOI.set(opt, MOI.RawOptimizerAttribute("solver"), identity)
  index_map = MOI.copy_to(opt, JuMP.backend(src))
  @test MOI.is_valid(opt.nlp.eval.model, index_map[JuMP.index(c)])
  u, v = [2.0, 3.0], [1.0, -2.0]
  J = [3.0 2.0; 0.0 6.0]
  for nlp in (opt.nlp, NLPModelsJuMP.MathOptNLSModel(src, [x]))
    @test nlp.meta.lcon == oracle.l
    @test nlp.meta.ucon == oracle.u
    @test NLPModels.cons(nlp, u) == [6.0, 9.0]
    @test NLPModels.jac(nlp, u) == J
    @test NLPModels.jprod(nlp, u, v) == J * v
    @test NLPModels.jtprod(nlp, u, v) == J' * v
    @test !nlp.meta.hess_available
    @test !nlp.meta.hprod_available
  end
end

@testset "Quadratic objective and vector quadratic constraints" begin
  src = JuMP.Model()
  unused = JuMP.@variable(src)
  x = JuMP.@variable(src)
  JuMP.delete(src, unused)
  JuMP.@objective(src, Min, x^2)
  JuMP.@constraint(src, [2x^2 + 3] in MOI.Nonpositives(1))
  JuMP.@constraint(src, [x^2 - 4] in MOI.Zeros(1))
  backend = CustomAD()
  nlp = NLPModelsJuMP.MathOptNLPModel(JuMP.backend(src); backend)
  @test length(backend.models) == 1
  # MOI can return the two constraint types in either order.
  eq = only(findall(==(4.0), nlp.meta.lcon))
  le = 3 - eq
  @test nlp.meta.ucon[le] == -3
  @test NLPModels.cons(nlp, [2.0])[[eq, le]] == [4, 8]
  μ = zeros(2)
  μ[eq], μ[le] = 2, 3
  @test Matrix(NLPModels.hess(nlp, [2.0], μ)) == fill(18, 1, 1)
  @test NLPModels.hprod(nlp, [2.0], μ, [3.0]) == [54]
end

@testset "Native scalar quadratic constraints in the filtered copy" begin
  src = MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Float64}())
  x = MOI.add_variable(src)
  f = 2.0 * x * x + 1.0
  ci = MOI.add_constraint(src, f, MOI.Interval(3.0, 5.0))
  MOI.set(src, MOI.ConstraintDualStart(), ci, 0.25)
  opt = NLPModelsJuMP.Optimizer()
  MOI.set(opt, MOI.RawOptimizerAttribute("solver"), identity)
  index_map = MOI.copy_to(opt, src)
  inner = opt.model.inner
  @test MOI.is_valid(inner, index_map[ci])
  @test MOI.get(inner, MOI.ConstraintDualStart(), index_map[ci]) == 0.25
  @test MOI.get(inner, MOI.ConstraintFunction(), index_map[ci]).constant == 1.0
  # A backend that accepts primal starts receives them in the same coordinates.
  MOI.set(src, MOI.ConstraintPrimalStart(), ci, 5.0)
  dest = MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Float64}())
  mapped = NLPModelsJuMP._copy_to_backend(dest, src)
  @test MOI.get(dest, MOI.ConstraintPrimalStart(), mapped[ci]) == 5.0
  @test opt.nlp.meta.lcon == [3.0]
  @test opt.nlp.meta.ucon == [5.0]
  @test NLPModels.cons(opt.nlp, [3.0]) == [19.0]
end

# This backend assigns different indices from the intermediate cache and only accepts a bulk copy.
struct CopyOnlyModel{M} <: MOI.ModelLike
  inner::M
end

MOI.empty!(model::CopyOnlyModel) = MOI.empty!(model.inner)
MOI.is_empty(model::CopyOnlyModel) = MOI.is_empty(model.inner)
MOI.copy_to(model::CopyOnlyModel, src::MOI.ModelLike) = MOI.copy_to(model.inner, src)

function MOI.supports_constraint(
  model::CopyOnlyModel,
  F::Type{<:MOI.AbstractFunction},
  S::Type{<:MOI.AbstractSet},
)
  return MOI.supports_constraint(model.inner, F, S)
end

function MOI.supports_constraint(
  ::CopyOnlyModel,
  ::Type{MOI.ScalarQuadraticFunction{Float64}},
  ::Type{MOI.LessThan{Float64}},
)
  return false
end

@testset "Quadratic bridges with a copy-only backend" begin
  src = MOI.Utilities.Model{Float64}()
  x = MOI.add_variable(src)
  bound = MOI.add_constraint(src, x, MOI.LessThan(5.0))
  vector = MOI.add_constraint(src, MOI.Utilities.vectorize([2.0 * x * x + 1.0]), MOI.Zeros(1))
  model = CopyOnlyModel(MOI.Utilities.MockOptimizer(MOI.Utilities.Model{Float64}()))
  index_map = NLPModelsJuMP._copy_to_backend(model, src)
  @test MOI.is_valid(model.inner, index_map[x])
  @test MOI.is_valid(model.inner, index_map[bound])
  @test index_map[vector] isa typeof(vector)
  row = only(
    MOI.get(
      model.inner,
      MOI.ListOfConstraintIndices{MOI.ScalarQuadraticFunction{Float64}, MOI.EqualTo{Float64}}(),
    ),
  )
  @test MOI.get(model.inner, MOI.ConstraintSet(), row) == MOI.EqualTo(-1.0)
end

@testset "Copy a quadratic row as a nonlinear constraint" begin
  src = MOI.Utilities.Model{Float64}()
  x = MOI.add_variable(src)
  ci = MOI.add_constraint(src, 2.0 * x * x + 1.0, MOI.LessThan(5.0))
  model = CopyOnlyModel(MOI.Utilities.MockOptimizer(MOI.Utilities.Model{Float64}()))
  index_map = NLPModelsJuMP._copy_to_backend(model, src)
  @test index_map[ci] isa typeof(ci)
  row = only(
    MOI.get(
      model.inner,
      MOI.ListOfConstraintIndices{MOI.ScalarNonlinearFunction, MOI.LessThan{Float64}}(),
    ),
  )
  @test MOI.get(model.inner, MOI.ConstraintSet(), row) == MOI.LessThan(5.0)
  f = MOI.get(model.inner, MOI.ConstraintFunction(), row)
  @test MOI.Utilities.eval_variables(_ -> 3.0, model.inner, f) == 19.0
end

end
