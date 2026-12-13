module TestMOI

using Test
import JuMP
import MathOptInterface as MOI
import NLPModelsIpopt
import NLPModelsJuMP
import NLPModelsModifiers
import Percival
import SolverCore

# Percival needs Hessian-vector products for its subproblems. Without general
# constraints, `percival` calls `tron` on the original model directly.
function _subproblem_modifier(subproblem)
  model = subproblem isa Percival.AugLagModel ? subproblem.model : subproblem
  if model.meta.hprod_available
    return subproblem
  end
  return NLPModelsModifiers.LBFGSModel(subproblem)
end

function test_runtests()
  model = MOI.instantiate(NLPModelsJuMP.Optimizer, with_bridge_type = Float64)
  MOI.set(model, MOI.RawOptimizerAttribute("solver"), Percival.percival)
  MOI.set(model, MOI.RawOptimizerAttribute("subproblem_modifier"), _subproblem_modifier)
  MOI.set(model, MOI.Silent(), true) # comment this to enable output
  config = MOI.Test.Config(
    atol = 1e-2,
    optimal_status = MOI.LOCALLY_SOLVED,
    exclude = Any[
      MOI.ConstraintBasisStatus,
      MOI.VariableBasisStatus,
      MOI.ConstraintName,
      MOI.VariableName,
      MOI.ObjectiveBound,
      MOI.SolverVersion,
      MOI.DualObjectiveValue,
      MOI.ConstraintDual, # Percival does not return variable bound multipliers.
    ],
  )
  MOI.Test.runtests(
    model,
    config,
    exclude = [
      # Infeasibility and unboundedness are not detected: SLOW_PROGRESS
      r"test_conic_NormInfinityCone_INFEASIBLE$",
      r"test_conic_NormOneCone_INFEASIBLE$",
      r"test_conic_linear_INFEASIBLE$",
      r"test_conic_linear_INFEASIBLE_2$",
      r"test_linear_DUAL_INFEASIBLE$",
      r"test_linear_INFEASIBLE$",
      r"test_linear_INFEASIBLE_2$",
      # Infeasibility and unboundedness are not detected: ITERATION_LIMIT
      r"test_linear_DUAL_INFEASIBLE_2$",
      r"test_solve_TerminationStatus_DUAL_INFEASIBLE$",
      # SLOW_PROGRESS
      r"test_quadratic_SecondOrderCone_basic$",
      # ITERATION_LIMIT
      r"test_nonlinear_expression_hs109$",
      # LOCALLY_INFEASIBLE
      r"test_quadratic_nonconvex_constraint_basic$",
      # SlackModel does not support free constraints `-Inf <= c(x) <= Inf`
      r"test_linear_open_intervals$",
    ],
  )
  return
end

function _ipopt(nlp; verbose)
  return NLPModelsIpopt.ipopt(nlp; print_level = 0, fixed_variable_treatment = "make_constraint")
end

function test_constraint_duals()
  for sense in (MOI.MIN_SENSE, MOI.MAX_SENSE)
    model = JuMP.Model(NLPModelsJuMP.Optimizer)
    JuMP.set_optimizer_attribute(model, "solver", _ipopt)
    JuMP.@variable(model, x[1:11])
    lower = JuMP.@constraint(model, 2x[1] >= 2)
    upper = JuMP.@constraint(model, 3x[2] <= 6)
    vector = JuMP.@constraint(model, [2x[3], 3x[4]] in MOI.Nonnegatives(2))
    quadratic = JuMP.@constraint(model, x[5]^2 <= 1)
    quadratic2 = JuMP.@constraint(model, x[11]^2 <= 1)
    nonlinear = JuMP.@constraint(model, exp(x[6]) <= exp(1))
    JuMP.set_lower_bound(x[7], 0.0)
    JuMP.set_upper_bound(x[8], 2.0)
    interval = JuMP.@constraint(model, x[9] in MOI.Interval(0.0, 3.0))
    JuMP.fix(x[10], 1.0)
    weights = [2, -9, 8, 15, -6, -2exp(1), 7, -8, 9, 10, -12]
    f = sum(weights .* x)
    JuMP.set_objective(model, sense, sense == MOI.MIN_SENSE ? f : -f)
    JuMP.optimize!(model)
    @test JuMP.dual_status(model) == MOI.FEASIBLE_POINT
    @test JuMP.dual_status(model; result = 2) == MOI.NO_SOLUTION
    @test JuMP.dual(lower) ≈ 1.0
    @test JuMP.dual(upper) ≈ -3.0
    @test JuMP.dual(vector) ≈ [4.0, 5.0]
    @test JuMP.dual(quadratic) ≈ -3.0 atol = 1e-6
    @test JuMP.dual(quadratic2) ≈ -6.0 atol = 1e-6
    @test JuMP.dual(nonlinear) ≈ -2.0 atol = 1e-6
    @test JuMP.dual(JuMP.LowerBoundRef(x[7])) ≈ 7.0
    @test JuMP.dual(JuMP.UpperBoundRef(x[8])) ≈ -8.0
    @test JuMP.dual(interval) ≈ 9.0
    @test JuMP.dual(JuMP.FixRef(x[10])) ≈ 10.0
  end
end

function test_oracle_duals()
  src = JuMP.Model()
  x, y, z = JuMP.@variable(src, [1:3])
  JuMP.@objective(src, Min, (y - 8)^2 + (x - 4)^2 + (z - 3)^2)
  JuMP.@constraint(src, 2x <= 8)
  oracle = MOI.VectorNonlinearOracle(;
    dimension = 3,
    l = [-Inf, -Inf],
    u = [7.0, 3.0],
    eval_f = (out, u) -> (out .= (u[1]^2 + 3u[2], u[1] + u[3])),
    jacobian_structure = [(1, 1), (1, 2), (2, 1), (2, 3)],
    eval_jacobian = (out, u) -> (out .= (2u[1], 3.0, 1.0, 1.0)),
    hessian_lagrangian_structure = [(1, 1)],
    eval_hessian_lagrangian = (out, u, μ) -> (out[1] = 2μ[1]),
  )
  c = JuMP.@constraint(src, [y, x, z] in oracle)
  opt = NLPModelsJuMP.Optimizer()
  function dual_only(nlp; kwargs...)
    stats = SolverCore.GenericExecutionStats(nlp)
    SolverCore.set_constraint_multipliers!(stats, [0.0, 2.0, 4.0])
    return stats
  end
  MOI.set(opt, MOI.RawOptimizerAttribute("solver"), dual_only)
  indices, _ = MOI.optimize!(opt, JuMP.backend(src))
  ci = indices[JuMP.index(c)]
  @test MOI.get(opt, MOI.LagrangeMultiplier(), ci) == [-2.0, -4.0]
  @test_throws MOI.GetAttributeNotAllowed MOI.get(opt, MOI.ConstraintDual(), ci)

  MOI.set(opt, MOI.RawOptimizerAttribute("solver"), _ipopt)
  @test MOI.get(opt, MOI.ResultCount()) == 0
  @test MOI.get(opt, MOI.DualStatus()) == MOI.NO_SOLUTION
  @test_throws MOI.ResultIndexBoundsError MOI.get(opt, MOI.ConstraintDual(), ci)
  indices, _ = MOI.optimize!(opt, JuMP.backend(src))
  ci = indices[JuMP.index(c)]
  @test MOI.get(opt, MOI.ConstraintPrimal(), ci) ≈ [2.0, 1.0, 1.0] atol = 1e-6
  @test MOI.get(opt, MOI.LagrangeMultiplier(), ci) ≈ [-2.0, -4.0] atol = 1e-6
  @test MOI.get(opt, MOI.ConstraintDual(), ci) ≈ [-12.0, -6.0, -4.0] atol = 1e-6
  for attr in (MOI.ConstraintPrimal(), MOI.ConstraintDual(), MOI.LagrangeMultiplier())
    @test_throws MOI.InvalidIndex MOI.get(opt, attr, typeof(ci)(ci.value + 1))
  end
  for attr in (MOI.ConstraintPrimal(2), MOI.ConstraintDual(2), MOI.LagrangeMultiplier(2))
    @test_throws MOI.ResultIndexBoundsError MOI.get(opt, attr, ci)
  end

  MOI.set(opt, MOI.AutomaticDifferentiationBackend(), MOI.Nonlinear.SymbolicMode())
  @test MOI.get(opt, MOI.ResultCount()) == 0
  @test MOI.get(opt, MOI.TerminationStatus()) == MOI.OPTIMIZE_NOT_CALLED
  @test MOI.get(opt, MOI.DualStatus()) == MOI.NO_SOLUTION
  for attr in (MOI.ConstraintPrimal(), MOI.ConstraintDual(), MOI.LagrangeMultiplier())
    @test_throws MOI.ResultIndexBoundsError MOI.get(opt, attr, ci)
  end
end

function test_missing_multipliers()
  src = JuMP.Model()
  x = JuMP.@variable(src, lower_bound = 0)
  c = JuMP.@constraint(src, 2x <= 3)
  opt = NLPModelsJuMP.Optimizer()
  @test MOI.get(opt, MOI.DualStatus()) == MOI.NO_SOLUTION
  for (has_rows, has_bounds, status, expected) in (
    (false, false, :first_order, MOI.NO_SOLUTION),
    (true, false, :first_order, MOI.UNKNOWN_RESULT_STATUS),
    (false, true, :first_order, MOI.UNKNOWN_RESULT_STATUS),
    (true, true, :acceptable, MOI.NEARLY_FEASIBLE_POINT),
    (true, true, :max_iter, MOI.UNKNOWN_RESULT_STATUS),
  )
    function solve(nlp; kwargs...)
      stats = SolverCore.GenericExecutionStats(nlp)
      SolverCore.set_status!(stats, status)
      if has_rows
        SolverCore.set_constraint_multipliers!(stats, [1.0])
      end
      if has_bounds
        SolverCore.set_bounds_multipliers!(stats, [2.0], [0.0])
      end
      return stats
    end
    MOI.set(opt, MOI.RawOptimizerAttribute("solver"), solve)
    indices, _ = MOI.optimize!(opt, JuMP.backend(src))
    ci = indices[JuMP.index(c)]
    lb = indices[JuMP.index(JuMP.LowerBoundRef(x))]
    @test MOI.get(opt, MOI.DualStatus()) == expected
    if has_rows
      @test MOI.get(opt, MOI.ConstraintDual(), ci) == -1.0
    else
      @test_throws MOI.GetAttributeNotAllowed MOI.get(opt, MOI.ConstraintDual(), ci)
    end
    if has_bounds
      @test MOI.get(opt, MOI.ConstraintDual(), lb) == 2.0
    else
      @test_throws MOI.GetAttributeNotAllowed MOI.get(opt, MOI.ConstraintDual(), lb)
    end
  end
  MOI.empty!(opt)
  @test MOI.get(opt, MOI.DualStatus()) == MOI.NO_SOLUTION
end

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

end  # module

TestMOI.runtests()
