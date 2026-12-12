module TestMOI

using Test
import MathOptInterface as MOI
import NLPModelsJuMP
import NLPModelsModifiers
import Percival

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
      # TODO dual not done yet
      MOI.DualObjectiveValue,
      MOI.ConstraintDual,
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
