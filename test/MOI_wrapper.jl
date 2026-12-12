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
      # Percival and tron only support minimization problems
      r"test_conic_NormInfinityCone_VectorAffineFunction$",
      r"test_conic_NormInfinityCone_VectorOfVariables$",
      r"test_conic_NormOneCone_VectorAffineFunction$",
      r"test_conic_NormOneCone_VectorOfVariables$",
      r"test_constraint_ScalarAffineFunction_Interval$",
      r"test_constraint_ScalarAffineFunction_LessThan$",
      r"test_constraint_ScalarAffineFunction_duplicate$",
      r"test_constraint_VectorAffineFunction_duplicate$",
      r"test_constraint_qcp_duplicate_diagonal$",
      r"test_constraint_qcp_duplicate_off_diagonal$",
      r"test_infeasible_MAX_SENSE$",
      r"test_infeasible_MAX_SENSE_offset$",
      r"test_infeasible_affine_MAX_SENSE$",
      r"test_infeasible_affine_MAX_SENSE_offset$",
      r"test_linear_HyperRectangle_VectorAffineFunction$",
      r"test_linear_HyperRectangle_VectorOfVariables$",
      r"test_linear_VariablePrimalStart_partial$",
      r"test_linear_add_constraints$",
      r"test_linear_inactive_bounds$",
      r"test_linear_integration$",
      r"test_linear_integration_Interval$",
      r"test_linear_integration_delete_variables$",
      r"test_linear_integration_modification$",
      r"test_linear_variable_open_intervals$",
      r"test_modification_affine_deletion_edge_cases$",
      r"test_modification_coef_scalar_objective$",
      r"test_modification_coef_scalaraffine_lessthan$",
      r"test_modification_const_scalar_objective$",
      r"test_modification_const_vectoraffine_nonpos$",
      r"test_modification_const_vectoraffine_zeros$",
      r"test_modification_func_scalaraffine_lessthan$",
      r"test_modification_multirow_vectoraffine_nonpos$",
      r"test_modification_set_scalaraffine_lessthan$",
      r"test_modification_set_singlevariable_lessthan$",
      r"test_modification_transform_singlevariable_lessthan$",
      r"test_nonlinear_constraint_log$",
      r"test_nonlinear_constraint_scalar_affine_function$",
      r"test_nonlinear_constraint_uminus$",
      r"test_nonlinear_expression_overrides_objective$",
      r"test_nonlinear_quadratic_1$",
      r"test_nonlinear_quadratic_2$",
      r"test_nonlinear_quadratic_3$",
      r"test_nonlinear_quadratic_4$",
      r"test_quadratic_constraint_GreaterThan$",
      r"test_quadratic_constraint_LessThan$",
      r"test_quadratic_constraint_basic$",
      r"test_quadratic_constraint_integration$",
      r"test_quadratic_duplicate_terms$",
      r"test_quadratic_nonconvex_constraint_integration$",
      r"test_quadratic_nonhomogeneous$",
      r"test_unbounded_MAX_SENSE$",
      r"test_unbounded_MAX_SENSE_offset$",
      r"test_variable_solve_with_upperbound$",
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
