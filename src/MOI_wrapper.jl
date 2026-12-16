import SolverCore

"""
    Optimizer()

Set the `"solver"` attribute to a function `solver(nlp; kwargs...)` that solves
`nlp`, a model of the format [`model_format`](@ref)`(solver)`, and returns a
`SolverCore.GenericExecutionStats`, for instance `Percival.percival`.
The other `MOI.RawOptimizerAttribute`s are passed to it as keyword arguments.
Solvers report row multipliers in the NLPModels convention `f + yᵀc` and mark them
as reliable. If bound multipliers are missing at a first-order or acceptable solution,
the first bound-dual query computes and caches them using the primal point, first
derivatives, and row multipliers (if any).

Set `MOI.AutomaticDifferentiationBackend()` to select the backend that the next
`MOI.optimize!` will use for the objective and nonlinear constraints. Setting the
solver or the AD backend clears the previous solution.
"""
mutable struct Optimizer <: MOI.AbstractOptimizer
  options::Dict{String, Any}
  silent::Bool
  stats::Union{Nothing, SolverCore.GenericExecutionStats}
  ad_backend::LinAD
  model::ModelWithLin
  dual_status::MOI.ResultStatusCode
  # The first bound-dual query replaces the pending NLP with its lower and upper multipliers.
  bound_multipliers::Union{Nothing, AbstractNLPModel, Tuple{AbstractVector, AbstractVector}}
  function Optimizer()
    backend = LinAD(MOI.Nonlinear.SparseReverseMode())
    return new(
      Dict{String, Any}(),
      false,
      nothing,
      backend,
      MOI.Nonlinear.model(backend),
      MOI.NO_SOLUTION,
      nothing,
    )
  end
end

MOI.supports(::Optimizer, ::MOI.AutomaticDifferentiationBackend) = true
MOI.get(optimizer::Optimizer, ::MOI.AutomaticDifferentiationBackend) = optimizer.ad_backend.inner
function MOI.set(
  optimizer::Optimizer,
  ::MOI.AutomaticDifferentiationBackend,
  backend::MOI.Nonlinear.AbstractAutomaticDifferentiation,
)
  ad = LinAD(backend)
  optimizer.model = MOI.Nonlinear.model(ad)
  optimizer.ad_backend = ad
  MOI.empty!(optimizer)
  return
end

function MOI.get(optimizer::Optimizer, attr::MOI.ListOfSupportedNonlinearOperators)
  return MOI.get(optimizer.model.inner, attr)
end

function MOI.get(optimizer::Optimizer, ::MOI.SolverName)
  solver = get(optimizer.options, "solver", nothing)
  if isnothing(solver)
    return "NLPModels with unspecified solver"
  end
  name = applicable(nameof, solver) ? nameof(solver) : nameof(typeof(solver))
  return "NLPModels with $name"
end

MOI.is_empty(optimizer::Optimizer) = isnothing(optimizer.stats)

function MOI.empty!(optimizer::Optimizer)
  MOI.empty!(optimizer.model)
  optimizer.stats = nothing
  optimizer.bound_multipliers = nothing
  optimizer.dual_status = MOI.NO_SOLUTION
  return
end

###
### MOI.RawOptimizerAttribute
###

function MOI.set(optimizer::Optimizer, param::MOI.RawOptimizerAttribute, value)
  if param.name == "solver"
    MOI.empty!(optimizer)
  end
  return optimizer.options[param.name] = value
end

function MOI.get(optimizer::Optimizer, param::MOI.RawOptimizerAttribute)
  return optimizer.options[param.name]
end

###
### MOI.Silent
###

MOI.supports(::Optimizer, ::MOI.Silent) = true

function MOI.set(optimizer::Optimizer, ::MOI.Silent, value::Bool)
  optimizer.silent = value
  return
end

MOI.get(optimizer::Optimizer, ::MOI.Silent) = optimizer.silent

###
### MOI.AbstractModelAttribute
###

function MOI.supports(opt::Optimizer, attr::MOI.AbstractModelAttribute)
  return MOI.supports(opt.model, attr)
end

###
### MOI.AbstractVariableAttribute
###

function MOI.supports(::Optimizer, ::MOI.VariablePrimalStart, ::Type{MOI.VariableIndex})
  return true
end

###
### `supports_constraint`
###

function MOI.supports_constraint(
  opt::Optimizer,
  F::Type{<:MOI.AbstractFunction},
  S::Type{<:MOI.AbstractSet},
)
  format = model_format(get(opt.options, "solver", nothing))
  return supports_constraint(format, opt.model, F, S)
end

function MOI.optimize!(dest::Optimizer, src::MOI.ModelLike)
  if !haskey(dest.options, "solver")
    error(
      "No solver specified, use for instance `using Percival; JuMP.set_attribute(model, \"solver\", percival)`",
    )
  end
  MOI.empty!(dest)
  # The solver or AD backend may have changed since the constraints were added.
  for (F, S) in MOI.get(src, MOI.ListOfConstraintTypesPresent())
    if !MOI.supports_constraint(dest, F, S)
      throw(MOI.UnsupportedConstraint{F, S}())
    end
  end
  solver = dest.options["solver"]
  nlp, index_map = nlp_model(model_format(solver), src, dest.model, dest.ad_backend)
  options =
    Dict{Symbol, Any}(Symbol(key) => value for (key, value) in dest.options if key != "solver")
  options[:verbose] = dest.silent ? 0 : 1
  stats = dest.stats = solver(nlp; options...)
  dest.bound_multipliers = _bound_multipliers(nlp, stats)
  dest.dual_status = _dual_status(nlp, stats, !isnothing(dest.bound_multipliers))
  return index_map, false
end

function MOI.get(optimizer::Optimizer, ::MOI.SolveTimeSec)
  return optimizer.stats.elapsed_time
end

function MOI.get(optimizer::Optimizer, ::MOI.RawStatusString)
  return SolverCore.STATUSES[optimizer.stats.status]
end

struct RawStatus <: MOI.AbstractModelAttribute
  name::Symbol
end

MOI.is_set_by_optimize(::RawStatus) = true

function MOI.get(optimizer::Optimizer, attr::RawStatus)
  return getfield(optimizer.stats, attr.name)
end

const TERMINATION_STATUS = Dict(
  :exception => MOI.INTERRUPTED,
  :first_order => MOI.LOCALLY_SOLVED,
  :acceptable => MOI.ALMOST_LOCALLY_SOLVED,
  :infeasible => MOI.LOCALLY_INFEASIBLE,
  :max_eval => MOI.OTHER_LIMIT,
  :max_iter => MOI.ITERATION_LIMIT,
  :max_time => MOI.TIME_LIMIT,
  :neg_pred => MOI.NUMERICAL_ERROR,
  :not_desc => MOI.NUMERICAL_ERROR,
  :small_residual => MOI.NUMERICAL_ERROR,
  :small_step => MOI.SLOW_PROGRESS,
  :stalled => MOI.SLOW_PROGRESS,
  :unbounded => MOI.NORM_LIMIT,
  :unknown => MOI.OPTIMIZE_NOT_CALLED,
  :user => MOI.INTERRUPTED,
)

function MOI.get(optimizer::Optimizer, ::MOI.TerminationStatus)
  if isnothing(optimizer.stats)
    return MOI.OPTIMIZE_NOT_CALLED
  end
  return TERMINATION_STATUS[optimizer.stats.status]
end

function MOI.get(optimizer::Optimizer, attr::MOI.ObjectiveValue)
  MOI.check_result_index_bounds(optimizer, attr)
  if MOI.get(optimizer.model.inner, MOI.ObjectiveSense()) == MOI.MAX_SENSE
    return -optimizer.stats.objective
  end
  return optimizer.stats.objective
end

function MOI.get(optimizer::Optimizer, attr::MOI.PrimalStatus)
  stats = optimizer.stats
  if attr.result_index != 1 || isnothing(stats) || !stats.solution_reliable
    return MOI.NO_SOLUTION
  elseif stats.status == :first_order
    return MOI.FEASIBLE_POINT
  elseif stats.status == :infeasible
    return MOI.INFEASIBLE_POINT
  end
  return MOI.UNKNOWN_RESULT_STATUS
end

function _bound_multipliers(nlp, stats)
  if stats.bounds_multipliers_reliable
    return (stats.multipliers_L, stats.multipliers_U)
  elseif !stats.solution_reliable || !(stats.status in (:first_order, :acceptable))
    return nothing
  elseif !(nlp isa AbstractNLPModel) ||
         !NLPModels.has_bounds(nlp) ||
         !NLPModels.get_grad_available(nlp)
    return nothing
  end
  if NLPModels.get_ncon(nlp) > 0
    has_jacobian = NLPModels.get_jtprod_available(nlp) || NLPModels.get_jac_available(nlp)
    if !stats.multipliers_reliable || !has_jacobian
      return nothing
    end
  end
  return nlp
end

function _dual_status(nlp, stats, has_bound_multipliers)
  if !stats.multipliers_reliable && !has_bound_multipliers
    return MOI.NO_SOLUTION
    # get_ncon(nlp) and has_bounds(nlp) don't work for CCOpt so we
    # call it on `.meta` directly, maybe it's cleaner to fix it in CCOpt
  elseif (!stats.multipliers_reliable && NLPModels.get_ncon(nlp.meta) > 0) ||
         (!has_bound_multipliers && NLPModels.has_bounds(nlp.meta))
    return MOI.UNKNOWN_RESULT_STATUS
  elseif stats.status == :first_order
    return MOI.FEASIBLE_POINT
  elseif stats.status == :acceptable
    return MOI.NEARLY_FEASIBLE_POINT
  end
  return MOI.UNKNOWN_RESULT_STATUS
end

function MOI.get(opt::Optimizer, attr::MOI.DualStatus)
  return attr.result_index == 1 ? opt.dual_status : MOI.NO_SOLUTION
end

function MOI.get(optimizer::Optimizer, attr::MOI.VariablePrimal, vi::MOI.VariableIndex)
  MOI.check_result_index_bounds(optimizer, attr)
  return optimizer.stats.solution[vi.value]
end

MOI.get(optimizer::Optimizer, ::MOI.ResultCount) = isnothing(optimizer.stats) ? 0 : 1

# NLPModels uses f + yᵀc for minimization, so MOI's row duals are -y.
function _row_dual(opt::Optimizer, attr, ci)
  if !opt.stats.multipliers_reliable
    throw(MOI.GetAttributeNotAllowed(attr, "The solver did not return constraint multipliers."))
  end
  return -opt.stats.multipliers[MOI.Utilities.rows(opt.model, ci)]
end

function MOI.get(opt::Optimizer, attr::MOI.ConstraintDual, ci::MOI.ConstraintIndex)
  MOI.check_result_index_bounds(opt, attr)
  return _row_dual(opt, attr, ci)
end

function _recover_bound_multipliers(nlp, stats)
  x = stats.solution
  g = NLPModels.grad(nlp, x)
  if NLPModels.get_ncon(nlp) > 0
    if NLPModels.get_jtprod_available(nlp)
      g .+= NLPModels.jtprod(nlp, x, stats.multipliers)
    else
      g .+= NLPModels.jac(nlp, x)' * stats.multipliers
    end
  end
  # Project the Lagrangian gradient step x - g onto the variable bounds.
  l, u = NLPModels.get_lvar(nlp), NLPModels.get_uvar(nlp)
  return max.(g .- (x .- l), 0), max.((x .- u) .- g, 0)
end

function MOI.get(
  opt::Optimizer,
  attr::MOI.ConstraintDual,
  ci::MOI.ConstraintIndex{VI, S},
) where {S <: ALS}
  MOI.check_result_index_bounds(opt, attr)
  bounds = opt.bound_multipliers
  if isnothing(bounds)
    throw(MOI.GetAttributeNotAllowed(attr, "Variable bound multipliers are unavailable."))
  elseif bounds isa AbstractNLPModel
    bounds = opt.bound_multipliers = _recover_bound_multipliers(bounds, opt.stats)
  end
  lower, upper = bounds
  if S == MOI.GreaterThan{Float64}
    return lower[ci.value]
  elseif S == MOI.LessThan{Float64}
    return -upper[ci.value]
  end
  return lower[ci.value] - upper[ci.value]
end

const _OracleConstraint =
  MOI.ConstraintIndex{MOI.VectorOfVariables, MOI.VectorNonlinearOracle{Float64}}

function MOI.get(opt::Optimizer, attr::MOI.LagrangeMultiplier, ci::_OracleConstraint)
  MOI.check_result_index_bounds(opt, attr)
  MOI.throw_if_not_valid(opt.model.inner, ci)
  return _row_dual(opt, attr, ci)
end

function MOI.get(opt::Optimizer, attr::MOI.ConstraintPrimal, ci::_OracleConstraint)
  MOI.check_result_index_bounds(opt, attr)
  MOI.throw_if_not_valid(opt.model.inner, ci)
  if !opt.stats.solution_reliable
    throw(MOI.GetAttributeNotAllowed(attr, "The solver did not return a primal point."))
  end
  f = MOI.get(opt.model.inner, MOI.ConstraintFunction(), ci)
  return MOI.get.(opt, MOI.VariablePrimal(attr.result_index), f.variables)
end

function MOI.get(opt::Optimizer, attr::MOI.ConstraintDual, ci::_OracleConstraint)
  λ = MOI.get(opt, MOI.LagrangeMultiplier(attr.result_index), ci)
  x = MOI.get(opt, MOI.ConstraintPrimal(attr.result_index), ci)
  set = MOI.get(opt.model.inner, MOI.ConstraintSet(), ci)
  jacobian = zeros(length(set.jacobian_structure))
  set.eval_jacobian(jacobian, x)
  dual = zeros(length(x))
  for ((row, col), value) in zip(set.jacobian_structure, jacobian)
    dual[col] += λ[row] * value
  end
  return dual
end
