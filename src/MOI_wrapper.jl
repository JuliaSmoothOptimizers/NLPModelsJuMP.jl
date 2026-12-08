import SolverCore

"""
    Optimizer()

Set `MOI.AutomaticDifferentiationBackend()` to select the backend that the next
`MOI.copy_to` will use for the objective and nonlinear constraints.
"""
mutable struct Optimizer <: MOI.AbstractOptimizer
  options::Dict{String, Any}
  silent::Bool
  solver
  nlp::Union{Nothing, MathOptNLPModel}
  stats::Union{Nothing, SolverCore.GenericExecutionStats}
  ad_backend::MOI.Nonlinear.AbstractAutomaticDifferentiation
  model::MOI.ModelLike
  function Optimizer()
    backend = MOI.Nonlinear.SparseReverseMode()
    return new(
      Dict{String, Any}(),
      false,
      nothing,
      nothing,
      nothing,
      backend,
      MOI.Nonlinear.model(backend),
    )
  end
end

MOI.supports(::Optimizer, ::MOI.AutomaticDifferentiationBackend) = true
MOI.get(optimizer::Optimizer, ::MOI.AutomaticDifferentiationBackend) = optimizer.ad_backend
function MOI.set(
  optimizer::Optimizer,
  ::MOI.AutomaticDifferentiationBackend,
  backend::MOI.Nonlinear.AbstractAutomaticDifferentiation,
)
  optimizer.model = MOI.Nonlinear.model(backend)
  optimizer.ad_backend = backend
  return
end

# FIXME return the name of the underlying NLPModel solver
MOI.get(::Optimizer, ::MOI.SolverName) = "NLPModels"

MOI.is_empty(optimizer::Optimizer) = isnothing(optimizer.solver) && isnothing(optimizer.nlp)

# A populated model may still be in use by the evaluator from the previous copy.
function _empty_backend_model(opt::Optimizer)
  if MOI.is_empty(opt.model)
    return opt.model
  end
  return MOI.Nonlinear.model(opt.ad_backend)
end

function MOI.empty!(optimizer::Optimizer)
  optimizer.model = _empty_backend_model(optimizer)
  optimizer.solver = nothing
  optimizer.nlp = nothing
  optimizer.stats = nothing
  return
end

###
### MOI.RawOptimizerAttribute
###

function MOI.set(optimizer::Optimizer, param::MOI.RawOptimizerAttribute, value)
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
  # _linear_constraints builds these rows directly for the NLPModels linear constraint API.
  if _linear_rows(F, S)
    return true
  end
  if _quadratic_rows(F, S)
    scalar_set = F == VQF ? MOI.Utilities.scalar_set_type(S, Float64) : S
    return MOI.supports_constraint(opt.model, SQF, scalar_set) ||
           MOI.supports_constraint(opt.model, SNF, scalar_set)
  end
  return MOI.supports_constraint(opt.model, F, S)
end

function MOI.copy_to(dest::Optimizer, src::MOI.ModelLike)
  if !haskey(dest.options, "solver")
    error(
      "No solver specified, use for instance `using Percival; JuMP.set_attribute(model, \"solver\", PercivalSolver)`",
    )
  end
  model = _empty_backend_model(dest)
  nlp, index_map = nlp_model(src; backend = dest.ad_backend, dest = model)
  dest.solver = dest.options["solver"](nlp)
  dest.model = model
  dest.nlp = nlp
  dest.stats = nothing
  return index_map
end

function MOI.optimize!(model::Optimizer)
  options = Dict{Symbol, Any}(
    Symbol(key) => model.options[key] for key in keys(model.options) if key != "solver"
  )
  if model.silent
    options[:verbose] = 0
  else
    options[:verbose] = 1
  end
  model.stats = SolverCore.GenericExecutionStats(model.nlp)
  SolverCore.solve!(model.solver, model.nlp, model.stats; options...)
  return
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
  return optimizer.stats.objective
end

function MOI.get(optimizer::Optimizer, attr::MOI.PrimalStatus)
  if attr.result_index > MOI.get(optimizer, MOI.ResultCount())
    return MOI.NO_SOLUTION
  elseif MOI.get(optimizer, MOI.TerminationStatus()) == MOI.LOCALLY_SOLVED
    return MOI.FEASIBLE_POINT
  else
    # TODO
    return MOI.UNKNOWN_RESULT_STATUS
  end
end

function MOI.get(::Optimizer, ::MOI.DualStatus)
  # TODO
  return MOI.NO_SOLUTION
end

function MOI.get(optimizer::Optimizer, attr::MOI.VariablePrimal, vi::MOI.VariableIndex)
  MOI.check_result_index_bounds(optimizer, attr)
  return optimizer.stats.solution[vi.value]
end

MOI.get(optimizer::Optimizer, ::MOI.ResultCount) = isnothing(optimizer.stats) ? 0 : 1
