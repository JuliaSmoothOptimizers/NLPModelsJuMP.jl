using LinearAlgebra

using NLPModels

using JuMP, MathOptInterface
const MOI = MathOptInterface

const VI = MOI.VariableIndex
const SAF = MOI.ScalarAffineFunction{Float64}
const VAF = MOI.VectorAffineFunction{Float64}
const SQF = MOI.ScalarQuadraticFunction{Float64}
const VQF = MOI.VectorQuadraticFunction{Float64}
const SNF = MOI.ScalarNonlinearFunction
const ALS = Union{
  MOI.EqualTo{Float64},
  MOI.GreaterThan{Float64},
  MOI.LessThan{Float64},
  MOI.Interval{Float64},
}
const VLS = Union{MOI.Nonnegatives, MOI.Nonpositives, MOI.Zeros}

"""
    NonLinearStructure

Structure containing Jacobian and Hessian structures of nonlinear constraints:
- nnln: number of nonlinear constraints
- nl_lcon: lower bounds of nonlinear constraints
- nl_ucon: upper bounds of nonlinear constraints
- jac_rows: row indices of the Jacobian in Coordinate format (COO) format
- jac_cols: column indices of the Jacobian in COO format
- nnzj: number of non-zero entries in the Jacobian
- hess_rows: row indices of the Hessian in COO format
- hess_cols: column indices of the Hessian in COO format
- nnzh: number of non-zero entries in the Hessian
"""
struct NonLinearStructure
  nnln::Int
  nl_lcon::Vector{Float64}
  nl_ucon::Vector{Float64}
  jac_rows::Vector{Int}
  jac_cols::Vector{Int}
  nnzj::Int
  hess_rows::Vector{Int}
  hess_cols::Vector{Int}
  nnzh::Int
end

_scalar_rows(f::MOI.AbstractScalarFunction, set) = ((f, set),)

function _scalar_rows(f::MOI.AbstractVectorFunction, set)
  scalar_set = MOI.Utilities.scalar_set_type(typeof(set), Float64)(0.0)
  return ((row, scalar_set) for row in MOI.Utilities.scalarize(f))
end

_quadratic_rows(F, S) = (F == SQF && S <: ALS) || (F == VQF && S <: VLS)

# Restrict MOI's standard bridges to the two quadratic function types.
abstract type _QuadraticBridge{F} <: MOI.Bridges.Constraint.AbstractBridge end

function MOI.supports_constraint(
  ::Type{_QuadraticBridge{F}},
  ::Type{F},
  ::Type{S},
) where {F <: MOI.AbstractFunction, S <: MOI.AbstractSet}
  return _quadratic_rows(F, S)
end

function MOI.Bridges.Constraint.concrete_bridge_type(
  ::Type{_QuadraticBridge{F}},
  ::Type{F},
  ::Type{S},
) where {F <: MOI.AbstractFunction, S <: MOI.AbstractSet}
  bridge =
    F == SQF ? MOI.Bridges.Constraint.ToScalarNonlinearBridge{Float64} :
    MOI.Bridges.Constraint.ScalarizeBridge{Float64}
  return MOI.Bridges.Constraint.concrete_bridge_type(bridge, F, S)
end

function _quadratic_bridges(model)
  scalar = MOI.Bridges.LazyBridgeOptimizer(model)
  MOI.Bridges.add_bridge(scalar, _QuadraticBridge{SQF})
  return MOI.Bridges.Constraint.SingleBridgeOptimizer{_QuadraticBridge{VQF}}(scalar)
end

function _copy_to_backend(model, src)
  needs_bridge = any(MOI.get(src, MOI.ListOfConstraintTypesPresent())) do (F, S)
    return (F == VQF && S <: VLS) || (F == SQF && S <: ALS && !MOI.supports_constraint(model, F, S))
  end
  if !needs_bridge
    return MOI.copy_to(model, src)
  elseif MOI.supports_incremental_interface(model)
    return MOI.copy_to(_quadratic_bridges(model), src)
  end
  # The bridges add rows incrementally. Stage them when the backend requires a bulk copy.
  cache = MOI.Utilities.CachingOptimizer(MOI.default_cache(model, Float64), model)
  index_map = MOI.copy_to(_quadratic_bridges(cache), src)
  MOI.Utilities.attach_optimizer(cache)
  # Native indices belong to the backend. Bridged constraints keep their bridge indices.
  for (ci, mapped) in index_map
    if haskey(cache.model_to_optimizer_map, mapped)
      index_map[ci] = cache.model_to_optimizer_map[mapped]
    end
  end
  return index_map
end

# JuMP materializes legacy nonlinear data in copy_to. Apply the source filter after that step.
struct _FilteredCopy{M, F} <: MOI.ModelLike
  model::M
  filter::F
end

function MOI.copy_to(dest::_FilteredCopy, src::MOI.ModelLike)
  return MOI.copy_to(dest.model, MOI.Utilities.ModelFilter(dest.filter, src))
end

function parser_NL(eval, bounds; hessian, has_objective)
  nnln = length(bounds.lower)
  features = MOI.features_available(eval)
  has_hessian = hessian && :Hess in features
  init_feat = Symbol[]
  if has_objective
    push!(init_feat, :Grad)
  end
  if nnln > 0
    push!(init_feat, :Jac)
  end
  if has_hessian
    push!(init_feat, :Hess)
  end
  if nnln > 0 && :JacVec in features
    push!(init_feat, :JacVec)
  end
  if hessian && :HessVec in features
    push!(init_feat, :HessVec)
  end

  MOI.initialize(eval, init_feat)

  jac = nnln > 0 ? MOI.jacobian_structure(eval) : Tuple{Int, Int}[]
  jac_rows, jac_cols = getindex.(jac, 1), getindex.(jac, 2)
  nnzj = length(jac)

  hess = has_hessian ? MOI.hessian_lagrangian_structure(eval) : Tuple{Int, Int}[]
  # MOI allows either triangle. NLPModels requires the lower triangle.
  hess_rows = [max(i, j) for (i, j) in hess]
  hess_cols = [min(i, j) for (i, j) in hess]
  nnzh = length(hess)
  nlcon = NonLinearStructure(
    nnln,
    bounds.lower,
    bounds.upper,
    jac_rows,
    jac_cols,
    nnzj,
    hess_rows,
    hess_cols,
    nnzh,
  )

  return nlcon
end
