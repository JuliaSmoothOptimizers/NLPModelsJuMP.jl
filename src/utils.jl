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

# Sparse matrix in coordinate format
struct COO
  rows::Vector{Int}
  cols::Vector{Int}
  vals::Vector{Float64}
end

struct LinearConstraints
  jacobian::COO
  nnzj::Int
end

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

function _add_quadratic_constraint(model, f::SQF, set)
  # Preserve the NLPModels convention of moving the constant into the bounds.
  f, set = MOI.Utilities.normalize_constant(f, set; allow_modify_function = true)
  if MOI.supports_constraint(model, SQF, typeof(set))
    return MOI.add_constraint(model, f, set)
  end
  return MOI.add_constraint(model, convert(SNF, f), set)
end

function _add_quadratic_constraint(model, f::VQF, set)
  for (row, scalar_set) in _scalar_rows(f, set)
    _add_quadratic_constraint(model, row, scalar_set)
  end
  return
end

# NLPModels exposes the constant Jacobian of the linear rows separately.
function _linear_constraints(src, index_map)
  jacobian = COO(Int[], Int[], Float64[])
  lower, upper = Float64[], Float64[]
  for (F, S) in MOI.get(src, MOI.ListOfConstraintTypesPresent())
    if _linear_rows(F, S)
      _append_linear_constraints!(jacobian, lower, upper, src, index_map, F, S)
    end
  end
  return LinearConstraints(jacobian, length(jacobian.vals)), lower, upper
end

function _append_linear_constraints!(
  jacobian,
  lower,
  upper,
  src,
  index_map,
  ::Type{F},
  ::Type{S},
) where {F, S}
  for (i, ci) in enumerate(MOI.get(src, MOI.ListOfConstraintIndices{F, S}()))
    index_map[ci] = MOI.ConstraintIndex{F, S}(i)
    f = MOI.get(src, MOI.ConstraintFunction(), ci)
    set = MOI.get(src, MOI.ConstraintSet(), ci)
    for (row, scalar_set) in _scalar_rows(f, set)
      bounds = MOI.Interval(scalar_set)
      push!(lower, bounds.lower - row.constant)
      push!(upper, bounds.upper - row.constant)
      for term in row.terms
        push!(jacobian.rows, length(lower))
        push!(jacobian.cols, index_map[term.variable].value)
        push!(jacobian.vals, term.coefficient)
      end
    end
  end
  return
end

_linear_rows(F, S) = (F == SAF && S <: ALS) || (F == VAF && S <: VLS)
_quadratic_rows(F, S) = (F == SQF && S <: ALS) || (F == VQF && S <: VLS)

# NLPModels exposes linear rows separately and moves quadratic constants into the bounds.
_copy_to_backend(::Any) = true
_copy_to_backend(::MOI.AbstractVariableAttribute) = false
_copy_to_backend(::MOI.AbstractConstraintAttribute) = false
_copy_to_backend(::Union{MOI.Name, MOI.ObjectiveFunction, MOI.ObjectiveSense}) = false
_copy_to_backend((F, S)::Tuple{Type, Type}) = !_linear_rows(F, S) && !_quadratic_rows(F, S)

function _jump_backend(model::JuMP.Model)
  legacy = JuMP.nonlinear_model(model)
  if !isnothing(legacy) && !MOI.is_empty(legacy)
    throw(MOI.UnsupportedAttribute(MOI.NLPBlock(), "Use @objective, @constraint, and @expression."))
  end
  return JuMP.backend(model)
end

function _backend_model(src, backend, objective)
  if (VI, MOI.Parameter{Float64}) in MOI.get(src, MOI.ListOfConstraintTypesPresent())
    throw(MOI.UnsupportedConstraint{VI, MOI.Parameter{Float64}}())
  end
  dest = MOI.Nonlinear.model(backend)
  index_map = MOI.copy_to(dest, MOI.Utilities.ModelFilter(_copy_to_backend, src))
  for (F, S) in MOI.get(src, MOI.ListOfConstraintTypesPresent())
    if !_quadratic_rows(F, S)
      continue
    end
    for (i, ci) in enumerate(MOI.get(src, MOI.ListOfConstraintIndices{F, S}()))
      f = MOI.Utilities.map_indices(index_map, MOI.get(src, MOI.ConstraintFunction(), ci))
      result = _add_quadratic_constraint(dest, f, MOI.get(src, MOI.ConstraintSet(), ci))
      index_map[ci] = result isa typeof(ci) ? result : MOI.ConstraintIndex{F, S}(i)
    end
  end
  # NLPModelMeta stores the sense. Evaluate the objective as written, including for maximization.
  MOI.set(dest, MOI.ObjectiveSense(), MOI.MIN_SENSE)
  if !isnothing(objective)
    f = MOI.Utilities.map_indices(index_map, objective)
    MOI.set(dest, MOI.ObjectiveFunction{typeof(f)}(), f)
  end
  return dest, index_map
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
