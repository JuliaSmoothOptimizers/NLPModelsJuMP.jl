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
const ORACLE = MOI.VectorNonlinearOracle{Float64}
const LinQuad = Union{VI, SAF, SQF}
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

# Linear rows and objectives are parsed separately and quadratic rows are added
# by `_add_quadratic_constraint`.
_copy_to_backend(::Any) = true
_copy_to_backend(::MOI.AbstractVariableAttribute) = false
_copy_to_backend(::MOI.AbstractConstraintAttribute) = false
function _copy_to_backend(attr::MOI.AbstractModelAttribute)
  return attr isa Union{MOI.UserDefinedFunction, MOI.ObjectiveSense, MOI.ObjectiveFunction{SNF}}
end
function _copy_to_backend((F, S)::Tuple{Type, Type})
  return !_linear_rows(F, S) && !_quadratic_rows(F, S)
end

function _nlp_block(src, backend, index_map; objective = nothing)
  types = MOI.get(src, MOI.ListOfConstraintTypesPresent())
  if (VI, MOI.Parameter{Float64}) in types
    throw(MOI.UnsupportedConstraint{VI, MOI.Parameter{Float64}}())
  end
  has_objective = MOI.get(src, MOI.ObjectiveFunctionType()) <: SNF
  legacy = MOI.get(src, MOI.NLPBlock())
  has_oracles = (MOI.VectorOfVariables, ORACLE) in types
  dest = MOI.Nonlinear.model(backend)
  if !isnothing(legacy)
    if has_oracles
      error("VectorNonlinearOracle constraints cannot be combined with a legacy NLPBlock.")
    end
    has_operators =
      any(attr -> attr isa MOI.UserDefinedFunction, MOI.get(src, MOI.ListOfModelAttributesSet()))
    if has_objective || has_operators || any(t -> first(t) == SNF, types)
      error(
        "Cannot optimize a model which contains the features from " *
        "both the legacy (macros beginning with `@NL`) and new " *
        "(`NonlinearExpr`) nonlinear interfaces. You must use one or " *
        "the other.",
      )
    end
    # The legacy NLPBlock path requires the built-in outer quadratic layer.
    @assert dest isa MOI.Nonlinear.ModelWithQuad
  elseif has_oracles && !MOI.supports_constraint(dest, MOI.VectorOfVariables, ORACLE)
    dest = MOI.Nonlinear.ModelWithOracles(dest)
  end
  keep(attr) = _copy_to_backend(attr) && (isnothing(objective) || !(attr isa MOI.ObjectiveFunction))
  dest_map = MOI.copy_to(dest, MOI.Utilities.ModelFilter(keep, src))
  # NLPModelMeta stores the sense. Its evaluator must return the original objective.
  if MOI.get(dest, MOI.ObjectiveSense()) == MOI.MAX_SENSE
    MOI.set(dest, MOI.ObjectiveSense(), MOI.MIN_SENSE)
  end
  if !isnothing(objective) && (isnothing(legacy) || !legacy.has_objective)
    f = MOI.Utilities.map_indices(dest_map, objective)
    MOI.set(dest, MOI.ObjectiveSense(), MOI.MIN_SENSE)
    MOI.set(dest, MOI.ObjectiveFunction{typeof(f)}(), f)
    has_objective = true
  end
  for (F, S) in types
    if _linear_rows(F, S)
      continue
    end
    for (i, ci) in enumerate(MOI.get(src, MOI.ListOfConstraintIndices{F, S}()))
      if _quadratic_rows(F, S)
        f = MOI.Utilities.map_indices(dest_map, MOI.get(src, MOI.ConstraintFunction(), ci))
        result = _add_quadratic_constraint(dest, f, MOI.get(src, MOI.ConstraintSet(), ci))
        index_map[ci] = result isa typeof(ci) ? result : MOI.ConstraintIndex{F, S}(i)
      else
        index_map[ci] = dest_map[ci]
      end
    end
  end
  vars = [dest_map[x] for x in MOI.get(src, MOI.ListOfVariableIndices())]
  bounds = MOI.Utilities.variable_bounds(dest)
  columns = [x.value for x in vars]
  lvar, uvar = bounds.lower[columns], bounds.upper[columns]
  if isnothing(legacy)
    evaluator = MOI.Nonlinear.Evaluator(dest, backend, vars)
    block = MOI.NLPBlockData(_constraint_bounds(dest, nothing), evaluator, has_objective)
  else
    if legacy.has_objective
      dest.objective_sink = MOI.Nonlinear._INNER
    end
    evaluator = _legacy_evaluator(dest, legacy, backend)
    block = MOI.NLPBlockData(
      _constraint_bounds(dest, legacy),
      evaluator,
      legacy.has_objective || has_objective,
    )
  end
  return block, lvar, uvar
end

"""
    parser_NL(nlp_data; hessian)

Parse nonlinear constraints of an `nlp_data`.

Returns:
- nlcon: NonLinearStructure containing Jacobian and Hessian structures
"""
function parser_NL(nlp_data; hessian::Bool = true)
  bounds = MOI.Utilities.Hyperrectangle(
    Float64[b.lower for b in nlp_data.constraint_bounds],
    Float64[b.upper for b in nlp_data.constraint_bounds],
  )
  return parser_NL(nlp_data.evaluator, bounds; hessian, has_objective = nlp_data.has_objective)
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

"""
    parser_variables(model)

Parse variables informations of a `MOI.ModelLike`.
"""
function parser_variables(model::MOI.ModelLike)
  vars = MOI.get(model, MOI.ListOfVariableIndices())
  nvar = length(vars)
  # Initial solution
  x0 = zeros(nvar)
  has_start = MOI.VariablePrimalStart() in MOI.get(model, MOI.ListOfVariableAttributesSet())

  index_map = MOI.Utilities.IndexMap()
  for (i, vi) in enumerate(vars)
    index_map[vi] = MOI.VariableIndex(i)
  end

  for (i, vi) in enumerate(vars)
    if has_start
      val = MOI.get(model, MOI.VariablePrimalStart(), vi)
      if val !== nothing
        x0[i] = val
      end
    end
  end

  return index_map, nvar, x0
end

function _jump_backend(model::JuMP.Model)
  legacy = JuMP.nonlinear_model(model)
  if !isnothing(legacy) && !MOI.is_empty(legacy)
    throw(MOI.UnsupportedAttribute(MOI.NLPBlock(), "Use @objective, @constraint, and @expression."))
  end
  return JuMP.backend(model)
end

function _nlp_sync!(model::JuMP.Model)
  # With the old `@NL...` macros, the nlp model of the backend is not kept in
  # sync, so re-set it here as in `JuMP.optimize!`
  # If only the new nonlinear interface using `@constraint` and `@objective` is
  # used, `nlp` is `nothing` and we don't have to do anything
  nlp = JuMP.nonlinear_model(model)
  if !isnothing(nlp)
    evaluator = MOI.Nonlinear.Evaluator(
      # `force = true` is needed if there is not NL objective or constraint
      nlp,
      MOI.Nonlinear.SparseReverseMode(),
      JuMP.index.(JuMP.all_variables(model)),
    )
    MOI.set(model, MOI.NLPBlock(), MOI.NLPBlockData(evaluator))
  end
end
