"""Wrap the selected AD backend to keep affine constraint rows for the NLPModels linear API."""
struct LinAD{B <: MOI.Nonlinear.AbstractAutomaticDifferentiation} <:
       MOI.Nonlinear.AbstractAutomaticDifferentiation
  inner::B
end

# Sparse matrix in coordinate format.
struct COO
  rows::Vector{Int}
  cols::Vector{Int}
  vals::Vector{Float64}
end

struct LinearConstraints
  jacobian::COO
  bounds::MOI.Utilities.Hyperrectangle{Float64}
  vector_rows::Vector{UnitRange{Int}}
end

LinearConstraints() = LinearConstraints(
  COO(Int[], Int[], Float64[]),
  MOI.Utilities.Hyperrectangle{Float64}(),
  UnitRange{Int}[],
)

"""
A copy destination that stores affine constraint rows separately from the inner
model. NLPModels uses their constant Jacobian directly and asks the inner
backend for an evaluator of the objective and remaining constraints.
"""
mutable struct ModelWithLin{M <: MOI.ModelLike} <: MOI.ModelLike
  inner::M
  lincon::LinearConstraints
end

function MOI.Nonlinear.model(backend::LinAD)
  return ModelWithLin(MOI.Nonlinear.model(backend.inner), LinearConstraints())
end

function MOI.empty!(model::ModelWithLin)
  MOI.empty!(model.inner)
  model.lincon = LinearConstraints()
  return
end

function MOI.is_empty(model::ModelWithLin)
  return isempty(model.lincon.bounds.lower) &&
         isempty(model.lincon.vector_rows) &&
         MOI.is_empty(model.inner)
end

function MOI.supports(model::ModelWithLin, attr::MOI.AbstractModelAttribute)
  return MOI.supports(model.inner, attr)
end

_linear_rows(F, S) = (F == SAF && S <: ALS) || (F == VAF && S <: VLS)

function MOI.supports_constraint(
  model::ModelWithLin,
  F::Type{<:MOI.AbstractFunction},
  S::Type{<:MOI.AbstractSet},
)
  return _linear_rows(F, S) || MOI.supports_constraint(model.inner, F, S)
end

function MOI.Utilities.rows(::ModelWithLin, ci::MOI.ConstraintIndex{SAF, <:ALS})
  return ci.value
end

function MOI.Utilities.rows(model::ModelWithLin, ci::MOI.ConstraintIndex{VAF, <:VLS})
  return model.lincon.vector_rows[ci.value]
end

function MOI.Utilities.rows(model::ModelWithLin, ci::MOI.ConstraintIndex)
  return length(model.lincon.bounds.lower) .+ MOI.Utilities.rows(model.inner, ci)
end

function MOI.copy_to(dest::ModelWithLin, src::MOI.ModelLike)
  keep((F, S)::Tuple{Type, Type}) = !_linear_rows(F, S)
  keep(::Any) = true
  index_map = MOI.copy_to(dest.inner, MOI.Utilities.ModelFilter(keep, src))
  lincon = LinearConstraints()
  for (F, S) in MOI.get(src, MOI.ListOfConstraintTypesPresent())
    if _linear_rows(F, S)
      _append_linear_constraints!(lincon, src, index_map, F, S)
    end
  end
  dest.lincon = lincon
  return index_map
end

function _append_linear_constraints!(lincon, src, index_map, ::Type{F}, ::Type{S}) where {F, S}
  for ci in MOI.get(src, MOI.ListOfConstraintIndices{F, S}())
    first_row = length(lincon.bounds.lower) + 1
    f = MOI.get(src, MOI.ConstraintFunction(), ci)
    set = MOI.get(src, MOI.ConstraintSet(), ci)
    for (row, scalar_set) in _scalar_rows(f, set)
      _append_row!(v -> index_map[v], lincon, row, scalar_set)
    end
    if F == SAF
      index_map[ci] = typeof(ci)(first_row)
    else
      push!(lincon.vector_rows, first_row:length(lincon.bounds.lower))
      index_map[ci] = typeof(ci)(length(lincon.vector_rows))
    end
  end
  return
end

function _append_row!(map_variable, lincon::LinearConstraints, f::SAF, set)
  jacobian, bounds = lincon.jacobian, lincon.bounds
  interval = MOI.Interval(set)
  push!(bounds.lower, interval.lower - f.constant)
  push!(bounds.upper, interval.upper - f.constant)
  i = length(bounds.lower)
  for term in f.terms
    push!(jacobian.rows, i)
    push!(jacobian.cols, map_variable(term.variable).value)
    push!(jacobian.vals, term.coefficient)
  end
  return i
end

function MOI.add_constraint(model::ModelWithLin, f::SAF, set::S) where {S <: ALS}
  for term in f.terms
    MOI.throw_if_not_valid(model.inner, term.variable)
  end
  return MOI.ConstraintIndex{SAF, S}(_append_row!(identity, model.lincon, f, set))
end
