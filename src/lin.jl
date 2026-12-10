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
end

LinearConstraints() =
  LinearConstraints(COO(Int[], Int[], Float64[]), MOI.Utilities.Hyperrectangle{Float64}())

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

function MOI.is_empty(model::ModelWithLin)
  return isempty(model.lincon.bounds.lower) && MOI.is_empty(model.inner)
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

function MOI.copy_to(dest::ModelWithLin, src::MOI.ModelLike)
  keep((F, S)::Tuple{Type, Type}) = !_linear_rows(F, S)
  keep(::Any) = true
  index_map = _copy_to_backend(dest.inner, MOI.Utilities.ModelFilter(keep, src))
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
  jacobian, bounds = lincon.jacobian, lincon.bounds
  for (i, ci) in enumerate(MOI.get(src, MOI.ListOfConstraintIndices{F, S}()))
    index_map[ci] = MOI.ConstraintIndex{F, S}(i)
    f = MOI.get(src, MOI.ConstraintFunction(), ci)
    set = MOI.get(src, MOI.ConstraintSet(), ci)
    for (row, scalar_set) in _scalar_rows(f, set)
      interval = MOI.Interval(scalar_set)
      push!(bounds.lower, interval.lower - row.constant)
      push!(bounds.upper, interval.upper - row.constant)
      for term in row.terms
        push!(jacobian.rows, length(bounds.lower))
        push!(jacobian.cols, index_map[term.variable].value)
        push!(jacobian.vals, term.coefficient)
      end
    end
  end
  return
end
