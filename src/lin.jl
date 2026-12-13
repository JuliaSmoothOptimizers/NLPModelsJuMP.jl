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

function MOI.supports_incremental_interface(model::ModelWithLin)
  return MOI.supports_incremental_interface(model.inner)
end

function MOI.copy_to(dest::ModelWithLin, src::MOI.ModelLike)
  return MOI.Utilities.default_copy_to(dest, src)
end

MOI.add_variable(model::ModelWithLin) = MOI.add_variable(model.inner)

function MOI.add_constrained_variable(model::ModelWithLin, set::MOI.AbstractScalarSet)
  return MOI.add_constrained_variable(model.inner, set)
end

function MOI.set(model::ModelWithLin, attr::MOI.AbstractModelAttribute, value)
  return MOI.set(model.inner, attr, value)
end

function MOI.supports(
  model::ModelWithLin,
  attr::MOI.AbstractConstraintAttribute,
  CI::Type{MOI.ConstraintIndex{F, S}},
) where {F, S}
  return !_linear_rows(F, S) && MOI.supports(model.inner, attr, CI)
end

function MOI.set(
  model::ModelWithLin,
  attr::MOI.AbstractConstraintAttribute,
  ci::MOI.ConstraintIndex{F, S},
  value,
) where {F, S}
  if _linear_rows(F, S)
    return MOI.throw_set_error_fallback(model, attr, ci, value)
  end
  return MOI.set(model.inner, attr, ci, value)
end

function MOI.add_constraint(
  model::ModelWithLin,
  f::F,
  set::S,
) where {F <: MOI.AbstractFunction, S <: MOI.AbstractSet}
  if !_linear_rows(F, S)
    return MOI.add_constraint(model.inner, f, set)
  end
  if MOI.output_dimension(f) != MOI.dimension(set)
    throw(DimensionMismatch("The function and set must have the same dimension."))
  end
  for term in f.terms
    x = f isa SAF ? term.variable : term.scalar_term.variable
    MOI.throw_if_not_valid(model.inner, x)
  end
  lincon = model.lincon
  jacobian, bounds = lincon.jacobian, lincon.bounds
  first_row = length(bounds.lower) + 1
  for (row, scalar_set) in _scalar_rows(f, set)
    interval = MOI.Interval(scalar_set)
    push!(bounds.lower, interval.lower - row.constant)
    push!(bounds.upper, interval.upper - row.constant)
    for term in row.terms
      push!(jacobian.rows, length(bounds.lower))
      push!(jacobian.cols, term.variable.value)
      push!(jacobian.vals, term.coefficient)
    end
  end
  if F == SAF
    return MOI.ConstraintIndex{F, S}(first_row)
  end
  push!(lincon.vector_rows, first_row:length(bounds.lower))
  return MOI.ConstraintIndex{F, S}(length(lincon.vector_rows))
end
