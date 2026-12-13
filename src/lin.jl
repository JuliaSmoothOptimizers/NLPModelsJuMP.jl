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

struct _AffineConstraint
  set::Union{ALS, VLS}
  rows::UnitRange{Int}
end

struct LinearConstraints <: MOI.ModelLike
  jacobian::COO
  bounds::MOI.Utilities.Hyperrectangle{Float64}
  # The numerical bounds absorb the affine constants. Keep them to recover the MOI functions.
  constants::Vector{Float64}
  constraints::Dict{Tuple{Type, Type}, Vector{_AffineConstraint}}
end

LinearConstraints() = LinearConstraints(
  COO(Int[], Int[], Float64[]),
  MOI.Utilities.Hyperrectangle{Float64}(),
  Float64[],
  Dict(),
)

"""
A model layer that stores affine rows directly in the NLPModels linear Jacobian.
The inner AD model owns the variables, objective, and remaining constraints.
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

MOI.is_empty(model::ModelWithLin) = isempty(model.lincon.constraints) && MOI.is_empty(model.inner)
MOI.supports_incremental_interface(model::ModelWithLin) =
  MOI.supports_incremental_interface(model.inner)

MOI.add_variable(model::ModelWithLin) = MOI.add_variable(model.inner)
MOI.is_valid(model::ModelWithLin, x::VI) = MOI.is_valid(model.inner, x)

function MOI.add_constrained_variable(model::ModelWithLin, set::MOI.AbstractScalarSet)
  return MOI.add_constrained_variable(model.inner, set)
end

function MOI.add_constrained_variables(model::ModelWithLin, set::MOI.AbstractVectorSet)
  return MOI.add_constrained_variables(model.inner, set)
end

function MOI.supports_add_constrained_variable(
  model::ModelWithLin,
  S::Type{<:MOI.AbstractScalarSet},
)
  return MOI.supports_add_constrained_variable(model.inner, S)
end

function MOI.supports_add_constrained_variables(
  model::ModelWithLin,
  S::Type{<:MOI.AbstractVectorSet},
)
  return MOI.supports_add_constrained_variables(model.inner, S)
end

function MOI.supports_add_constrained_variables(model::ModelWithLin, S::Type{MOI.Reals})
  return MOI.supports_add_constrained_variables(model.inner, S)
end

function MOI.supports(model::ModelWithLin, attr::MOI.AbstractVariableAttribute, ::Type{VI})
  return MOI.supports(model.inner, attr, VI)
end

function MOI.get(model::ModelWithLin, attr::MOI.AbstractVariableAttribute, x::VI)
  return MOI.get(model.inner, attr, x)
end

function MOI.set(model::ModelWithLin, attr::MOI.AbstractVariableAttribute, x::VI, value)
  return MOI.set(model.inner, attr, x, value)
end

function MOI.supports(model::ModelWithLin, attr::MOI.AbstractModelAttribute)
  return MOI.supports(model.inner, attr)
end

function MOI.get(
  model::ModelWithLin,
  attr::Union{MOI.AbstractModelAttribute, MOI.ListOfSupportedNonlinearOperators},
)
  return MOI.get(model.inner, attr)
end
MOI.set(model::ModelWithLin, attr::MOI.AbstractModelAttribute, value) =
  MOI.set(model.inner, attr, value)

function MOI.supports_constraint(
  ::LinearConstraints,
  F::Type{<:MOI.AbstractFunction},
  S::Type{<:MOI.AbstractSet},
)
  return (F == SAF && S <: ALS) || (F == VAF && S <: VLS)
end

function _constraint_model(model, ::Type{MOI.ConstraintIndex{F, S}}) where {F, S}
  return MOI.supports_constraint(model.lincon, F, S) ? model.lincon : model.inner
end

function MOI.supports_constraint(
  model::ModelWithLin,
  F::Type{<:MOI.AbstractFunction},
  S::Type{<:MOI.AbstractSet},
)
  return MOI.supports_constraint(model.lincon, F, S) || MOI.supports_constraint(model.inner, F, S)
end

function MOI.add_constraint(
  model::LinearConstraints,
  f::F,
  set::S,
) where {F <: Union{SAF, VAF}, S <: Union{ALS, VLS}}
  if MOI.output_dimension(f) != MOI.dimension(set)
    throw(DimensionMismatch("The function and set must have the same dimension."))
  end
  jacobian, bounds = model.jacobian, model.bounds
  first_row = length(model.constants) + 1
  for (row, scalar_set) in _scalar_rows(f, set)
    interval = MOI.Interval(scalar_set)
    push!(model.constants, row.constant)
    push!(bounds.lower, interval.lower - row.constant)
    push!(bounds.upper, interval.upper - row.constant)
    for term in row.terms
      push!(jacobian.rows, length(model.constants))
      push!(jacobian.cols, term.variable.value)
      push!(jacobian.vals, term.coefficient)
    end
  end
  constraints = get!(Vector{_AffineConstraint}, model.constraints, (F, S))
  push!(constraints, _AffineConstraint(set, first_row:length(model.constants)))
  return MOI.ConstraintIndex{F, S}(length(constraints))
end

function MOI.add_constraint(
  model::ModelWithLin,
  f::F,
  set::S,
) where {F <: MOI.AbstractFunction, S <: MOI.AbstractSet}
  dest = _constraint_model(model, MOI.ConstraintIndex{F, S})
  if dest === model.lincon
    for term in f.terms
      MOI.throw_if_not_valid(model, (f isa SAF ? term : term.scalar_term).variable)
    end
  end
  return MOI.add_constraint(dest, f, set)
end

function MOI.is_valid(model::ModelWithLin, ci::MOI.ConstraintIndex)
  return MOI.is_valid(_constraint_model(model, typeof(ci)), ci)
end

function MOI.is_valid(lincon::LinearConstraints, ci::MOI.ConstraintIndex{F, S}) where {F, S}
  return 1 <= ci.value <= length(get(lincon.constraints, (F, S), ()))
end

function _affine_constraint(lincon::LinearConstraints, ci::MOI.ConstraintIndex{F, S}) where {F, S}
  MOI.throw_if_not_valid(lincon, ci)
  return lincon.constraints[(F, S)][ci.value]
end

function MOI.Utilities.rows(model::ModelWithLin, ci::MOI.ConstraintIndex{SAF, <:ALS})
  return only(_affine_constraint(model.lincon, ci).rows)
end

function MOI.Utilities.rows(model::ModelWithLin, ci::MOI.ConstraintIndex{VAF, <:VLS})
  return _affine_constraint(model.lincon, ci).rows
end

function MOI.Utilities.rows(model::ModelWithLin, ci::MOI.ConstraintIndex)
  return length(model.lincon.constants) .+ MOI.Utilities.rows(model.inner, ci)
end

function MOI.get(model::ModelWithLin, attr::MOI.ListOfConstraintTypesPresent)
  return union(collect(keys(model.lincon.constraints)), MOI.get(model.inner, attr))
end

function MOI.get(
  model::ModelWithLin,
  attr::Union{
    MOI.ListOfConstraintIndices{F, S},
    MOI.NumberOfConstraints{F, S},
    MOI.ListOfConstraintAttributesSet{F, S},
    MOI.ListOfConstraintsWithAttributeSet{F, S},
    MOI.ConstraintBridgingCost{F, S},
  },
) where {F, S}
  return MOI.get(_constraint_model(model, MOI.ConstraintIndex{F, S}), attr)
end

function MOI.get(model::LinearConstraints, ::MOI.ListOfConstraintIndices{F, S}) where {F, S}
  return MOI.ConstraintIndex{F, S}.(1:MOI.get(model, MOI.NumberOfConstraints{F, S}()))
end

function MOI.get(model::LinearConstraints, ::MOI.NumberOfConstraints{F, S}) where {F, S}
  return length(get(model.constraints, (F, S), ()))
end

MOI.get(::LinearConstraints, ::MOI.ListOfConstraintAttributesSet) =
  MOI.AbstractConstraintAttribute[]

function MOI.supports(
  model::ModelWithLin,
  attr::MOI.AbstractConstraintAttribute,
  CI::Type{<:MOI.ConstraintIndex},
)
  return MOI.supports(_constraint_model(model, CI), attr, CI)
end

function MOI.get(
  model::ModelWithLin,
  attr::MOI.AbstractConstraintAttribute,
  ci::MOI.ConstraintIndex,
)
  return MOI.get(_constraint_model(model, typeof(ci)), attr, ci)
end

function MOI.set(
  model::ModelWithLin,
  attr::MOI.AbstractConstraintAttribute,
  ci::MOI.ConstraintIndex,
  value,
)
  return MOI.set(_constraint_model(model, typeof(ci)), attr, ci, value)
end

function _affine_row(model, row)
  J = model.jacobian
  terms = [MOI.ScalarAffineTerm(J.vals[i], VI(J.cols[i])) for i in searchsorted(J.rows, row)]
  return SAF(terms, model.constants[row])
end

function MOI.get(
  model::LinearConstraints,
  ::MOI.ConstraintFunction,
  ci::MOI.ConstraintIndex{SAF, <:ALS},
)
  return _affine_row(model, only(_affine_constraint(model, ci).rows))
end

function MOI.get(
  model::LinearConstraints,
  ::MOI.ConstraintFunction,
  ci::MOI.ConstraintIndex{VAF, <:VLS},
)
  return MOI.Utilities.vectorize([
    _affine_row(model, i) for i in _affine_constraint(model, ci).rows
  ])
end

function MOI.get(model::LinearConstraints, ::MOI.ConstraintSet, ci::MOI.ConstraintIndex)
  return _affine_constraint(model, ci).set
end

function MOI.copy_to(dest::ModelWithLin, src::MOI.ModelLike)
  if MOI.supports_incremental_interface(dest)
    return MOI.Utilities.default_copy_to(dest, src)
  end
  # A backend can support bulk copies without supporting incremental additions.
  keep((F, S)::Tuple{Type, Type}) = !MOI.supports_constraint(dest.lincon, F, S)
  keep(::Any) = true
  index_map = MOI.copy_to(dest.inner, MOI.Utilities.ModelFilter(keep, src))
  dest.lincon = LinearConstraints()
  types = filter(!keep, MOI.get(src, MOI.ListOfConstraintTypesPresent()))
  MOI.Utilities.pass_nonvariable_constraints(dest.lincon, src, index_map, types)
  return index_map
end
