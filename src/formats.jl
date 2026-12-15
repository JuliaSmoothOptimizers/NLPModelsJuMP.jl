export NLPFormat, NLSFormat, QuadraticFormat

"""
    abstract type AbstractFormat end

The kind of model that [`Optimizer`](@ref) builds for a solver. A format implements
[`nlp_model`](@ref).
"""
abstract type AbstractFormat end

"""
    model_format(solver)::AbstractFormat

Return the format of the model that [`Optimizer`](@ref) builds for `solver`, the
value of its `"solver"` attribute. The default is [`NLPFormat`](@ref). Solver
packages overload this method for their solver, for instance:

```julia
NLPModelsJuMP.model_format(::typeof(my_solver)) = NLPModelsJuMP.NLSFormat()
```
"""
model_format(::Any) = NLPFormat()

"""
    supports_constraint(solver, F, S)

Return whether `solver` accepts constraints of function type `F` in set type
`S`. By default, the solver accepts every constraint supported by its format.
Solvers sharing a format can impose different restrictions. For example, a
solver that handles only variable bounds can define

```julia
NLPModelsJuMP.supports_constraint(::typeof(my_solver), F, S) = F == MOI.VariableIndex
```

The optimizer also checks `supports_constraint(format, model, F, S)`.
"""
supports_constraint(solver, F, S) = true

"""
    supports_constraint(format::AbstractFormat, model, F, S)

Return whether the format can copy a constraint of function type `F` in set type
`S`. By default, ask the selected AD backend's model. Formats that handle their
own constraints can specialize this method for those function and set types.
"""
function supports_constraint(::AbstractFormat, model, F, S)
  return MOI.supports_constraint(model, F, S)
end

"""
    nlp_model(format::AbstractFormat, src::MOI.ModelLike, dest::ModelWithLin, backend::LinAD)

Copy `src` into `dest`, an empty `MOI.Nonlinear.model(backend)`, and return the
model of `format` together with the index map.
"""
function nlp_model end

"""
    nlp_model(format::AbstractFormat, model; backend = MOI.Nonlinear.SparseReverseMode())

Return the model of `format` for the `JuMP` or MOI `model`, together with the
index map.
"""
function nlp_model(
  format::AbstractFormat,
  model::Union{JuMP.Model, MOI.ModelLike};
  backend = MOI.Nonlinear.SparseReverseMode(),
)
  src = model isa JuMP.Model ? JuMP.backend(model) : model
  ad = LinAD(backend)
  return nlp_model(format, src, MOI.Nonlinear.model(ad), ad)
end

"""
    NLPFormat()

Build a [`MathOptNLPModel`](@ref). Formats that need auxiliary variables or constraints can
pass `after_copy = (dest, index_map) -> ...` to `nlp_model(NLPFormat(), src, dest, backend)`.
It runs after the source has been copied and before the evaluator and metadata are built.
"""
struct NLPFormat <: AbstractFormat end

function nlp_model(::NLPFormat, src::MOI.ModelLike, dest::ModelWithLin, backend::LinAD; kws...)
  return nlp_model(src, dest, backend; kws...)
end

"""
    NLSFormat()

Build a [`MathOptNLSModel`](@ref) from a minimization of a sum of squares: a
nonlinear objective `sum(r .^ 2)` for an array-valued `r`, or `r₁^2 + r₂^2 + ⋯`.
The residual is `√2 r` so that its half squared norm is the objective.
"""
struct NLSFormat <: AbstractFormat end

function nlp_model(::NLSFormat, src::MOI.ModelLike, dest::ModelWithLin, backend::LinAD)
  residuals = _objective_residuals(src)
  nlp, index_map = nlp_model(src, dest, backend)
  return _nls_model(nlp, src, residuals, backend.inner, sqrt(2.0); hessian = true), index_map
end

function _objective_residuals(model::MOI.ModelLike)
  if MOI.get(model, MOI.ObjectiveSense()) == MOI.MIN_SENSE
    F = MOI.get(model, MOI.ObjectiveFunctionType())
    residuals = _squared(MOI.get(model, MOI.ObjectiveFunction{F}()))
    if !isnothing(residuals)
      return residuals
    end
  end
  return error(
    "`NLSFormat` requires the minimization of a nonlinear objective of the form `sum(r .^ 2)` or `r₁^2 + r₂^2 + ⋯`.",
  )
end

# The residuals whose sum of squares is `f`, or `nothing`.
_squared(::Any) = nothing

function _squared(f::SNF)
  if f.head == :+
    residuals = Any[]
    for arg in f.args
      r = _squared(arg)
      if isnothing(r)
        return nothing
      end
      append!(residuals, r)
    end
    return residuals
  elseif f.head == :sum && length(f.args) == 1
    return _squared(f.args[1])
  elseif f.head == :^ && length(f.args) == 2 && isequal(f.args[2], 2)
    return Any[f.args[1]]
  end
  return nothing
end

# Array-valued nonlinear functions such as `ArrayDiff.ArrayNonlinearFunction`
# share the `head` and `args` of `MOI.ScalarNonlinearFunction`.
function _squared(f::MOI.AbstractVectorFunction)
  if hasproperty(f, :broadcasted) &&
     f.broadcasted &&
     f.head == :^ &&
     length(f.args) == 2 &&
     isequal(f.args[2], 2)
    return Any[f.args[1]]
  end
  return nothing
end

"""
    QuadraticFormat()

Build a `QuadraticModels.QuadraticModel` from a model with linear constraints and
a linear or quadratic objective. It requires QuadraticModels to be loaded.
"""
struct QuadraticFormat <: AbstractFormat end
