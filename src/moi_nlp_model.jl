export MathOptNLPModel

mutable struct MathOptNLPModel{E <: MOI.AbstractNLPEvaluator} <:
               AbstractNLPModel{Float64, Vector{Float64}}
  meta::NLPModelMeta{Float64, Vector{Float64}}
  eval::E
  jump_variables::Dict{String, Int}
  jump_constraints::Dict{String, Int}
  lincon::LinearConstraints
  nlcon::NonLinearStructure
  λ::Vector{Float64}
  hv::Vector{Float64}
  counters::Counters
end

"""
    MathOptNLPModel(model; hessian=true, name="Generic", backend=MOI.Nonlinear.SparseReverseMode())

Construct a `MathOptNLPModel` from a `JuMP` model. The `backend` selects the
model and evaluator for the objective and for quadratic and nonlinear constraints.
Linear constraint rows come first, followed by the rows in the backend model’s order.
A maximization problem is converted to the minimization of the opposite objective.

`hessian` should be set to `false` for multivariate user-defined functions registered without hessian.
"""
function MathOptNLPModel(model::Union{JuMP.Model, MOI.ModelLike}; kws...)
  return nlp_model(model; kws...)[1]
end

function nlp_model(
  model::Union{JuMP.Model, MOI.ModelLike};
  backend = MOI.Nonlinear.SparseReverseMode(),
  kws...,
)
  ad = LinAD(backend)
  return nlp_model(model, MOI.Nonlinear.model(ad), ad; kws...)
end

function nlp_model(
  model::Union{JuMP.Model, MOI.ModelLike},
  dest::ModelWithLin,
  backend::LinAD;
  hessian::Bool = true,
  name::String = "Generic",
  objective = nothing,
  after_copy = Returns(nothing),
)
  moimodel = model isa JuMP.Model ? JuMP.backend(model) : model
  # The NLS constructor supplies its own objective. Ignore inactive feasibility objectives too.
  keep(::MOI.ObjectiveFunction) =
    isnothing(objective) && MOI.get(moimodel, MOI.ObjectiveSense()) != MOI.FEASIBILITY_SENSE
  function keep((F, S)::Tuple{Type, Type})
    if (F, S) == (VI, MOI.Parameter{Float64})
      throw(MOI.UnsupportedConstraint{F, S}())
    end
    return true
  end
  keep(::Any) = true
  index_map = MOI.copy_to(_FilteredCopy(dest, keep), model)
  after_copy(dest, index_map)
  inner = dest.inner
  if isnothing(objective)
    sense = MOI.get(inner, MOI.ObjectiveSense())
    attrs = MOI.get(moimodel, MOI.ListOfModelAttributesSet())
    i = findfirst(attr -> attr isa MOI.ObjectiveFunction && keep(attr), attrs)
    objective_type = isnothing(i) ? Nothing : MOI.attribute_value_type(attrs[i])
  else
    sense = MOI.MIN_SENSE
    f = MOI.Utilities.map_indices(index_map, objective)
    MOI.set(inner, MOI.ObjectiveFunction{typeof(f)}(), f)
    objective_type = typeof(f)
  end
  # Most solvers of JuliaSmoothOptimizers only support minimization. As for Ipopt, the
  # evaluator keeps `MAX_SENSE` so that it returns the opposite objective.
  if sense != MOI.MAX_SENSE
    MOI.set(inner, MOI.ObjectiveSense(), MOI.MIN_SENSE)
  end
  bounds = MOI.Utilities.variable_bounds(inner)
  nvar = length(bounds.lower)
  x0 = _start(moimodel, index_map, nvar)
  lincon = dest.lincon
  nlin = length(lincon.bounds.lower)
  lin_nnzj = length(lincon.jacobian.vals)
  evaluator =
    MOI.Nonlinear.Evaluator(inner, backend.inner, MOI.get(inner, MOI.ListOfVariableIndices()))
  nlcon = parser_NL(
    evaluator,
    MOI.Utilities.constraint_bounds(inner);
    hessian,
    has_objective = objective_type !== Nothing,
  )
  ncon = nlin + nlcon.nnln
  features = MOI.features_available(evaluator)
  jac_products = ncon > 0 && (nlcon.nnln == 0 || :JacVec in features)
  meta = NLPModelMeta(
    nvar,
    x0 = x0,
    lvar = bounds.lower,
    uvar = bounds.upper,
    ncon = ncon,
    lcon = vcat(lincon.bounds.lower, nlcon.nl_lcon),
    ucon = vcat(lincon.bounds.upper, nlcon.nl_ucon),
    nnzj = lin_nnzj + nlcon.nnzj,
    nnzh = nlcon.nnzh,
    lin = collect(1:nlin),
    lin_nnzj = lin_nnzj,
    nln_nnzj = nlcon.nnzj,
    minimize = true,
    islp = objective_type <: Union{Nothing, VI, SAF} && nlin == ncon,
    name = name,
    jprod_available = jac_products,
    jtprod_available = jac_products,
    hprod_available = hessian && :HessVec in features,
    hess_available = hessian && :Hess in features,
  )
  return MathOptNLPModel(
    meta,
    evaluator,
    _variable_names(moimodel, index_map),
    _constraint_names(moimodel, dest, index_map),
    lincon,
    nlcon,
    zeros(nlcon.nnln),
    zeros(nvar),
    Counters(),
  ),
  index_map
end

# The starting point of the `nvar` variables of the copy of `model` with `index_map`.
function _start(model, index_map, nvar)
  x0 = zeros(nvar)
  if MOI.VariablePrimalStart() in MOI.get(model, MOI.ListOfVariableAttributesSet())
    for x in MOI.get(model, MOI.ListOfVariableIndices())
      value = MOI.get(model, MOI.VariablePrimalStart(), x)
      if !isnothing(value)
        x0[index_map[x].value] = value
      end
    end
  end
  return x0
end

function _variable_names(model, index_map)
  names = Dict{String, Int}()
  if MOI.VariableName() in MOI.get(model, MOI.ListOfVariableAttributesSet())
    for x in MOI.get(model, MOI.ListOfVariableIndices())
      names[MOI.get(model, MOI.VariableName(), x)] = index_map[x].value
    end
  end
  return names
end

# Only expose a mapping when every constraint row has a scalar constraint name.
function _constraint_names(model, dest, index_map)
  names = Dict{String, Int}()
  for (F, S) in MOI.get(model, MOI.ListOfConstraintTypesPresent())
    if F == VI
      continue
    end
    if F <: MOI.AbstractVectorFunction ||
       !(MOI.ConstraintName() in MOI.get(model, MOI.ListOfConstraintAttributesSet{F, S}()))
      return empty!(names)
    end
    for ci in MOI.get(model, MOI.ListOfConstraintIndices{F, S}())
      name = MOI.get(model, MOI.ConstraintName(), ci)
      if isempty(name)
        return empty!(names)
      end
      names[name] = MOI.Utilities.rows(dest, index_map[ci])
    end
  end
  return names
end
