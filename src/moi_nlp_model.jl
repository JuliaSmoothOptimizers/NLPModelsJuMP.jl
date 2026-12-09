export MathOptNLPModel

mutable struct MathOptNLPModel{E <: MOI.AbstractNLPEvaluator} <:
               AbstractNLPModel{Float64, Vector{Float64}}
  meta::NLPModelMeta{Float64, Vector{Float64}}
  eval::E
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

`hessian` should be set to `false` for multivariate user-defined functions registered without hessian.
"""
function MathOptNLPModel(jmodel::JuMP.Model; kws...)
  return MathOptNLPModel(_jump_backend(jmodel); kws...)
end

function MathOptNLPModel(moimodel::MOI.ModelLike; kws...)
  return nlp_model(moimodel; kws...)[1]
end

function nlp_model(
  moimodel::MOI.ModelLike;
  hessian::Bool = true,
  name::String = "Generic",
  backend = MOI.Nonlinear.SparseReverseMode(),
  dest = MOI.Nonlinear.model(backend),
  objective = nothing,
)
  # The NLS constructor supplies its own objective. Ignore inactive feasibility objectives too.
  keep(::MOI.ObjectiveFunction) =
    isnothing(objective) && MOI.get(moimodel, MOI.ObjectiveSense()) != MOI.FEASIBILITY_SENSE
  function keep((F, S)::Tuple{Type, Type})
    if (F, S) == (VI, MOI.Parameter{Float64})
      throw(MOI.UnsupportedConstraint{F, S}())
    end
    return !_linear_rows(F, S) && !_quadratic_rows(F, S)
  end
  keep(::Any) = true
  filtered = MOI.Utilities.ModelFilter(keep, moimodel)
  index_map = MOI.copy_to(dest, filtered)
  _copy_quadratic_constraints!(dest, moimodel, index_map)
  if isnothing(objective)
    sense = MOI.get(dest, MOI.ObjectiveSense())
    attrs = MOI.get(filtered, MOI.ListOfModelAttributesSet())
    i = findfirst(attr -> attr isa MOI.ObjectiveFunction, attrs)
    objective_type = isnothing(i) ? Nothing : MOI.attribute_value_type(attrs[i])
  else
    sense = MOI.MIN_SENSE
    f = MOI.Utilities.map_indices(index_map, objective)
    MOI.set(dest, MOI.ObjectiveFunction{typeof(f)}(), f)
    objective_type = typeof(f)
  end
  # NLPModelMeta stores the original sense. The evaluator returns the objective as written.
  MOI.set(dest, MOI.ObjectiveSense(), MOI.MIN_SENSE)
  bounds = MOI.Utilities.variable_bounds(dest)
  nvar = length(bounds.lower)
  x0 = zeros(nvar)
  if MOI.VariablePrimalStart() in MOI.get(moimodel, MOI.ListOfVariableAttributesSet())
    for x in MOI.get(moimodel, MOI.ListOfVariableIndices())
      value = MOI.get(moimodel, MOI.VariablePrimalStart(), x)
      if !isnothing(value)
        x0[index_map[x].value] = value
      end
    end
  end
  lincon, lin_lcon, lin_ucon = _linear_constraints(moimodel, index_map)
  nlin = length(lin_lcon)
  evaluator = MOI.Nonlinear.Evaluator(dest, backend, MOI.get(dest, MOI.ListOfVariableIndices()))
  nlcon = parser_NL(
    evaluator,
    MOI.Utilities.constraint_bounds(dest);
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
    lcon = vcat(lin_lcon, nlcon.nl_lcon),
    ucon = vcat(lin_ucon, nlcon.nl_ucon),
    nnzj = lincon.nnzj + nlcon.nnzj,
    nnzh = nlcon.nnzh,
    lin = collect(1:nlin),
    lin_nnzj = lincon.nnzj,
    nln_nnzj = nlcon.nnzj,
    minimize = sense != MOI.MAX_SENSE,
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
    lincon,
    nlcon,
    zeros(nlcon.nnln),
    zeros(nvar),
    Counters(),
  ),
  index_map
end
