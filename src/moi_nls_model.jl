export MathOptNLSModel

mutable struct MathOptNLSModel{E <: MOI.AbstractNLPEvaluator, R <: MOI.AbstractNLPEvaluator} <:
               AbstractNLSModel{Float64, Vector{Float64}}
  meta::NLPModelMeta{Float64, Vector{Float64}}
  nls_meta::NLSMeta{Float64, Vector{Float64}}
  eval::E
  Feval::R
  residual_order::Vector{Int}
  nlequ::NonLinearStructure
  lincon::LinearConstraints
  nlcon::NonLinearStructure
  λ::Vector{Float64}
  counters::NLSCounters
end

function _collect_residuals!(residuals, model, expressions)
  for expr in expressions
    if expr isa Union{AbstractArray, Tuple}
      _collect_residuals!(residuals, model, expr)
    else
      if expr isa JuMP.AbstractJuMPScalar
        JuMP.check_belongs_to_model(expr, model)
      end
      push!(residuals, expr)
    end
  end
  return
end

_is_linear(expr) =
  expr isa Union{Real, JuMP.VariableRef, JuMP.AffExpr} ||
  (expr isa JuMP.QuadExpr && isempty(expr.terms))

"""
    MathOptNLSModel(model, F; hessian=true, name="Generic", backend=MOI.Nonlinear.SparseReverseMode())

Construct a least-squares model from a JuMP model and a container of scalar
JuMP expressions. The objective is half the sum of the squared residuals in
`F`. Linear residuals come first, in their original order, followed by the
remaining residuals. The selected AD backend evaluates both the model and its
residuals.

Set `hessian=false` for multivariate user-defined functions without a Hessian.
"""
function MathOptNLSModel(
  model::JuMP.Model,
  F;
  hessian::Bool = true,
  name::String = "Generic",
  backend = MOI.Nonlinear.SparseReverseMode(),
)
  src = _jump_backend(model)
  residuals = Union{Float64, JuMP.AbstractJuMPScalar}[]
  _collect_residuals!(residuals, model, F)
  sort!(residuals; by = !_is_linear)
  nlin = count(_is_linear, residuals)
  obj = JuMP.@expression(model, 0.5 * sum(r^2 for r in residuals))
  objective = obj isa Real ? convert(SAF, Float64(obj)) : JuMP.moi_function(obj)
  nlp, _ = nlp_model(src; hessian, name, backend, objective)

  dest = MOI.Nonlinear.model(backend)
  # Residuals share the source variables and registered operators.
  keep(attr) = attr isa MOI.UserDefinedFunction || !(attr isa Union{Tuple, MOI.AnyAttribute})
  index_map = MOI.copy_to(dest, MOI.Utilities.ModelFilter(keep, src))
  indices = map(residuals) do r
    f = r isa Real ? r : JuMP.moi_function(r)
    if _is_linear(r)
      f = convert(SAF, f)
    end
    if !MOI.supports_constraint(dest, typeof(f), MOI.EqualTo{Float64})
      f = convert(SNF, f)
    end
    return MOI.add_constraint(dest, MOI.Utilities.map_indices(index_map, f), MOI.EqualTo(0.0))
  end
  # The backend may group rows by function type. Expose them in residual order.
  order = invperm(Int[MOI.Utilities.rows(dest, ci) for ci in indices])
  evaluator = MOI.Nonlinear.Evaluator(dest, backend, MOI.get(dest, MOI.ListOfVariableIndices()))
  rows = parser_NL(evaluator, MOI.Utilities.constraint_bounds(dest); hessian, has_objective = false)
  features = MOI.features_available(evaluator)
  meta = NLSMeta(
    length(residuals),
    nlp.meta.nvar;
    nnzj = rows.nnzj,
    nnzh = rows.nnzh,
    lin = collect(1:nlin),
    jprod_residual_available = :JacVec in features,
    jtprod_residual_available = :JacVec in features,
    hprod_residual_available = hessian && :HessVec in features,
    hess_residual_available = hessian && :Hess in features,
  )
  return MathOptNLSModel(
    nlp.meta,
    meta,
    nlp.eval,
    evaluator,
    order,
    rows,
    nlp.lincon,
    nlp.nlcon,
    nlp.λ,
    NLSCounters(),
  )
end

function NLPModels.residual!(nls::MathOptNLSModel, x::AbstractVector, Fx::AbstractVector)
  increment!(nls, :neval_residual)
  MOI.eval_constraint(nls.Feval, view(Fx, nls.residual_order), x)
  return Fx
end

function NLPModels.jac_structure_residual!(
  nls::MathOptNLSModel,
  rows::AbstractVector{<:Integer},
  cols::AbstractVector{<:Integer},
)
  rows .= view(nls.residual_order, nls.nlequ.jac_rows)
  cols .= nls.nlequ.jac_cols
  return rows, cols
end

function NLPModels.jac_coord_residual!(
  nls::MathOptNLSModel,
  x::AbstractVector,
  vals::AbstractVector,
)
  increment!(nls, :neval_jac_residual)
  MOI.eval_constraint_jacobian(nls.Feval, vals, x)
  return vals
end

function NLPModels.jprod_residual!(
  nls::MathOptNLSModel,
  x::AbstractVector,
  v::AbstractVector,
  Jv::AbstractVector,
)
  increment!(nls, :neval_jprod_residual)
  MOI.eval_constraint_jacobian_product(nls.Feval, view(Jv, nls.residual_order), x, v)
  return Jv
end

function NLPModels.jtprod_residual!(
  nls::MathOptNLSModel,
  x::AbstractVector,
  v::AbstractVector,
  Jtv::AbstractVector,
)
  increment!(nls, :neval_jtprod_residual)
  MOI.eval_constraint_jacobian_transpose_product(nls.Feval, Jtv, x, view(v, nls.residual_order))
  return Jtv
end

function NLPModels.hess_structure_residual!(
  nls::MathOptNLSModel,
  rows::AbstractVector{<:Integer},
  cols::AbstractVector{<:Integer},
)
  rows .= nls.nlequ.hess_rows
  cols .= nls.nlequ.hess_cols
  return rows, cols
end

function NLPModels.hess_coord_residual!(
  nls::MathOptNLSModel,
  x::AbstractVector,
  v::AbstractVector,
  vals::AbstractVector,
)
  increment!(nls, :neval_hess_residual)
  MOI.eval_hessian_lagrangian(nls.Feval, vals, x, 0.0, view(v, nls.residual_order))
  return vals
end

function NLPModels.hprod_residual!(
  nls::MathOptNLSModel,
  x::AbstractVector,
  i::Int,
  v::AbstractVector,
  Hiv::AbstractVector,
)
  increment!(nls, :neval_hprod_residual)
  if i in nls.nls_meta.lin
    fill!(Hiv, 0)
  else
    y = zeros(nls.nls_meta.nequ)
    y[i] = 1.0
    MOI.eval_hessian_lagrangian_product(nls.Feval, Hiv, x, v, 0.0, view(y, nls.residual_order))
  end
  return Hiv
end
