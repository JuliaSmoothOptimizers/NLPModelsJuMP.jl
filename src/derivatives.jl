function NLPModels.obj(nlp::MathOptNLPModel, x::AbstractVector)
  increment!(nlp, :neval_obj)
  return MOI.eval_objective(nlp.eval, x)
end

function NLPModels.grad!(nlp::MathOptNLPModel, x::AbstractVector, g::AbstractVector)
  increment!(nlp, :neval_grad)
  MOI.eval_objective_gradient(nlp.eval, g, x)
  return g
end

function NLPModels.hess_structure!(
  nlp::MathOptNLPModel,
  rows::AbstractVector{<:Integer},
  cols::AbstractVector{<:Integer},
)
  if !nlp.meta.hess_available
    error("hess_structure! is unavailable for this model.")
  end
  rows .= nlp.nlcon.hess_rows
  cols .= nlp.nlcon.hess_cols
  return rows, cols
end

function NLPModels.hess_coord!(
  nlp::MathOptNLPModel,
  x::AbstractVector,
  y::AbstractVector,
  vals::AbstractVector;
  obj_weight::Float64 = 1.0,
)
  if !nlp.meta.hess_available
    error("hess_coord! is unavailable for this model.")
  end
  increment!(nlp, :neval_hess)
  MOI.eval_hessian_lagrangian(
    nlp.eval,
    vals,
    x,
    obj_weight,
    view(y, (nlp.meta.nlin + 1):nlp.meta.ncon),
  )
  return vals
end

function NLPModels.hess_coord!(
  nlp::MathOptNLPModel,
  x::AbstractVector,
  vals::AbstractVector;
  obj_weight::Float64 = 1.0,
)
  if !nlp.meta.hess_available
    error("hess_coord! is unavailable for this model.")
  end
  increment!(nlp, :neval_hess)
  MOI.eval_hessian_lagrangian(nlp.eval, vals, x, obj_weight, nlp.λ)
  return vals
end

function NLPModels.hprod!(
  nlp::MathOptNLPModel,
  x::AbstractVector,
  y::AbstractVector,
  v::AbstractVector,
  hv::AbstractVector;
  obj_weight::Float64 = 1.0,
)
  if !nlp.meta.hprod_available
    error("hprod! is unavailable for this model.")
  end
  increment!(nlp, :neval_hprod)
  MOI.eval_hessian_lagrangian_product(
    nlp.eval,
    hv,
    x,
    v,
    obj_weight,
    view(y, (nlp.meta.nlin + 1):nlp.meta.ncon),
  )
  return hv
end

function NLPModels.hprod!(
  nlp::MathOptNLPModel,
  x::AbstractVector,
  v::AbstractVector,
  hv::AbstractVector;
  obj_weight::Float64 = 1.0,
)
  if !nlp.meta.hprod_available
    error("hprod! is unavailable for this model.")
  end
  increment!(nlp, :neval_hprod)
  MOI.eval_hessian_lagrangian_product(nlp.eval, hv, x, v, obj_weight, nlp.λ)
  return hv
end

function NLPModels.jth_hess_coord!(
  nlp::MathOptNLPModel,
  x::AbstractVector,
  j::Integer,
  vals::AbstractVector,
)
  nlp.meta.hess_available ||
    error("The function jth_hess_coord! is not supported by this MathOptNLPModel.")
  increment!(nlp, :neval_jhess)
  @rangecheck 1 nlp.meta.ncon j
  vals .= 0.0

  if nlp.meta.nlin < j
    nlp.λ[j - nlp.meta.nlin] = 1.0
    MOI.eval_hessian_lagrangian(nlp.eval, vals, x, 0.0, nlp.λ)
    nlp.λ[j - nlp.meta.nlin] = 0.0
  end

  return vals
end

function NLPModels.jth_hprod!(
  nlp::MathOptNLPModel,
  x::AbstractVector,
  v::AbstractVector,
  j::Integer,
  hv::AbstractVector,
)
  nlp.meta.hprod_available ||
    error("The function jth_hprod! is not supported by this MathOptNLPModel.")
  increment!(nlp, :neval_jhprod)
  @rangecheck 1 nlp.meta.ncon j
  hv .= 0.0
  if nlp.meta.nlin < j
    nlp.λ[j - nlp.meta.nlin] = 1.0
    MOI.eval_hessian_lagrangian_product(nlp.eval, hv, x, v, 0.0, nlp.λ)
    nlp.λ[j - nlp.meta.nlin] = 0.0
  end
  return hv
end

function NLPModels.ghjvprod!(
  nlp::MathOptNLPModel,
  x::AbstractVector,
  g::AbstractVector,
  v::AbstractVector,
  ghv::AbstractVector,
)
  nlp.meta.hprod_available ||
    error("The function ghjvprod! is not supported by this MathOptNLPModel.")
  increment!(nlp, :neval_hprod)
  ghv .= 0.0
  for i = (nlp.meta.nlin + 1):(nlp.meta.ncon)
    jth_hprod!(nlp, x, v, i, nlp.hv)
    decrement!(nlp, :neval_jhprod)
    ghv[i] = dot(g, nlp.hv)
  end
  return ghv
end
