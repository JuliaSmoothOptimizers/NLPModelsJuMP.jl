module NLPModelsJuMPQuadraticModelsExt

import MathOptInterface as MOI
import NLPModelsJuMP
import QuadraticModels

const SQF = MOI.ScalarQuadraticFunction{Float64}

function NLPModelsJuMP.nlp_model(
  ::NLPModelsJuMP.QuadraticFormat,
  src::MOI.ModelLike,
  dest::NLPModelsJuMP.ModelWithLin,
  ::NLPModelsJuMP.LinAD,
)
  # The objective is read from `src` and the linear rows are kept in `dest.lincon`.
  keep(::MOI.ObjectiveFunction) = false
  keep(::Any) = true
  index_map = MOI.copy_to(NLPModelsJuMP._FilteredCopy(dest, keep), src)
  if !isempty(MOI.Utilities.constraint_bounds(dest.inner).lower)
    error("`QuadraticFormat` only supports linear constraints.")
  end
  bounds = MOI.Utilities.variable_bounds(dest.inner)
  nvar = length(bounds.lower)
  sense = MOI.get(src, MOI.ObjectiveSense())
  f = zero(SQF)
  if sense != MOI.FEASIBILITY_SENSE
    F = MOI.get(src, MOI.ObjectiveFunctionType())
    if !(F <: Union{MOI.VariableIndex, MOI.ScalarAffineFunction{Float64}, SQF})
      error("`QuadraticFormat` only supports a linear or quadratic objective.")
    end
    g = MOI.get(src, MOI.ObjectiveFunction{F}())
    f = MOI.Utilities.canonical(convert(SQF, MOI.Utilities.map_indices(index_map, g)))
  end
  # As for the other formats, a maximization is converted to a minimization.
  if sense == MOI.MAX_SENSE
    f = -f
  end
  c = zeros(nvar)
  for term in f.affine_terms
    c[term.variable.value] += term.coefficient
  end
  # `QuadraticModel` takes the lower triangle of `H` in `½ xᵀ H x`, as `SQF`.
  Hrows = [max(t.variable_1.value, t.variable_2.value) for t in f.quadratic_terms]
  Hcols = [min(t.variable_1.value, t.variable_2.value) for t in f.quadratic_terms]
  Hvals = [t.coefficient for t in f.quadratic_terms]
  lincon = dest.lincon
  qp = QuadraticModels.QuadraticModel(
    c,
    Hrows,
    Hcols,
    Hvals;
    Arows = lincon.jacobian.rows,
    Acols = lincon.jacobian.cols,
    Avals = lincon.jacobian.vals,
    lcon = lincon.bounds.lower,
    ucon = lincon.bounds.upper,
    lvar = bounds.lower,
    uvar = bounds.upper,
    c0 = f.constant,
    x0 = NLPModelsJuMP._start(src, index_map, nvar),
  )
  return qp, index_map
end

end
