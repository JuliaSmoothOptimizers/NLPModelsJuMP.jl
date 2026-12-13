import NLPModelsIpopt

# Each test module can select its own model format for this function.
function ipopt(nlp; verbose, kwargs...)
  return NLPModelsIpopt.ipopt(
    nlp;
    print_level = verbose,
    fixed_variable_treatment = "make_constraint", # Compute duals for fixed variables.
    kwargs...,
  )
end
