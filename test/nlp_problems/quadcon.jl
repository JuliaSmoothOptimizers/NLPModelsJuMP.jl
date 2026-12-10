using JuMP

function quadcon()
  nlp = Model()

  @variable(nlp, x[1:3])

  @constraint(nlp, [x[1], x[1]^2 + x[1] * x[2] + 3.0] .>= 0)
  @constraint(nlp, [x[2], x[2]^2 + x[2] * x[3] + 4.0] .<= 0)
  @constraint(nlp, [x[3], x[3]^2 + x[3] * x[1] + 5.0] .== 0)

  @objective(nlp, Min, x[1] * x[2] * exp(x[3]))

  return nlp
end
