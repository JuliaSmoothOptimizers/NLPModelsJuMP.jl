# Tutorial

NLPModelsJuMP is a combination of NLPModels and JuMP, as the name implies.
Sometimes it may be required to refer to the specific documentation, as we'll present
here only the documention specific to NLPModelsJuMP.

```@contents
Pages = ["tutorial.md"]
```

## MathOptNLPModel

```@docs
MathOptNLPModel
```

`MathOptNLPModel` is a simple yet efficient model. It uses JuMP to define the problem,
and can be accessed through the NLPModels API.
An advantage of `MathOptNLPModel` over simpler models such as [`ADNLPModels`](https://github.com/JuliaSmoothOptimizers/ADNLPModels.jl) is that
they provide sparse derivates.

Let's define the famous Rosenbrock function
```math
f(x) = (x_1 - 1)^2 + 100(x_2 - x_1^2)^2,
```
with starting point ``x_0 = (-1.2, 1.0)``.

```@example jumpnlp
using NLPModels, NLPModelsJuMP, JuMP

x0 = [-1.2; 1.0]
model = Model() # No solver is required
@variable(model, x[i=1:2], start=x0[i])
@objective(model, Min, (x[1] - 1)^2 + 100 * (x[2] - x[1]^2)^2)

nlp = MathOptNLPModel(model)
```

Let's get the objective function value at ``x^0``, using only `nlp`.

```@example jumpnlp
fx = obj(nlp, nlp.meta.x0)
println("fx = $fx")
```

Let's try the gradient and Hessian.

```@example jumpnlp
gx = grad(nlp, nlp.meta.x0)
Hx = hess(nlp, nlp.meta.x0)
println("gx = $gx")
println("Hx = $Hx")
```

Let's do something a little more complex here, defining a function to try to
solve this problem through steepest descent method with Armijo search.
Namely, the method

1. Given ``x^0``, ``\varepsilon > 0``, and ``\eta \in (0,1)``. Set ``k = 0``;
2. If ``\Vert \nabla f(x^k) \Vert < \varepsilon`` STOP with ``x^* = x^k``;
3. Compute ``d^k = -\nabla f(x^k)``;
4. Compute ``\alpha_k \in (0,1]`` such that ``f(x^k + \alpha_kd^k) < f(x^k) + \alpha_k\eta \nabla f(x^k)^Td^k``
5. Define ``x^{k+1} = x^k + \alpha_kx^k``
6. Update ``k = k + 1`` and go to step 2.

```@example jumpnlp
using LinearAlgebra

function steepest(nlp; itmax=100000, eta=1e-4, eps=1e-6, sigma=0.66)
  x = nlp.meta.x0
  fx = obj(nlp, x)
  ∇fx = grad(nlp, x)
  slope = dot(∇fx, ∇fx)
  ∇f_norm = sqrt(slope)
  iter = 0
  while ∇f_norm > eps && iter < itmax
    t = 1.0
    x_trial = x - t * ∇fx
    f_trial = obj(nlp, x_trial)
    while f_trial > fx - eta * t * slope
      t *= sigma
      x_trial = x - t * ∇fx
      f_trial = obj(nlp, x_trial)
    end
    x = x_trial
    fx = f_trial
    ∇fx = grad(nlp, x)
    slope = dot(∇fx, ∇fx)
    ∇f_norm = sqrt(slope)
    iter += 1
  end
  optimal = ∇f_norm <= eps
  return x, fx, ∇f_norm, optimal, iter
end

x, fx, ngx, optimal, iter = steepest(nlp)
println("x = $x")
println("fx = $fx")
println("ngx = $ngx")
println("optimal = $optimal")
println("iter = $iter")
```

Maybe this code is too complicated? If you're in a class you just want to show a
Newton step.

```@example jumpnlp
f(x) = obj(nlp, x)
g(x) = grad(nlp, x)
H(x) = hess(nlp, x)
x = nlp.meta.x0
d = -H(x) \ g(x)
```

or a few

```@example jumpnlp
for i = 1:5
  global x
  x = x - H(x) \ g(x)
  println("x = $x")
end
```

### OptimizationProblems

The package
[OptimizationProblems](https://github.com/JuliaSmoothOptimizers/OptimizationProblems.jl)
provides a collection of problems defined in JuMP format, which can be converted
to `MathOptNLPModel`.

```@example jumpnlp
using OptimizationProblems.PureJuMP  # Defines a lot of JuMP models

nlp = MathOptNLPModel(woods())
x, fx, ngx, optimal, iter = steepest(nlp)
println("fx = $fx")
println("ngx = $ngx")
println("optimal = $optimal")
println("iter = $iter")
```

Constrained problems can also be converted.

```@example jumpnlp2
using NLPModels, NLPModelsJuMP, JuMP

model = Model()
x0 = [-1.2; 1.0]
@variable(model, x[i=1:2] >= 0.0, start=x0[i])
@objective(model, Min, (x[1] - 1)^2 + 100 * (x[2] - x[1]^2)^2)
@constraint(model, x[1] + x[2] == 3.0)
@constraint(model, x[1] * x[2] >= 1.0)

nlp = MathOptNLPModel(model)

println("cx = $(cons(nlp, nlp.meta.x0))")
println("Jx = $(jac(nlp, nlp.meta.x0))")
```

## MathOptNLSModel

A nonlinear least-squares solver uses a residual vector `F(x)` and its Jacobian
to minimize `½‖F(x)‖²`. You can recover the residuals from a scalar JuMP
objective or pass them explicitly.

### Recovering residuals from a JuMP objective

Write the objective as a sum of squares. You can then use the same JuMP model
with a general nonlinear solver or a least-squares solver. When you call
`optimize!`, [`NLPModelsJuMP.Optimizer`](@ref) checks
[`NLPModelsJuMP.model_format`](@ref) for the selected solver. If it returns
[`NLSFormat()`](@ref), the optimizer extracts the residuals and builds a
`MathOptNLSModel`. The default [`NLPFormat()`](@ref) uses the scalar objective
directly.

You can also request `NLSFormat()` directly. For the Rosenbrock function above,
put the factor `10` inside the second square so that both terms are squares.

```@example nls
using NLPModels, NLPModelsJuMP, JuMP

model = Model()
x0 = [-1.2, 1.0]
@variable(model, x[i=1:2], start=x0[i])
@expression(model, r1, x[1] - 1)
@expression(model, r2, 10 * (x[2] - x[1]^2))
@objective(model, Min, @force_nonlinear(r1^2 + r2^2))

nls, _ = NLPModelsJuMP.nlp_model(NLSFormat(), model)
F = residual(nls, x0)
```

JuMP normally expands `r1^2` into a quadratic expression because `r1` is affine.
`@force_nonlinear` preserves the square so that `NLSFormat` can recover `r1`.

The JuMP objective is `r1^2 + r2^2`. To preserve its value under the
least-squares convention, `NLSFormat` scales each residual by `√2`.

```@example nls
nlp = MathOptNLPModel(model)
obj(nlp, x0) ≈ obj(nls, x0) ≈ 0.5 * sum(abs2, F)
```

#### How the objective is recognized

`NLSFormat` looks for a minimization objective represented by an
`MOI.ScalarNonlinearFunction`. It recognizes two forms.

* **Sum of scalar squares.** In `r1^2 + r2^2`, the root is `:+` and each
  argument is a `:^` node with exponent `2`. The base of each power gives one
  residual. A single square is also accepted.
* **Sum of broadcasted squares.** In `sum(r .^ 2)` for an array-valued
  expression `r`, the root is `:sum`. Its only argument is an
  `MOI.AbstractVectorFunction` with head `:^`, exponent `2`, and
  `broadcasted == true`. The base of this power gives the whole residual
  array. The broadcast flag distinguishes elementwise squaring from a
  matrix power.

For a Julia vector of scalar JuMP expressions, use the first form. Apply
`@force_nonlinear` to each square to preserve any affine residuals.

```@example nls
r = [r1, r2]
@objective(model, Min, sum(@force_nonlinear(ri^2) for ri in r))
nls, _ = NLPModelsJuMP.nlp_model(NLSFormat(), model)
residual(nls, x0) ≈ F
```

For the second form, ArrayDiff.jl preserves `r .^ 2` as a single
`ArrayDiff.ArrayNonlinearFunction` when you use `ArrayDiff.ArrayOfVariables`.

```julia
import ArrayDiff

model = Model()
@variable(model, y[1:2], container = ArrayDiff.ArrayOfVariables)
r = y .- [1.0, 2.0]
@objective(model, Min, sum(r .^ 2))
```

`NLSFormat` extracts the entire array `r` from this objective. To evaluate
it, pass an AD backend `ad` that supports `ArrayDiff.ArrayNonlinearFunction`
as a vector constraint in `MOI.Zeros`.

```julia
nls, _ = NLPModelsJuMP.nlp_model(NLSFormat(), model; backend = ad)
```

### Passing residuals explicitly

```@docs
MathOptNLSModel
```

If you already have the residuals, pass them directly to `MathOptNLSModel`.
This constructor uses the given residuals without scaling and ignores any
JuMP objective. For the same `r1` and `r2`, its objective is half the
Rosenbrock function.

```@example nls
nls = MathOptNLSModel(model, [r1, r2], name="rosen-nls")
residual(nls, x0)
```

```@example nls
jac_residual(nls, x0)
```

### NLSProblems

The package
[NLSProblems](https://github.com/JuliaSmoothOptimizers/NLSProblems.jl)
provides a collection of problems already defined as `MathOptNLSModel`.
