module TestIncremental

using Test
import MathOptInterface as MOI
import NLPModelsJuMP

@testset "Add affine rows after copying a model" begin
  src = MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Float64}())
  x = MOI.add_variable(src)
  c = MOI.add_constraint(src, 2.0 * x + 3.0, MOI.Interval(4.0, 5.0))
  n = MOI.add_constraint(src, MOI.ScalarNonlinearFunction(:sin, Any[x]), MOI.LessThan(1.0))
  MOI.set(src, MOI.ConstraintDualStart(), n, 0.25)
  ad = NLPModelsJuMP.LinAD(MOI.Nonlinear.SparseReverseMode())
  dest = MOI.Nonlinear.model(ad)
  indices = MOI.copy_to(dest, src)
  @test MOI.get(dest.inner, MOI.ConstraintDualStart(), indices[n]) == 0.25
  y = indices[x]
  slack, _ = MOI.add_constrained_variable(dest, MOI.GreaterThan(0.0))
  f = MOI.Utilities.vectorize([1.0 * slack + 4.0, 2.0 * y - slack])
  v = MOI.add_constraint(dest, f, MOI.Nonnegatives(2))
  s = MOI.add_constraint(dest, 1.0 * slack - y, MOI.EqualTo(0.0))
  @test MOI.Utilities.rows(dest, indices[c]) == 1
  @test MOI.Utilities.rows(dest, v) == 2:3
  @test MOI.Utilities.rows(dest, s) == 4
  @test MOI.Utilities.rows(dest, indices[n]) == 5
  @test dest.lincon.bounds.lower == [1.0, -4.0, 0.0, 0.0]
  @test dest.lincon.bounds.upper == [2.0, Inf, Inf, 0.0]

  @test_throws MOI.InvalidIndex MOI.add_constraint(
    dest,
    1.0 * MOI.VariableIndex(3),
    MOI.EqualTo(0.0),
  )
  @test_throws DimensionMismatch MOI.add_constraint(dest, f, MOI.Zeros(1))
  @test MOI.Utilities.rows(dest, indices[n]) == 5
  MOI.empty!(dest)
  @test MOI.is_empty(dest)
end

end
