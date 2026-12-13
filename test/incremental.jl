module TestIncremental

using Test
import MathOptInterface as MOI
import NLPModelsJuMP

const SAF = MOI.ScalarAffineFunction{Float64}
const VAF = MOI.VectorAffineFunction{Float64}

@testset "Incremental ModelWithLin" begin
  ad = NLPModelsJuMP.LinAD(MOI.Nonlinear.SparseReverseMode())
  model = MOI.Nonlinear.model(ad)
  @test MOI.supports_incremental_interface(model)
  @test MOI.is_empty(model)
  @test :sin in MOI.get(model, MOI.ListOfSupportedNonlinearOperators())
  x = MOI.add_variable(model)
  y, bound = MOI.add_constrained_variable(model, MOI.GreaterThan(0.0))
  MOI.set(model, MOI.ObjectiveSense(), MOI.MIN_SENSE)
  objective = 2.0 * x + y
  MOI.set(model, MOI.ObjectiveFunction{SAF}(), objective)
  @test MOI.get(model, MOI.ObjectiveFunction{SAF}()) ≈ objective
  @test MOI.get(model, MOI.NumberOfVariables()) == 2
  @test MOI.is_valid(model, bound)
  @test MOI.get(model, MOI.ConstraintSet(), bound) == MOI.GreaterThan(0.0)

  f = MOI.ScalarNonlinearFunction(:sin, Any[x])
  nl = MOI.add_constraint(model, f, MOI.LessThan(1.0))
  @test MOI.Utilities.rows(model, nl) == 1
  s = MOI.add_constraint(model, 2.0 * x + 3.0, MOI.Interval(4.0, 5.0))
  vector = MOI.Utilities.vectorize([1.0 * y + 6.0, 2.0 * x - y])
  v = MOI.add_constraint(model, vector, MOI.Nonnegatives(2))
  z = MOI.add_constraint(model, zero(SAF), MOI.Interval(-1.0, 1.0))
  empty_f = MOI.Utilities.vectorize(SAF[])
  e = MOI.add_constraint(model, empty_f, MOI.Zeros(0))
  @test MOI.Utilities.rows(model, s) == 1
  @test MOI.Utilities.rows(model, v) == 2:3
  @test MOI.Utilities.rows(model, z) == 4
  @test isempty(MOI.Utilities.rows(model, e))
  @test MOI.Utilities.rows(model, nl) == 5
  @test MOI.get(model, MOI.ConstraintFunction(), s) ≈ 2.0 * x + 3.0
  @test MOI.get(model, MOI.CanonicalConstraintFunction(), v) ≈ vector
  @test MOI.get(model, MOI.ConstraintSet(), v) == MOI.Nonnegatives(2)
  @test MOI.get(model, MOI.ConstraintFunction(), e) ≈ empty_f
  @test MOI.get(model, MOI.ListOfConstraintIndices{SAF, MOI.Interval{Float64}}()) == [s, z]
  @test MOI.get(model, MOI.NumberOfConstraints{VAF, MOI.Nonnegatives}()) == 1
  @test (SAF, MOI.Interval{Float64}) in MOI.get(model, MOI.ListOfConstraintTypesPresent())
  @test (typeof(f), MOI.LessThan{Float64}) in MOI.get(model, MOI.ListOfConstraintTypesPresent())
  @test MOI.get(model, MOI.ConstraintBridgingCost{VAF, MOI.Nonnegatives}()) == 0.0
  @test !MOI.is_valid(model, MOI.ConstraintIndex{SAF, MOI.LessThan{Float64}}(s.value))
  @test_throws MOI.InvalidIndex MOI.add_constraint(
    model,
    1.0 * MOI.VariableIndex(3),
    MOI.EqualTo(0.0),
  )
  @test_throws MOI.InvalidIndex MOI.add_constraint(
    model,
    MOI.Utilities.vectorize([1.0 * x, 1.0 * MOI.VariableIndex(3)]),
    MOI.Zeros(2),
  )
  @test_throws DimensionMismatch MOI.add_constraint(model, vector, MOI.Zeros(1))
  @test MOI.Utilities.rows(model, nl) == 5

  src = MOI.Utilities.Model{Float64}()
  x_src = MOI.add_variable(src)
  c_src = MOI.add_constraint(src, 2.0 * x_src + 4.0, MOI.EqualTo(7.0))
  indices = MOI.copy_to(model, src)
  @test MOI.get(model, MOI.NumberOfVariables()) == 1
  @test !MOI.is_valid(model, v)
  @test MOI.get(model, MOI.ConstraintFunction(), indices[c_src]) ≈ 2.0 * indices[x_src] + 4.0
  slack = MOI.add_variable(model)
  ci = MOI.add_constraint(model, 1.0 * slack - indices[x_src], MOI.EqualTo(0.0))
  @test MOI.Utilities.rows(model, ci) == 2
  @test model.lincon.bounds.lower == [3.0, 0.0]
  MOI.empty!(model)
  @test MOI.is_empty(model)
  @test !MOI.is_valid(model, ci)
end

@testset "Forward inner attributes and copy from the linear layer" begin
  model =
    NLPModelsJuMP.ModelWithLin(MOI.Utilities.Model{Float64}(), NLPModelsJuMP.LinearConstraints())
  @test MOI.supports_add_constrained_variables(model, MOI.Reals)
  @test MOI.supports_add_constrained_variables(model, MOI.Nonnegatives)
  @test MOI.supports_add_constrained_variable(model, MOI.GreaterThan{Float64})
  (x, y), c = MOI.add_constrained_variables(model, MOI.Nonnegatives(2))
  @test MOI.supports(model, MOI.VariableName(), MOI.VariableIndex)
  MOI.set(model, MOI.VariableName(), x, "x")
  @test MOI.get(model, MOI.VariableName(), x) == "x"
  @test MOI.supports(model, MOI.ConstraintName(), typeof(c))
  MOI.set(model, MOI.ConstraintName(), c, "cone")
  @test MOI.get(model, MOI.ConstraintName(), c) == "cone"
  f = 2.0 * x + y + 3.0
  scalar = MOI.add_constraint(model, f, MOI.LessThan(5.0))
  @test !MOI.supports(model, MOI.ConstraintName(), typeof(scalar))
  @test isempty(MOI.get(model, MOI.ListOfConstraintAttributesSet{SAF, MOI.LessThan{Float64}}()))
  @test MOI.get(
    model,
    MOI.ListOfConstraintsWithAttributeSet{SAF, MOI.LessThan{Float64}}(MOI.ConstraintFunction()),
  ) == [scalar]
  dest = MOI.Utilities.Model{Float64}()
  indices = MOI.copy_to(dest, model)
  @test MOI.get(dest, MOI.VariableName(), indices[x]) == "x"
  @test MOI.get(dest, MOI.ConstraintName(), indices[c]) == "cone"
  @test MOI.get(dest, MOI.ConstraintFunction(), indices[scalar]) ≈
        MOI.Utilities.map_indices(indices, f)
  @test MOI.get(dest, MOI.ConstraintSet(), indices[scalar]) == MOI.LessThan(5.0)
end

# Exercise LinAD with a backend whose public construction interface is copy_to.
struct CopyOnly <: MOI.ModelLike
  inner::MOI.Utilities.Model{Float64}
end

struct CopyOnlyAD <: MOI.Nonlinear.AbstractAutomaticDifferentiation end
MOI.Nonlinear.model(::CopyOnlyAD) = CopyOnly(MOI.Utilities.Model{Float64}())
MOI.copy_to(dest::CopyOnly, src::MOI.ModelLike) = MOI.copy_to(dest.inner, src)

@testset "Bulk-only inner model" begin
  model = MOI.Nonlinear.model(NLPModelsJuMP.LinAD(CopyOnlyAD()))
  @test !MOI.supports_incremental_interface(model)
  src = MOI.Utilities.Model{Float64}()
  unused, x = MOI.add_variables(src, 2)
  MOI.delete(src, unused)
  c = MOI.add_constraint(src, 2.0 * x + 1.0, MOI.LessThan(3.0))
  for _ = 1:2
    indices = MOI.copy_to(model, src)
    @test indices[x] == MOI.VariableIndex(1)
    @test MOI.Utilities.rows(model, indices[c]) == 1
    @test MOI.get(model, MOI.ConstraintFunction(), indices[c]) ≈ 2.0 * indices[x] + 1.0
    @test MOI.get(model, MOI.NumberOfConstraints{SAF, MOI.LessThan{Float64}}()) == 1
  end
end

end
