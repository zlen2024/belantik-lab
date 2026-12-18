import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset

/-- Word2Energy plan §5.B: after the feature map phi(w) (with real coordinates), the pair kernel is
`exp S_B = prod cosh * <phi w, phi v>`. If all three inner products are positive, Cauchy-Schwarz gives
`2 log <x,y> <= log <x,x> + log <y,y>`, i.e. `S(a,a) + S(b,b) >= 2 S(a,b)` up to the shared constant.
This encodes only the real-vector inequality, not the Python scorer, the sampler or the data fit. -/
theorem w2e_log_cauchy_schwarz {n : ℕ} (x y : Fin n → ℝ)
    (hxy : 0 < ∑ i, x i * y i) (hxx : 0 < ∑ i, x i * x i) (hyy : 0 < ∑ i, y i * y i) :
    2 * Real.log (∑ i, x i * y i) ≤ Real.log (∑ i, x i * x i) + Real.log (∑ i, y i * y i) := by
  have hcs : (∑ i, x i * y i) ^ 2 ≤ (∑ i, x i ^ 2) * (∑ i, y i ^ 2) :=
    Finset.sum_mul_sq_le_sq_mul_sq Finset.univ x y
  have hxx' : ∑ i, x i ^ 2 = ∑ i, x i * x i := by simp [sq]
  have hyy' : ∑ i, y i ^ 2 = ∑ i, y i * y i := by simp [sq]
  rw [hxx', hyy'] at hcs
  have h1 : Real.log ((∑ i, x i * y i) ^ 2) ≤ Real.log ((∑ i, x i * x i) * (∑ i, y i * y i)) :=
    Real.log_le_log (pow_pos hxy 2) hcs
  rw [Real.log_pow, Real.log_mul hxx.ne' hyy.ne'] at h1
  simpa using h1

#print axioms w2e_log_cauchy_schwarz
