import Mathlib

private theorem box_mul {a b c d x y l u : ℝ} (hx : a ≤ x ∧ x ≤ b) (hy : c ≤ y ∧ y ≤ d)
    (h : (l ≤ a*c ∧ a*c ≤ u) ∧ (l ≤ a*d ∧ a*d ≤ u) ∧
        (l ≤ b*c ∧ b*c ≤ u) ∧ (l ≤ b*d ∧ b*d ≤ u)) : l ≤ x*y ∧ x*y ≤ u := by
  obtain ⟨⟨h1,h2⟩,⟨h3,h4⟩,⟨h5,h6⟩,⟨h7,h8⟩⟩ := h
  have left : l ≤ a*y ∧ a*y ≤ u := by
    rcases le_total 0 a with ha | ha
    · exact ⟨h1.trans (mul_le_mul_of_nonneg_left hy.1 ha), (mul_le_mul_of_nonneg_left hy.2 ha).trans h4⟩
    · exact ⟨h3.trans (mul_le_mul_of_nonpos_left hy.2 ha), (mul_le_mul_of_nonpos_left hy.1 ha).trans h2⟩
  have right : l ≤ b*y ∧ b*y ≤ u := by
    rcases le_total 0 b with hb | hb
    · exact ⟨h5.trans (mul_le_mul_of_nonneg_left hy.1 hb), (mul_le_mul_of_nonneg_left hy.2 hb).trans h8⟩
    · exact ⟨h7.trans (mul_le_mul_of_nonpos_left hy.2 hb), (mul_le_mul_of_nonpos_left hy.1 hb).trans h6⟩
  rcases le_total 0 y with hy0 | hy0
  · exact ⟨left.1.trans (mul_le_mul_of_nonneg_right hx.1 hy0), (mul_le_mul_of_nonneg_right hx.2 hy0).trans right.2⟩
  · exact ⟨right.1.trans (mul_le_mul_of_nonpos_right hx.2 hy0), (mul_le_mul_of_nonpos_right hx.1 hy0).trans left.2⟩
