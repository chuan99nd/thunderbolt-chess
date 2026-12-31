# L-022 — A check made at step 0 cannot see a part that starts at zero

**Situation.** Two new model versions add a bias to the attention scores.
The bias starts at zero so that step 0 equals the control's. Training may
replace attention by kernels of our own, after a check that they give
PyTorch's numbers on the network as built.

**Problem.** The kernels know no bias. They recognise a layer by the names
of its parts, and the new layers kept those names. The check would have
passed, because a zero bias changes nothing, and the training would then
have run without the bias: an arm that silently is the control.

**What we did.** It was seen while writing the plan, by reading how the
kernels pick their layers, not by a test. The new layers name their head
count differently, so the kernels refuse them; each version has a test that
the check refuses it and that the bias still counts with the kernels on.

**Result.** No run was lost. The two arms train with PyTorch's attention,
which the plan's budget states.

**Lesson.** "Equal at the start" and "checked at the start" cancel each
other. When a new part is zero at step 0, check whatever may replace or
skip it with that part set to random numbers, and make the replacement
refuse what it does not know by its form.

*2026-12-30 · caught before any run · [plan](../experiments/EXP-002-input-and-attention-arms/plan.md) section 5, `tests/test_board_transformer_1_1_0.py`*
