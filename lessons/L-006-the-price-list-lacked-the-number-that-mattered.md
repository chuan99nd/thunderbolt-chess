# L-006 — The price list did not contain the number that mattered

**Situation.** Converting a 2,000,000 VND cap into GPU-hours on Colab.

**Problem.** The official page gives only the price of compute units. How
fast each GPU burns them is unpublished, and users reported the rates rising
without notice. The page also returned an empty shell to an automated fetch.

**What we did.** Opened the page in a real browser for the official facts,
took community measurements for the rates and labelled them unverified, and
planned on the cautious end.

**Result.** A budget of 600 units, bought 100 at a time, with the real rate
read in the interface and logged at every session (D-004).

**Lesson.** Separate what the vendor guarantees from what users observed.
Plan on the guaranteed part and re-read the rest at the moment of use.

*2026-12-29 · prices verified, rates not · `docs/COMPUTE.md` section 4*
