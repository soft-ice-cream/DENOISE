# Fixed spatial-decomposition diagnostic after the ineligible development screen

All four new heads missed the predeclared development extra-pole criterion on split 273102. The original validation stays intact with BS as incumbent. This separate experiment tests the shape cost of the exploratory J correction and a parameter-free alternative. It cannot change the first trial. No training, new fitted filters, colour-specific thresholds, moving of modal cutoffs or post-hoc selection on confirmation.

## Signal space and controls

For each simultaneous response vector at each nonnegative Fourier frequency let b = BS, j = J and r = j-b. All are complex vectors of sensor amplitudes. If b is nonzero write c = b^H r / (b^H b), r_parallel = b c, r_perp = r - b c. Set c=0 for b=0. The common real direction b Re(c), common phase direction i b Im(c) and remaining orthogonal vector r_perp give a real orthogonal sum. Check numerical closure, energy, and conjugate symmetry. Equal channel SD holds for these simulations. Projection is Euclidean across sensors at each bin. Weight positive inside bins by two for Parseval. There is no dependence on frequency labels or clean signals.

Evaluate three parameter-free alternatives, using a single shared P1 call.

- Mean uses (b+j)/2. A control for reducing the size of the correction without changing its direction.
- Ray uses b max(0,1+Re(c)), the closest point to j on the nonnegative BS ray.
- Span uses b (1+c), the closest point to j in the complex span of b. It preserves the within-bin channel ratios but permits a common phase shift.
- Perp uses b+r_perp as a non-eligible diagnostic that retains channel-mixing changes alone.

If spectra are white, all alternatives equal U by the identity of BS and J with U. With coloured noise the frequency-dependent coefficients can modify across-bin pole fits even when preserving the direction at each bin. Nothing here implies preservation of modal residues. A decrease in a quadratic error alone does not qualify a candidate.

Separately after estimation, decompose ||j-x||² - ||b-x||² as the sum of 2 Re[(b-x)^H r_i]+||r_i||² across the three orthogonal parts. Report contributions in units of clean energy, together with raw, U, BS and J, held-out frequency F1, joint F1, weak recall, extras and relative complex FRF. Do not call these parts independent sources of physical noise.

## Isolation and decision

Use the same acceleration generator, R00 reader, teacher, supplied PSD, D/L and coupled innovations per 0/5 dB cell as phase B. Development uses 256 new structures, 64 per tier, split 273106, innovation seed 273126. Check identities vs earlier structures. Select only among Mean, Ray and Span. Require on this development split all of

1. Joint F1 above BS.
2. Weak frequency recall at least BS.
3. Complex FRF error below BS.
4. Extra count at most min(BS,U)+0.02.

Choose highest eligible joint F1, ties resolved in the listed order. If none qualify, archive as a mechanism diagnostic and stop there. Do not open this experiment's new confirmation. Otherwise freeze exactly one candidate before split 273107 (512 independent structures, 128 per tier, innovation seed 273127). No substitution of an arm after seeing those results. Primary contrast is joint F1 change vs BS on D/L at 0/5 dB averaged within each parent. Use 10000 parent-level paired resamples stratified by tier, seeds 273136/273137 for development/confirmation. Only a positive lower limit on the latter two-sided 95% interval with all three protection criteria retained on confirmation supports advancing. Other intervals are descriptive. Do not conflate repetitions with structures. No tuning on in-the-wild data.
