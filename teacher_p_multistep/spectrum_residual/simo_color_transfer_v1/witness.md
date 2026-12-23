# White-only diagnostic on the physical distribution

Fit a frozen observable residual function h(y,sigma) solely on the old white 5 dB development data, after the explicit out-of-range exclusions. Use a separate scalar multiplier on each of six bands of the denoiser and rejected residual in four time blocks. Each block solves an empirical weighted L2 projection. Weights are equal across parents and sensors within parent in squared noise units. Neither the new development split nor test labels are used to fit these coefficients. We store the Gram matrix and check the numerical rank and residuals. This is a moment test with hard analysis windows, not a candidate for deployment.

For a random sensor record with information I=(y, known sigma) define D=P1 and m=E[x|I]. Then

$$
E[(\|D-x\|^2-\|D+h-x\|^2)/(N\sigma^2)]
=E[(\|D-m\|^2-\|D+h-m\|^2)/(N\sigma^2)]
\le E[\|D-m\|^2/(N\sigma^2)].
$$

The equality follows from orthogonality to every I-measurable function in the expansion. Estimate the left side on active, unseen physical parents at 0 and 5 dB with parent-paired uncertainty. A positive lower confidence limit supplies a nonzero lower bound on recoverable squared error relative to the true conditional mean in this design. The test need not estimate m. A zero or negative result is inconclusive. The SD in the physical panel is signal dependent. The bound concerns the conditional mean with this information and does not imply a particular score identity for a prior independent of sigma. It cannot separate finite training effects from mismatch to the original training law.

Replay CE4 with the fixed white-only correction at every step on the same new coloured inputs; compare to CE4 with the unchanged P1 for attribution only. This tests the specific correctable white error rather than assuming the same h remains optimal on intermediate inputs or after a change of prior.
