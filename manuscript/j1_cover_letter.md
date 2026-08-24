# Cover letter — Journal of Manufacturing Systems

Dear Editor,

I submit "Offset-dominated versus structure-dominated domain shift determines whether
recalibration or retraining wins: a pre-transfer diagnostic validated across geometry,
alloy, and machine in laser powder bed fusion" for consideration as a research article.

**What is new.** Adapting a manufacturing surrogate to a new geometry, alloy, or machine
costs coupons, and the field's two levers, affine output recalibration and training-set
augmentation, differ by up to a factor of two in delivered accuracy at a five-coupon
budget, with the wrong choice actively degrading the model. Existing work commits to one
lever a priori: Funcke et al. (Metals 2026) demonstrate augmentation across machines;
recalibration is used without justification elsewhere. Negative-transfer research (Zhang
et al., IEEE/CAA JAS 2023; Wang et al., CVPR 2019) characterizes when transfer hurts but
supplies no prospective criterion tied to an engineering action. This paper shows that the
correct lever is predictable before any coupon is spent from a single quantity measurable
on a pilot lot, the offset fraction Bias-squared over MSE, and that this criterion selects
correctly in 17 of 20 transfer cases spanning three physically unrelated axes and three
public datasets (label-permutation p = 0.033). It also explains why: geometry shift on
these corpora is offset-dominated and recalibrates cheaply, while alloy and machine shift
are structure-dominated, where recalibration is ineffective or harmful.

**Why this journal, why now.** The contribution is a decision procedure for deploying
learned surrogates in qualification workflows, which is the systems-level question JMS
publishes rather than a new model architecture. Manufacturing programs are now committing
coupon budgets to model adaptation without a criterion for spending them.

**Disclosures.** All analyses use public datasets; code and result files are released
publicly and every number regenerates with fixed seeds. Companion conference papers,
submitted or in preparation for NAMRC 55 (Manufacturing Letters proceedings), report the
per-axis results on which this synthesis draws: the geometry-versus-provenance study, the
cross-alloy transfer matrix, and the machine-transfer study. This manuscript's
contribution, the unifying diagnostic and its cross-axis validation with cluster-aware
statistical testing, appears in none of them. A further companion manuscript on
group-aware conformal prediction uses the same corpora on a distinct question. No part of
this manuscript is under consideration elsewhere.

**Statistical transparency.** Section 3 reports the association under four tests of
increasing conservatism, including a within-axis permutation that the rank correlation
does not survive. The supported claim is stated accordingly as the discrete decision rule,
not a continuous scaling law.

Sincerely,
Md Manjurul Ahsan
School of Industrial and Systems Engineering, University of Oklahoma
ahsan@ou.edu
