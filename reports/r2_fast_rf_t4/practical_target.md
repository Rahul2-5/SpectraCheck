# Practical-use target for Phase 7

Status: Pending (proposed target; team and supervisor approval are not recorded).

Minimum validation accuracy: 0.80
Rationale: A validation accuracy of 80% is proposed as the minimum practical-use threshold for the validation-selected frequency SVM on the single Stable Diffusion v1.5 R2 dataset. It is a pre-test decision and must not be changed using held-out test results.
Agreed by: PENDING - team agreement has not been recorded.
Supervisor: PENDING - supervisor approval has not been recorded.
Decision date: PENDING
R2 scope acceptance: PENDING - acceptance of the treated-input R2 scope and its limitations has not been recorded.

The target is separate from statistical significance and does not change model
selection. The primary model remains `frequency_svm`; Phase 7 must compare its
held-out result with this target only after the target and R2 scope are approved.

To record the decision, set `Status: Agreed` and `R2 scope acceptance: Accepted`
(exactly those words), then fill in the names and the date. The freeze refuses
blank or placeholder values.
