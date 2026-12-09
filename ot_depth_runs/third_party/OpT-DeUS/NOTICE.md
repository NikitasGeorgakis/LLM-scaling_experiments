# Third-party code: OpT-DeUS (OT-DUS)

Source: https://github.com/voalmciaf/OpT-DeUS, commit
930c5d84ef555cb284b0efadf4f49e28e8afc058 (16 March 2026), file `Model/OT-DUS.py`.
Authors: Cao, Wang & Aletras, "Optimal transport depth up-scaling"
(Findings of EMNLP 2026; arXiv:2508.08011).
Licence: Apache License 2.0, copied unchanged in `LICENSE` (sha256
c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4).
`Model/OT-DUS.py` at that commit has sha256
6cf4a59101253d33b6b4dfb2d782820ba3c1806169947b4bed7823a79efa6640.

Files derived from it in this repository:

* `third_party/OpT-DeUS/ot_dus_reference.py` -- the functions `compute_ot_mapping`,
  `apply_mapping` and `average_weight_ot`, copied verbatim (test reference only).
* `r8_constructions.py` -- `compute_ot_mapping`, `otdus_fuse` and `build_otdus`
  port `average_weight_ot` and the zero-initialisation lines. Changes, stated as
  required by Section 4(b) of the licence:
  1. the fusion takes the two layers' state dicts instead of a model and indices;
  2. the uniform marginals are created on the cost matrix's device and dtype
     (the released script runs on CPU in float32);
  3. `ot.sinkhorn` is called with `log=True` to record diagnostics (the returned
     plan is unchanged);
  4. added: the `aligned` variant (barycentric projection of every plan), a
     switch for the zero-initialisation, and diagnostics.

`test_r8.py` checks that the port with `variant="released"` on CPU reproduces
`average_weight_ot` exactly (`torch.equal` on every fused tensor).
