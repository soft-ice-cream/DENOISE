# Teacher P training sources

| Stage | Original entry point | Updates |
| --- | --- | ---: |
| C backbone continuation | [train_dense.py](../unconditional_score/experiments/mechanical_score_tail_coverage_dsm/acceleration_transfer/dense_modal_pilot/train_dense.py) | 400 |
| Physical input head | [run.py](../unconditional_score/experiments/mechanical_score_tail_coverage_dsm/acceleration_transfer/modal_research_program/spectral_matched_atoms/run.py) | 768 |
| Physical dictionary synthesis head | [run.py](../unconditional_score/experiments/mechanical_score_tail_coverage_dsm/acceleration_transfer/modal_research_program/spectral_dictionary_synthesis/run.py) | 768 |

The original scripts retain the research layout and training checks. Use Python with NumPy, SciPy, and CUDA-enabled PyTorch. The C backbone accepts --stage train, and the synthesis head accepts train. See the protocol alongside each entry point.

A full rerun requires historical research inputs, including the BASE20 initialization, the long-tail warm-start checkpoint, the spectral context checkpoint, and the training and confirmation archives and caches. The original scripts check their paths and hashes. The released C checkpoint, physical heads, and templates are listed in the [weight manifest](manifest.json).
