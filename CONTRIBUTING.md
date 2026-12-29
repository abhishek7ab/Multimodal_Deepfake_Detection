# Contributing to DeepGuard

This is a fork of a [collaborative project](https://github.com/GaneshDeshmukh05/Multimodal_Deepfake_Detection). Preserve upstream attribution. A repository-wide license has not been established; confirm rights to contributed code, datasets and model artifacts before redistribution.

1. Create a focused branch and use Python 3.11.
2. For HTTP and prediction-contract changes, install the lightweight dependencies and run `python -m unittest discover -s tests -v` (see README).
3. For full inference changes, install `requirements.txt`, fetch permitted model weights with Git LFS and use synthetic or consented test samples.
4. Document the exact model/configuration, steps to reproduce, and actual test results. Do not report improved accuracy without a held-out evaluation.
5. Open a pull request explaining the change and its limitations. Upstream changes should be reviewed by the original maintainers.

Useful work includes reproducible model evaluation, artifact provenance, native media decoding robustness, accessibility and privacy-preserving deployment.
