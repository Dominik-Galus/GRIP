"""Continual evaluation of unlearning: metrics computed along the whole unlearning trajectory.

``stability_gap.t2i``: in-loop evaluation of text-to-image models (retain FID and CLIP score, forget score).
``stability_gap.cls``: in-loop evaluation of image classifiers (retain and forget accuracy).
``stability_gap.metrics_t2i`` / ``stability_gap.metrics_cls``: stability-gap metrics from the saved trajectories.
"""
