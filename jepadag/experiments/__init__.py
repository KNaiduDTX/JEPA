"""Reproducible measurement scripts built on jepadag (run them as modules from the INTACT
repository root, e.g. ``python -m jepadag.experiments.pairing_gap``).

* :mod:`jepadag.experiments.pairing_gap` -- legacy vs aligned Direct imagination against
  the ``get_cost`` verifier on random tiny INTACT models (needs torch).
* :mod:`jepadag.experiments.tie_share_model` -- a generative-model estimate of how many
  majority-vote dilutions are tie-decided rather than strict wrong pluralities (standard
  library only).  Its outputs are MODEL ESTIMATES, not measurements.
"""
