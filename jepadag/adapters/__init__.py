"""Adapters between jepadag and other systems.

* :mod:`jepadag.adapters.dyndag` -- read-only DYNDAG SQLite event-store reader and exact
  dilution audit (standard library only; never imports DYNDAG).
* :mod:`jepadag.adapters.intact` -- the INTACT-JEPA world-model adapter (imports torch
  lazily; the only jepadag module that may).

This package imports no adapter eagerly, so ``import jepadag.adapters`` never pulls in
torch; import the adapter you need explicitly.
"""
