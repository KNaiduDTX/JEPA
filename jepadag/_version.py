"""Package version constants for jepadag (standard library only, no imports).

``__version__`` is the package release string.  ``LOG_FORMAT`` names the event-payload
format written by :class:`jepadag.runner.Runner`; it is recorded in every ``RUN_STARTED``
event.  ``SUPPORTED_LOG_FORMATS`` lists the formats this version folds:
:meth:`jepadag.graph.Graph.apply` refuses (``FormatError``) a ``RUN_STARTED`` event that
declares any other format.  A ``RUN_STARTED`` payload without a ``format`` field is still
accepted (hand-written and pre-format logs), so the check is fail-closed only for logs
that declare a format.

Format history
  * ``jepadag.log/1`` -- jepadag 0.1.0.
  * ``jepadag.log/2`` -- adds the optional payload fields ``address`` (``NODE_CREATED``,
    ``JOIN_DECLARED``, spec records), ``effect``/``numerics`` (``ACTIVITY_RECORDED``,
    ``ACTIVITY_PINNED``), the event types ``INTERVENTION_BOUND`` and ``RUN_RESUMED``, and
    closes a run for ``ext:`` events (a run that declares ``/1`` still accepts and ignores
    ``ext:`` events after it closed, as 0.1.0 did).  Every new field is written only when set, so a
    ``/2`` log that uses none of them differs from a ``/1`` log only in the declared
    format and version strings; ``/1`` logs fold and verify with unchanged hashes.
"""

__version__ = "0.2.0"

#: Identifier of the event-payload format written by this version of the runner.
LOG_FORMAT = "jepadag.log/2"

#: Formats this version can fold (see the module docstring).
SUPPORTED_LOG_FORMATS = ("jepadag.log/1", "jepadag.log/2")
