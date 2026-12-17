"""Package version constants for jepadag (standard library only, no imports).

``__version__`` is the package release string.  ``LOG_FORMAT`` names the event-payload
format written by :class:`jepadag.runner.Runner`; it is recorded in every ``RUN_STARTED``
event so a reader can refuse logs written in a format it does not understand.
"""

__version__ = "0.1.0"

#: Identifier of the event-payload format written by this version of the runner.
LOG_FORMAT = "jepadag.log/1"
