"""jepadag -- an event-sourced, replay-exact DAG substrate for JEPA world-model systems.

The core (standard library only) provides:

* :mod:`jepadag.canonical` -- strict canonical JSON with a codec registry (J1);
* :mod:`jepadag.log` -- hash-chained append-only event logs, in memory or SQLite (J0);
* :mod:`jepadag.graph` -- SSA node specs and the graph as a pure fold of the log (J2, J3);
* :mod:`jepadag.activities` -- content-addressed activities and the executor context (J4);
* :mod:`jepadag.runner` -- fail-closed dispatch, strict replay verification and exact
  counterfactuals (J3, J4, J5);
* :mod:`jepadag.determinism` -- fingerprints, regimes, probes and keyed RNG (J8).

On top of the core (also standard library only, re-exported here):

* :mod:`jepadag.selectors` -- pure phi-merge selectors with content-addressed identity (J6);
* :mod:`jepadag.attribution` -- exact Shapley / LOO / axioms and the verifier-player game;
* :mod:`jepadag.audit` -- exact dilution classification of recorded merges;
* :mod:`jepadag.hybrid` -- LLM-System-1 / JEPA-System-2 graphs: the validity-filtered phi
  executor (J7, J6), proposer/verifier executors, offline phi re-evaluation and attribution;
* :mod:`jepadag.variance` -- per-node flip rates by exact counterfactual resampling.

Every name in the ``__all__`` of the modules above is re-exported here under the same
name, with one exception: :data:`jepadag.selectors.VERSION` (the selector-semantics
version, not the package version) is exported as ``SELECTOR_VERSION``.

Imported explicitly, never from here (standard library only):

* :mod:`jepadag.games` -- :class:`~jepadag.games.CounterfactualGame`: coalition values by
  re-execution with common random numbers, stored attribution manifests;
* :mod:`jepadag.lifecycle` -- :func:`~jepadag.lifecycle.resume_run`: continue an
  interrupted run from its log.

Adapters are imported explicitly as well: :mod:`jepadag.adapters.dyndag` (DYNDAG store
audit, standard library only), :mod:`jepadag.adapters.llm` (LLM clients and executors,
standard library only) and :mod:`jepadag.adapters.intact` (torch, imported lazily).
Importing :mod:`jepadag` never imports torch.
"""

from ._version import LOG_FORMAT, __version__
from .activities import (
    FAILED_INPUT_KEY,
    ActivityConflict,
    ContextClosed,
    ActivityError,
    ActivityRecord,
    ActivityStore,
    Context,
    UnpinnedActivityError,
    activity_key,
    failed_input_record,
    is_failed_input,
)
from .attribution import (
    MAX_PLAYERS,
    Game,
    HelpHurt,
    argmin_closed_form,
    check_axioms,
    efficiency_ok,
    game_from_selector,
    help_hurt,
    loo,
    net_identity_check,
    null_player_ok,
    null_players,
    rank_game,
    shapley,
    symmetric_pairs,
    symmetry_ok,
    verifier_player_game,
)
from .audit import (
    DILUTION_KINDS,
    DilutionClass,
    audit_runs,
    classify_dilution,
    count_distinct_orderings,
    distinct_orderings,
    numeric_judge,
)
from .canonical import (
    SerializationError,
    canonical_bytes,
    canonical_dumps,
    canonical_loads,
    decode,
    register_codec,
    roundtrip,
    sha256_hex,
    to_canonical,
    unregister_codec,
)
from .determinism import (
    REGIMES,
    classify_regime,
    fingerprint,
    is_exact_regime,
    probe,
    rng_for,
    seed_for,
)
from .graph import (
    CycleError,
    Graph,
    GraphError,
    JoinSpec,
    NodeRecord,
    NodeSpec,
    NodeState,
    WriteOnceError,
    natural_sort_key,
    split_id,
)
from .hybrid import (
    PHI_RESERVED_KEYS,
    NonFiniteEnergy,
    PhiError,
    PhiEvaluation,
    PhiExecutor,
    PhiGame,
    PhiReplayMismatch,
    PhiView,
    ProposerExecutor,
    ValidityFilter,
    ValidityReport,
    VerifierExecutor,
    build_s1s2,
    phi_game,
    reevaluate_phi,
    verifier_ledger,
)
from .log import (
    GENESIS_HASH,
    ChainError,
    Event,
    EventLog,
    EventType,
    MemoryLog,
    SQLiteLog,
    verify_events,
)
from .runner import (
    CallCounts,
    ConfigurationError,
    CounterfactualViolation,
    ExecutionResult,
    OutputContractError,
    ReplayMismatch,
    ReplayReport,
    Runner,
    RunnerError,
    RunResult,
    TerminalError,
    load_run,
    verify_run,
)
from .selectors import (
    SELECTOR_TYPES,
    TIE_BREAKS,
    ArgminEnergy,
    Candidate,
    EmptyCandidates,
    EnergyAnchored,
    EnergyTieBreakMajority,
    EnergyWeightedVote,
    GreedyAnchored,
    MajorityVote,
    MalformedCandidate,
    Selection,
    Selector,
    SelectorError,
    SelectorIdentityMismatch,
    SelectorRegistry,
    UnknownSelector,
    candidates_from_outputs,
    get_normalizer,
    normalizer_names,
    order_candidates,
    register_normalizer,
    register_selector_type,
    selector_from_spec,
    selector_identity,
)
from .selectors import VERSION as SELECTOR_VERSION
from .variance import FlipRate, ResampleOutcome, node_flip_rate, terminal_outcome

__all__ = [
    "__version__",
    "LOG_FORMAT",
    # canonical
    "SerializationError",
    "canonical_bytes",
    "canonical_dumps",
    "canonical_loads",
    "decode",
    "register_codec",
    "roundtrip",
    "sha256_hex",
    "to_canonical",
    "unregister_codec",
    # log
    "GENESIS_HASH",
    "ChainError",
    "Event",
    "EventLog",
    "EventType",
    "MemoryLog",
    "SQLiteLog",
    "verify_events",
    # graph
    "CycleError",
    "Graph",
    "GraphError",
    "JoinSpec",
    "NodeRecord",
    "NodeSpec",
    "NodeState",
    "WriteOnceError",
    "natural_sort_key",
    "split_id",
    # activities
    "FAILED_INPUT_KEY",
    "ActivityConflict",
    "ContextClosed",
    "ActivityError",
    "ActivityRecord",
    "ActivityStore",
    "Context",
    "UnpinnedActivityError",
    "activity_key",
    "failed_input_record",
    "is_failed_input",
    # runner
    "CallCounts",
    "ConfigurationError",
    "CounterfactualViolation",
    "ExecutionResult",
    "OutputContractError",
    "ReplayMismatch",
    "ReplayReport",
    "RunnerError",
    "RunResult",
    "Runner",
    "TerminalError",
    "load_run",
    "verify_run",
    # determinism
    "REGIMES",
    "classify_regime",
    "fingerprint",
    "is_exact_regime",
    "probe",
    "rng_for",
    "seed_for",
    # selectors
    "SELECTOR_TYPES",
    "SELECTOR_VERSION",
    "TIE_BREAKS",
    "ArgminEnergy",
    "Candidate",
    "EmptyCandidates",
    "EnergyAnchored",
    "EnergyTieBreakMajority",
    "EnergyWeightedVote",
    "GreedyAnchored",
    "MajorityVote",
    "MalformedCandidate",
    "Selection",
    "Selector",
    "SelectorError",
    "SelectorIdentityMismatch",
    "SelectorRegistry",
    "UnknownSelector",
    "candidates_from_outputs",
    "get_normalizer",
    "normalizer_names",
    "order_candidates",
    "register_normalizer",
    "register_selector_type",
    "selector_from_spec",
    "selector_identity",
    # attribution
    "MAX_PLAYERS",
    "Game",
    "HelpHurt",
    "argmin_closed_form",
    "check_axioms",
    "efficiency_ok",
    "game_from_selector",
    "help_hurt",
    "loo",
    "net_identity_check",
    "null_player_ok",
    "null_players",
    "rank_game",
    "shapley",
    "symmetric_pairs",
    "symmetry_ok",
    "verifier_player_game",
    # audit
    "DILUTION_KINDS",
    "DilutionClass",
    "audit_runs",
    "classify_dilution",
    "count_distinct_orderings",
    "distinct_orderings",
    "numeric_judge",
    # hybrid
    "PHI_RESERVED_KEYS",
    "NonFiniteEnergy",
    "PhiError",
    "PhiEvaluation",
    "PhiExecutor",
    "PhiGame",
    "PhiReplayMismatch",
    "PhiView",
    "ProposerExecutor",
    "ValidityFilter",
    "ValidityReport",
    "VerifierExecutor",
    "build_s1s2",
    "phi_game",
    "reevaluate_phi",
    "verifier_ledger",
    # variance
    "FlipRate",
    "ResampleOutcome",
    "node_flip_rate",
    "terminal_outcome",
]

# -- core fold extensions (log format 2): appended exports ---------------------------------
from ._version import SUPPORTED_LOG_FORMATS  # noqa: E402
from .activities import EFFECTS, NON_REEXECUTABLE_EFFECTS, EffectRefused  # noqa: E402
from .determinism import invariance_probe, rng_for_address, seed_for_address  # noqa: E402
from .graph import FormatError  # noqa: E402

__all__ += [
    "SUPPORTED_LOG_FORMATS",
    "EFFECTS",
    "NON_REEXECUTABLE_EFFECTS",
    "EffectRefused",
    "invariance_probe",
    "rng_for_address",
    "seed_for_address",
    "FormatError",
]

# -- runner: intervention targets and fail-closed application (appended exports) -----------
from .runner import (  # noqa: E402
    ExpansionDropped,
    InterventionAddressMismatch,
    Target,
    UnappliedIntervention,
)

__all__ += [
    "ExpansionDropped",
    "InterventionAddressMismatch",
    "Target",
    "UnappliedIntervention",
]

# -- pure layer: selector code identity, threshold selectors, estimators (appended exports) -
from .attribution import (  # noqa: E402
    ShapleyEstimate,
    banzhaf,
    group_game,
    interaction_index,
    owen,
    selection_closed_form,
    selection_value_game,
    shapley_estimate,
)
from .audit import S2_FAILURE_KINDS, classify_s2_failure  # noqa: E402
from .selectors import (  # noqa: E402
    ANCHOR_BY,
    FALLBACKS,
    ON_MISSING_ANCHOR,
    Abstained,
    Abstention,
    FirstAccept,
    MissingAnchor,
    ThresholdAccept,
    selector_code_digest,
)

__all__ += [
    "ShapleyEstimate",
    "banzhaf",
    "group_game",
    "interaction_index",
    "owen",
    "selection_closed_form",
    "selection_value_game",
    "shapley_estimate",
    "S2_FAILURE_KINDS",
    "classify_s2_failure",
    "ANCHOR_BY",
    "FALLBACKS",
    "ON_MISSING_ANCHOR",
    "Abstained",
    "Abstention",
    "FirstAccept",
    "MissingAnchor",
    "ThresholdAccept",
    "selector_code_digest",
]

from .hybrid import (  # noqa: E402
    SAMPLING_MODES,
    FallbackAbstained,
    NonSeparableGame,
    SeparabilityReport,
    TooManyPlayers,
    UnseparableVerifier,
    budget_curve,
    value_field,
)

__all__ += [
    "SAMPLING_MODES",
    "FallbackAbstained",
    "NonSeparableGame",
    "SeparabilityReport",
    "TooManyPlayers",
    "UnseparableVerifier",
    "budget_curve",
    "value_field",
]

# Variance reports with intervals (WP5).  jepadag.games and jepadag.lifecycle are imported
# explicitly (``from jepadag.games import CounterfactualGame``), not from here.
from .variance import VarianceReport, flip_rate_interval, node_variance  # noqa: E402

__all__ += [
    "VarianceReport",
    "flip_rate_interval",
    "node_variance",
]

# -- integration: the remaining names of each re-exported module's __all__ ------------------
# (jepadag/tests/test_core_exports.py holds every module's __all__ to this list.)
from .activities import activity_key_tree  # noqa: E402
from .canonical import (  # noqa: E402
    CODEC_KEY,
    MAX_INT_DIGITS,
    as_tree,
    codec_names,
    dumps_tree,
    tree_sha256,
    validate_tree,
)
from .determinism import DETERMINISTIC_MODEL, EXACT_REGIMES, PURE, STOCHASTIC  # noqa: E402
from .graph import KEY_PATTERN, JoinRecord, is_node_id, make_id, spec_from_dict  # noqa: E402
from .log import compute_event_hash  # noqa: E402
from .runner import Executor  # noqa: E402
from .selectors import canonical_json, natural_key, sha256_of  # noqa: E402

__all__ += [
    "activity_key_tree",
    "CODEC_KEY",
    "MAX_INT_DIGITS",
    "as_tree",
    "codec_names",
    "dumps_tree",
    "tree_sha256",
    "validate_tree",
    "DETERMINISTIC_MODEL",
    "EXACT_REGIMES",
    "PURE",
    "STOCHASTIC",
    "KEY_PATTERN",
    "JoinRecord",
    "is_node_id",
    "make_id",
    "spec_from_dict",
    "compute_event_hash",
    "Executor",
    "canonical_json",
    "natural_key",
    "sha256_of",
]
