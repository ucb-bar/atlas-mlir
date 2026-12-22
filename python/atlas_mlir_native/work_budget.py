"""Native compiler work limits, independent of host scheduling."""

from merlin.compiler.semantic.target_binding import NativeCompilationError

TOOL_HANG_GUARD_SECONDS = 600


class CountedWorkExhausted(NativeCompilationError):
    def __init__(self, reason):
        super().__init__("resource_limit", reason)
