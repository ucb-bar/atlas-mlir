from merlin.compiler.frontend import ir


def rewrite(text, *edits):
    """Apply each edit to one parse of a placed program. A program no edit changes keeps its text."""
    module = ir.parse(text)
    changed = [edit(module) for edit in edits]
    return ir.print_generic(module) if any(changed) else text
