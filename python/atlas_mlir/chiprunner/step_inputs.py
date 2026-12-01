"""Qualify staged simulation with packaged inputs and an executed mutation."""
if __package__:
    from .kit_manifest import safe_path
else:
    from kit_manifest import safe_path

def qualify(bundle, logs, *, backend='sim', transport_factory=None):
    """Composed positive run and input-changing negative, each on a fresh session.

    A predicted numerical failure requires a completed changed output. An
    arbitrary runtime or transport exception cannot satisfy this gate.
    """
    if __package__:
        from . import composed
    else:
        import composed
    logs = safe_path(logs)
    positive = composed.execute(bundle, logs/'positive', backend=backend,
                                transport_factory=transport_factory)
    try:
        composed.execute(bundle, logs/'negative', backend=backend,
                         mutation=True, transport_factory=transport_factory)
    except composed.BoundaryError:
        return {'positive': positive, 'negative': 'expected numerical failure'}
    raise ValueError('input mutation did not change an authenticated output')
