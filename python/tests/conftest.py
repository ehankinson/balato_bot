from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def paired_fixture(blind):
    """A pair initialized with the same deterministic test baseline in each role."""
    from simulation.agent import PairedPolicy

    pair = PairedPolicy(blind.config, blind.limits)
    pair.policies['blind'] = blind
    pair.policies['shop'].load_state_dict({
        key: value for key, value in blind.state_dict().items()
        if not key.startswith('hand_head.')
    })
    return pair.to(next(blind.parameters()).device).train(blind.training)
