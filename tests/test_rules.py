import pytest

from shift_stock import ShiftStock


@pytest.mark.parametrize("action", [0, 1, 2])
@pytest.mark.parametrize("seed", range(6))
def test_opening_transition(seed, action):
    env = ShiftStock()
    env.reset(seed=seed)
    obs, reward, _, _, info = env.step(action)
    demand = info["demand"]
    sold = min(2, demand)
    expired = int(demand == 0)
    lost = max(0, demand - 2)
    assert obs[:2] == (int(demand <= 1), action)
    assert (info["sold"], info["expired"], info["lost"]) == (sold, expired, lost)
    assert reward == 4 * sold - action - 2 * expired - 3 * lost


def test_closing_order_has_no_salvage():
    env = ShiftStock()
    env.reset(seed=23)
    for _ in range(env.horizon - 1):
        env.step(0)
    obs, reward, ended, cut, info = env.step(2)
    assert ended and not cut and obs[-1] == 0
    assert obs[:2] == (0, 2)
    assert reward == -2 - 3 * info["demand"]
