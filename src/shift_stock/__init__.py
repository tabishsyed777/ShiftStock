"""A finite-horizon perishable inventory environment."""

import gymnasium as gym
from gymnasium import spaces

ENV_ID = "ShiftStock-v0"


class ShiftStock(gym.Env):
    """Order inventory before observing demand. Stock lasts two sales periods."""

    metadata = {"render_modes": []}
    horizon = 12

    def __init__(self):
        super().__init__()
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Tuple((
            spaces.Discrete(3), spaces.Discrete(3),
            spaces.Discrete(self.horizon + 1),
        ))
        self.remaining = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.old, self.fresh = 1, 1
        self.remaining = self.horizon
        return self._observation(), {}

    def _observation(self):
        return self.old, self.fresh, self.remaining

    def step(self, action):
        if self.remaining == 0:
            raise gym.error.ResetNeeded("Call reset() before starting another shift")
        if not self.action_space.contains(action):
            raise ValueError(f"Expected action 0, 1 or 2, got {action!r}")
        action = int(action)
        demand = int(self.np_random.integers(0, 4))
        sold_old = min(self.old, demand)
        sold_fresh = min(self.fresh, demand - sold_old)
        sold = sold_old + sold_fresh
        expired = self.old - sold_old
        lost = demand - sold
        self.old, self.fresh = self.fresh - sold_fresh, action
        reward = 4 * sold - action - 2 * expired - 3 * lost
        info = dict(demand=demand, sold=sold, expired=expired, lost=lost)
        self.remaining -= 1
        return self._observation(), float(reward), self.remaining == 0, False, info


gym.register(id=ENV_ID, entry_point="shift_stock:ShiftStock")
