from random import Random

from shift_stock import ShiftStock


def test_seed_replay_and_conservation():
    env, replay = ShiftStock(), ShiftStock()
    for seed in range(100):
        actions = Random(seed)
        obs, _ = env.reset(seed=seed)
        replay.reset(seed=seed)
        for _ in range(env.horizon):
            action = actions.randrange(3)
            result = env.step(action)
            assert result == replay.step(action)
            new, reward, _, _, info = result
            assert env.observation_space.contains(new)
            assert sum(obs[:2]) + action == info["sold"] + info["expired"] + sum(new[:2])
            assert info["demand"] == info["sold"] + info["lost"]
            assert reward == 4 * info["sold"] - action - 2 * info["expired"] - 3 * info["lost"]
            obs = new
