# ShiftStock

A shop orders short-lived stock before learning the day's demand. Holding extra stock prevents lost sales but exposes older units to spoilage.

## Run locally

From the extracted project directory, using Python 3.11 or later and uv:

```sh
uv sync --extra dev
uv run pytest -v
uv run coverage run --branch --source=shift_stock -m pytest -q
uv run coverage report -m
uv run python -m shift_stock.benchmark
```

## Use the environment

```python
import gymnasium as gym
import shift_stock

env = gym.make(shift_stock.ENV_ID)
obs, info = env.reset(seed=7)
env.action_space.seed(7)
while True:
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    if terminated or truncated:
        break
env.close()
```

## Transition rules

A shift lasts 12 days. Observation is (expiring units, fresh units, days left), initially (1, 1, 12). Actions order 0, 1 or 2 units. Demand is independently uniform on 0 through 3 each day. Sell oldest stock first. Unsold old stock expires, remaining fresh stock ages, then the order arrives fresh for tomorrow. Each age bucket holds at most two units. Reward equals four times sales minus order quantity, twice the expired quantity, and three times lost demand. Closing inventory has zero salvage value. A final-day order still incurs cost.

The countdown is part of the state. Reaching zero is natural termination. Reset before the next action. The environment itself imposes no external time limit.

## Benchmark

The benchmark uses epsilon-greedy tabular Q-learning with learning rate 0.12, exploration probability 0.25, and undiscounted finite-horizon returns. Training uses 8,000 episodes (environment seeds 0–7,999, exploration seed 7). Each frozen policy sees the same 200 evaluation seeds, 20,000–20,199. The uniform random baseline uses a separate action generator. The stock rule orders two units unless two fresh units are already on hand, when it orders one. It orders zero on the last day. Unseen states and tied Q-values default to the lowest maximizing action.

## Test layout

- `tests/test_rules.py` checks individual transitions, action choices, reward components and closing behavior.
- `tests/test_integration.py` checks registration, Gymnasium contracts, reset handling and vector rollouts.
- `tests/test_quality.py` checks 100 seeded shifts for conservation, valid observations and replay.
- `tests/test_benchmark.py` checks the training and evaluation pipeline for repeatability.

## Evaluation report

[Download the project report](reports/ShiftStock_Report.pdf). The verification run passed 25 tests with 100% measured statement and branch coverage. [Per-test outcomes](reports/test-results.txt) and [held-out episode returns](reports/evaluation.csv) accompany the report.

---

## Architecture & Repository Map

```mermaid
flowchart TD
    root["ShiftStock"]
    root --> n0["src/ (7 files): Core source"]
    root --> n1["tests/ (5 files): Automated tests"]
    root --> n2["reports/ (3 files): Evaluation"]
    root --> n3[".github/ (1 files): GitHub Actions workflows"]
    root --> n4["pyproject.toml: Python project config"]
    root --> ci[".github Workflows (CI)"]
```

## Project Overview

| Attribute | Details |
| --- | --- |
| **Repository** | `ShiftStock` |
| **Status** | Active repository |
| **Files (tracked scope)** | 19 |
| **Primary Languages** | Python (7) |
| **Tests** | Included |
| **CI / Workflows** | GitHub Actions |
| **License** | Not specified |

## Repository Structure

| Path | Type | Files | Purpose |
| --- | --- | ---: | --- |
| `.github/` | Directory | 1 | GitHub Actions workflows and templates |
| `reports/` | Directory | 3 | Evaluation and audit reports |
| `src/` | Directory | 7 | Core source code |
| `tests/` | Directory | 5 | Automated test suite |
| `.gitignore` | File | 1 | Git ignore rules |
| `pyproject.toml` | File | 1 | Python project configuration and dependencies |
| `README.md` | File | 1 | Project documentation |

## Quick Reference Commands

| Task | Command |
| --- | --- |
| **Install (editable)** | `pip install -e .` |
| **Run tests** | `pytest` or `python3 -m unittest discover -s tests` |
