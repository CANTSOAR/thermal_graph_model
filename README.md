# Thermal Dynamic Graph Network MVP

This repository contains a PyTorch MVP implementation of the Phase 1 masked super-network architecture for a Thermal Dynamic Graph Network (TDGN).

The implementation includes:

- Learned base weights `W`
- Learned temperatures `T`
- Exponential moving averages `W_EMA` and `T_EMA`
- Edge masks for pruning
- Hidden-node activation masks for genesis events
- A mutation cycle that prunes cold edges and duplicates overloaded hidden units
- A graph-native DAG prototype with edge splice, node clone, leap-of-faith edge addition, and always-on temperature warming

## Layout

- `tdgn_mvp/config.py`: configuration dataclasses
- `tdgn_mvp/model.py`: TDGN layers and network
- `tdgn_mvp/graph.py`: graph-native TDGN prototype
- `tdgn_mvp/training.py`: helper utilities for optimization, EMA updates, and mutation cadence
- `examples/train_tdgn.py`: minimal RL graph-growth example

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch
python3 examples/train_tdgn.py
```

## Notes

This MVP is architecture-first. It is not tied to a specific RL algorithm, but the training API is designed so you can plug a PPO loss into the loop and then call:

1. `loss = tdgn_loss(policy_loss, model, lambda_temp)`
2. `loss.backward()`
3. `optimizer.step()`
4. `run_tdgn_maintenance(model, step, mutation_interval)`

The example uses a simple supervised target so the mutation and EMA pipeline can be validated without requiring an environment.
