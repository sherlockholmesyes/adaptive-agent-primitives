# Adaptive Agent Primitives

Small clean-room reference primitives for software-agent experiments.

This repository is intentionally neutral and public-safe:

- Apache-2.0 licensed.
- No private datasets, credentials, logs, or internal notes.
- No private methodology names or project identities.
- No copied working-system files from private repositories.
- No claim that these toy primitives are biological or neuroscience models.

## Included modules

- `bacteria_evolution`: compact population optimizer with mutation, recombination, and selection.
- `sparse_matrix`: pure-Python sparse vector and matrix utilities.
- `injector`: tiny dependency-injection container with singleton and factory providers.
- `mutating_neurons`: adaptive toy neurons with bounded mutation and population selection.
- `dopamine_neurons`: reward-modulated toy neurons with eligibility traces.

## Quick Start

```bash
python -m pip install -e .
python -m unittest discover -s tests
```

```python
from adaptive_agent_primitives import BacteriaEvolution, PopulationConfig

engine = BacteriaEvolution(PopulationConfig(size=16, dimensions=4, seed=7))
best = engine.run(lambda genome: -sum(value * value for value in genome), steps=10)
print(best.fitness, best.genome)
```

## Scope

The code is deliberately small. It is useful as a readable starting point,
teaching artifact, or testbed for agent infrastructure experiments. It is not
a production framework, not a large model runtime, and not a scientific model
of living systems.

