"""Clean adaptive primitives for small software-agent experiments."""

from .bacteria_evolution import BacteriaEvolution, Bacterium, Genome, PopulationConfig
from .dopamine_neurons import DopamineLayer, RewardNeuron
from .injector import Container, ResolutionError
from .mutating_neurons import MutatingNeuron, NeuronPopulation
from .sparse_matrix import SparseMatrix, SparseVector

__all__ = [
    "BacteriaEvolution",
    "Bacterium",
    "Container",
    "DopamineLayer",
    "Genome",
    "MutatingNeuron",
    "NeuronPopulation",
    "PopulationConfig",
    "ResolutionError",
    "RewardNeuron",
    "SparseMatrix",
    "SparseVector",
]

