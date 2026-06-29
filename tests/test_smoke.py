import unittest

from adaptive_agent_primitives import (
    BacteriaEvolution,
    Container,
    DopamineLayer,
    MutatingNeuron,
    NeuronPopulation,
    PopulationConfig,
    RewardNeuron,
    SparseMatrix,
    SparseVector,
)


class SmokeTests(unittest.TestCase):
    def test_bacteria_evolution_improves_toward_origin(self) -> None:
        engine = BacteriaEvolution(PopulationConfig(size=12, dimensions=3, seed=7))
        best = engine.run(lambda genome: -sum(value * value for value in genome), steps=5)
        self.assertLessEqual(sum(value * value for value in best.genome), 3.0)

    def test_sparse_matrix_matvec(self) -> None:
        matrix = SparseMatrix.from_edges([(0, 0, 2.0), (0, 2, 3.0), (1, 1, 4.0)])
        out = matrix.matvec(SparseVector({0: 5.0, 2: 1.0}))
        self.assertEqual(out[0], 13.0)
        self.assertEqual(out[1], 0.0)

    def test_injector_resolves_singleton(self) -> None:
        container = Container()
        container.register_value("base", 3)
        container.register_singleton("double", lambda c: c.resolve("base") * 2)
        self.assertEqual(container.resolve("double"), 6)
        self.assertEqual(container.names(), ("base", "double"))

    def test_mutating_neuron_population(self) -> None:
        population = NeuronPopulation(
            [MutatingNeuron({"x": 0.1}), MutatingNeuron({"x": -0.1})],
            seed=3,
        )
        ranked = population.select(lambda neuron: neuron.fire({"x": 1.0}), keep=1)
        self.assertEqual(len(ranked), 2)
        self.assertEqual(len(population.neurons), 2)

    def test_reward_layer_updates(self) -> None:
        layer = DopamineLayer([RewardNeuron({"x": 0.0})])
        before = layer.values({"x": 1.0})[0]
        errors = layer.update({"x": 1.0}, reward=1.0, learning_rate=0.1)
        after = layer.values({"x": 1.0})[0]
        self.assertEqual(len(errors), 1)
        self.assertGreater(after, before)


if __name__ == "__main__":
    unittest.main()

