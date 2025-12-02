import math

class Layer:

    def __init__(self, weights: list[list[float]], biases: list[float]) -> None:
        if len(weights) != len(biases):
            raise ValueError

        self.weights = weights
        self.biases = biases

    @staticmethod
    def sigmoid(value) -> float:
        return 1 / (1 + math.exp(-value))

    @staticmethod
    def perceptron(inputs, weights, bias) -> float:
        ziped_values = [i * j for i, j in zip(inputs, weights)]
        return Layer.sigmoid(sum(ziped_values) + bias)

    def calculate(self, inputs: list[float]) -> list[float]:
        layer = zip(self.weights, self.biases)
        return [Layer.perceptron(inputs=inputs, weights=l[0], bias=l[1]) for l in layer]
