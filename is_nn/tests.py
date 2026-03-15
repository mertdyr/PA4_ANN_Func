"""
Training and testing support module for practical task 3 of Intelligente Systeme
"""

from copy import deepcopy as copy
import numpy as np
from numpy.polynomial import Polynomial
import matplotlib.pyplot as plt


def create_poly_data(deg, n, seed=None):
    """
    Create training data based on polynomial of degree deg with n samples. Optionally seed the random number generator with seed for reproducability
    """
    rng = np.random.default_rng(seed)
    roots = rng.random(deg)*2-1
    p = Polynomial.fromroots(roots, [-1, 1])
    x, y = p.linspace(n)
    min_val = np.min(y)
    max_val = np.max(y)
    y -= (max_val + min_val)/2
    y /= (max_val - min_val)/2
    return {"X": x.reshape(-1, 1), "O": y.reshape(-1, 1)}


def plot(poly_data):
    """
    Plot the training set and the output of the neural network if existing.
    """
    plt.figure()
    ax = plt.gca()
    ax.plot(poly_data["X"], poly_data["O"], alpha=0.5, label="polynomial")
    if "Y" in poly_data:
        ax.plot(poly_data["X"], poly_data["Y"], color="red", alpha=0.5, label="NN")
    ax.grid()
    ax.legend()


def execute_nn(nn, data):
    """
    Execute the Neural Network on the training data. Produces a dictonary containing training data (X, O) and outputs (Y)
    """
    result = copy(data)
    result["Y"] = np.apply_along_axis(nn, 1, data["X"])
    return result


def rmse(data):
    """
    Compute rooted mean square error on training results
    """
    return np.sqrt(np.average((data["O"]-data["Y"])**2))


def mae(data):
    """
    Compute mean absolute error on training results
    """
    return np.average(np.abs(data["O"]-data["Y"]))


def acc(data, tresh=0.1):
    """
    Compute accuracy with classification treshold tresh  on training results
    """
    return np.count_nonzero(np.abs(data["O"]-data["Y"]) < tresh)/len(data["O"])


xor_data = {
    "X": ((0, 0),
          (0, 1),
          (1, 0),
          (1, 1)),
    "O": ((0,),
          (1,),
          (1,),
          (0,))
}


and_data = {
    "X": ((0, 0),
          (0, 1),
          (1, 0),
          (1, 1)),
    "O": ((0,),
          (0,),
          (0,),
          (1,))
}


class Test:
    """
    Test case for Neural Network based funktion approximation
    """
    def __init__(self, i, deg, n, seed, epsilon):
        self.i = i
        self.deg = deg
        self.n = n
        self.seed = seed
        self.data = create_poly_data(deg, 100, seed)
        self.epsilon = epsilon

    def __call__(self, nn, eta):
        nn = copy(nn)
        nn.train(self.data, eta, self.epsilon/2, self.n, output=False)
        self.data = execute_nn(nn, self.data)
        return rmse(self.data) < self.epsilon

    def plot(self):
        """
        Plot the test case and the result if the test was already executed
        """
        plot(self.data)

    def __str__(self):
        return f"Test Case {self.i}: NN({self.n:5d} epochs) on Polynomial({self.deg}, 100, {self.seed:4d}) < {self.epsilon:4.2f}"


def run_tests(tests, nn, eta):
    """
    Execute specified test cases tests on Neural Network nn with learning rate eta
    """
    result = len(tests)*[None]
    for i, test in enumerate(tests):
        result[i] = test(nn, eta)
        print(test, "->", result[i])
    return result
