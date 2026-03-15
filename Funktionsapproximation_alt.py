"""
Bitte schauen Sie sich erst die Erklärungen zu diesem Code in den folgenden Notebooks an:
- README.ipynb
- Funktionsapproximation.ipynb
"""
import time

import numpy as np
from copy import deepcopy as copy
from jupyterplot import ProgressPlot

from is_nn.nn import NN, DenseLayer, SigmoidLayer, ReLULayer, BoolLayer
from is_nn.tests import *


if __name__ != "__main__":
    exit


poly_data = create_poly_data(deg=3, n=100, seed=1234)

# TODO @students: Define the Neural Network and the Learning Rate
PolyNet = NN(1)
PolyNet += DenseLayer(18)
PolyNet += SigmoidLayer
PolyNet += DenseLayer(15)
PolyNet += SigmoidLayer
PolyNet += DenseLayer(1)

#weights = PolyNet.get_weights()
#print(weights[3][5])
eta = 0.2

error = PolyNet.train(poly_data, eta, 1e-3, 1000)

#print(weights[3][5])
result = execute_nn(PolyNet, poly_data)

print("Rooted Mean Squared Error: ", rmse(result))
print("Mean Absolute Error:", mae(result))
print("Accuracy:", acc(result))

tests = [
    Test(0, 3, 1000,  1235, 1   ),
    Test(1, 5, 1000,  3141, 0.2 ),
    Test(2, 3, 10000, 1000, 0.1 ),
    Test(3, 5, 10000, 1337, 0.1 ),
    Test(4, 5, 20000,   42, 0.05),
]
"""extra_tests = [
    Test(5, 7, 25000, 9999, 0.04),
    Test(6, 5, 15000, 7777, 0.03),
    Test(7, 9, 30000, 1111, 0.05),
    Test(8, 7, 35000, 4242, 0.02),
]"""
start = time.time()
run_tests(tests, PolyNet, eta)
#run_tests(extra_tests,PolyNet,eta)
elapsedTime = time.time() - start
print("Elapsed Time:", elapsedTime)
print("Rooted Mean Squared Error: ", rmse(tests[4].data))
print("Mean Absolute Error:", mae(tests[4].data))
print("Accuracy:", acc(tests[4].data))
