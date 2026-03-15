"""
Lecture 'Intelligent Systems' Neural Network Practical Assignment Support module
"""

import numpy as np


def ext_x(x):
    """
    Extend input vector x by an additional 1 at the end to support extended weight vectors
    """
    result = np.empty((len(x)+1, 1))
    result[-1, 0] = -1
    result[0:-1, :] = x
    return result

class NNMetaLayer:
    """
    Base Layer to support generic Neural Network Layers, which may be added to a network. They will be instantiated
    based on the network they are added to.
    """
    def __init__(self, layer_impl, size=None, **params):
        self.size = size
        self.params = params
        self.layer_impl = layer_impl

    def __call__(self, layer, rng):
        """
        Instantiate the layer based on the previous layer and a random number generator
        """
        return self.layer_impl(layer.out_dim, self.size, rng, **self.params)


class NNLayer:
    """
    Base instantiated Neural Network Layer
    """
    def __init__(self, in_dim, out_dim):
        self.in_dim = in_dim
        self.out_dim = out_dim

    def check_prev(self, layer):
        """
        Check the layer for compatibility with the previous layer
        """
        return layer.out_dim != self.in_dim

    def check_next(self, layer):
        """
        Check the layer for compatibility with the next layer
        """
        return layer.in_dim != self.out_dim

    def __call__(self, x):
        """
        Execute the layer on the input vector.
        """
        raise NotImplementedError()

    def backprop(self, x, delta):
        """
        Execute backpropagation on the layer based on the feed forward step.
        """
        raise NotImplementedError()

    def __str__(self):
        return f": {self.in_dim} -> {self.out_dim}"


class DenseLayer(NNMetaLayer):
    """
    Dense Layer (fully connected layer)
    """
    def __init__(self, size):
        assert size <= 20, "Layer too wide"
        super().__init__(DenseLayer.DenseLayerRealization, size)

    class DenseLayerRealization(NNLayer):
        """
        Implementation of fully connected layer
        """
        def __init__(self, in_dim, out_dim, rng, **_):
            super().__init__(in_dim, out_dim)
            self.weights = 2*rng.random((out_dim, in_dim+1))-1

        def __call__(self, x):
            assert x.shape == (self.in_dim, 1), f"input vector has wrong shape: {x.shape} <-> {(self.in_dim, 1)}"
            y = self.weights@ext_x(x)
            assert y.shape == (self.out_dim, 1), f"output vector has wrong shape: {y.shape} <-> {(self.out_dim, 1)}"
            return y

        def __getitem__(self, index):
            if index is not list or index is not tuple:
                index = (index,)
            return self.weights.__getitem__(*index)

        def __setitem__(self, index, val):
            if index is not list or index is not tuple:
                index = (index,)
            self.weights.__setitem__(*index, val)

        def backprop(self, x, delta):
            delta_prev = (self.weights.T@delta)[:-1, :]
            dw = ext_x(x).T*delta
            assert delta_prev.shape == (self.in_dim, 1), f"delta has wrong shape: {delta_prev.shape} <-> {(self.in_dim, 1)}!"
            assert dw.shape == self.weights.shape, f"weight update has wrong shape: {dw.shape} <-> {self.weights.shape}"
            return delta_prev, dw

        def __str__(self):
            return "Dense Layer"+super().__str__()


class ActivationLayer(NNMetaLayer):
    """
    Generic Activation Layer
    """
    def __init__(self, name, f, df):
        super().__init__(ActivationLayer.ActivationLayerRealization, name=name, f=f, df=df)

    class ActivationLayerRealization(NNLayer):
        """
        Generic Activation Layer Implementaton
        """
        def __init__(self, in_dim, _, rng, **params):
            super().__init__(in_dim, in_dim)
            self.f = params["f"]
            self.df = params["df"]
            self.name = params["name"]
            self.weights = None

        def __call__(self, x):
            y = self.f(x).astype(float)
            assert y.shape == (self.in_dim, 1), f"output has wrong shape: {y.shape} <-> {(self.in_dim, 1)}!"
            return y

        def backprop(self, x, delta):
            delta = self.df(x).astype(float)*delta
            assert delta.shape == (self.in_dim, 1), f"delta has wrong shape: {delta.shape} <-> {(self.in_dim, 1)}!"
            return delta, None

        def __str__(self):
            return self.name+super().__str__()


class NN:
    """
    Feed forward Neural Network with backpropagation training
    """
    class InputLayerRealization(NNLayer):
        """
        Implementation of the input layer (conversion to numpy vectors)
        """
        def __init__(self, unused, dim, _):
            assert unused is None, f"Input argument specified, which is invalid! {unused} != None"
            super().__init__(None, dim)
            self.weights = None

        def __call__(self, x):
            x = np.array(x).reshape(-1, 1)
            if x.shape != (self.out_dim, 1):
                raise RuntimeError(f"Input {x} not compatible to NN: {x.shape[0]} <-> {self.out_dim}")
            return x

        def backprop(self, x, delta):
            return np.ones_like(x)

        def __str__(self):
            return "Input"+super().__str__()

    def __init__(self, in_dim, seed=None):
        self.rng = np.random.default_rng(seed)
        self.layers = [NN.InputLayerRealization(None, in_dim, self.rng)]

    def __add__(self, layer):
        """
        Add next Layer to Neural Network based on passed NNMetaLayer layer
        """
        assert len(self.layers) <= 5, "Network too deep"
        self.layers.append(layer(self.layers[-1], self.rng))
        return self

    def __delitem__(self, index):
        """
        Delete a layer from the Neural Network
        """
        del self.layers[index]

    def __getitem__(self, index):
        """
        Access an existing layer
        """
        return self.layers[index]

    def __setitem__(self, index, layer):
        """
        Replace existing layer with passed NNMetaLayer
        """
        self.layers[index] = layer(self.layers[index-1], self.rng)

    def get_weights(self):
        """
        Extract weights from all layers
        """
        return [x.weights if type(x) is DenseLayer.DenseLayerRealization else [] for x in self.layers]

    def __call__(self, x, backprop_data=None):
        """
        Execute feed forward step of neural network. If passed backprop_data will contain necessary information for
        backprop step after execution
        """
        f = x
        last_layer = None
        for i, layer in enumerate(self.layers):
            if last_layer is not None and not layer.checkPrev(last_layer):
                raise RuntimeError(f"Layer {i-1} {last_layer} and Layer {i} {layer} are not compatible!")
            try:
                if backprop_data is not None:
                    backprop_data["x"][i] = f
 
                assert i == 0 or type(f) is np.ndarray, f"Layer {i} {layer}: input {f} of type {type(f)} is not numpy.ndarray!"

                f = layer(f)

                assert type(f) is np.ndarray, f"Layer {i} {layer}: output {f} of type {type(f)} is not numpy.ndarray!"

                if backprop_data is not None:
                    backprop_data["f"][i] = f

            except Exception:
                print(i, layer)
                raise
        return f[:, 0]

    def update_weights(self, update):
        """
        Update weights of network with new weights from update
        """
        for i, layer in enumerate(self.layers):
            if update[i] is not None:
                layer.weights += update[i]

    def train_element(self, x, y, debug=False):
        """
        Train the network with a single training instance (x, y). Return weight changes and backprop data.
        """
        backprop_data = {}

        all_f = (len(self.layers))*[None]
        all_x = (len(self.layers))*[None]

        backprop_data = {"f": all_f, "x": all_x}

        delta = (len(self.layers)+1)*[None]
        dw = len(self.layers)*[None]

        self(x, backprop_data)
        delta[len(self.layers)] = y-all_f[-1]

        if debug:
            print("X", all_x)
            print("F", all_f)
            print(len(self.layers), delta)

        for i, layer in reversed(list(enumerate(self.layers))[1:]):
            try:
                delta[i], dw[i] = layer.backprop(all_x[i], delta[i+1])
            except Exception as e:
                print(i, layer)
                raise e

        return dw, delta[-1], all_f, all_x

    def train(self, dataset, eta, epsilon, n, plot=None, output=True):
        """
        Train the network with a training setand learning rate eta for at most n epochs or if error is smaller then epsilon
        """
        if output:
            print(f"Starting NN training with:\n\teta    : {eta}\n\tepsilon: {epsilon}\n\tn      : {n}")
        for i in range(n):
            all_e = np.zeros((self.layers[-1].out_dim, 1))
            for data in zip(dataset["X"], dataset["O"]):
                dw, e, _, _ = self.train_element(*data)
                dw = [w*eta if w is not None else None for w in dw]
                self.update_weights(dw)
                all_e += e**2
            rmse = np.average(np.sqrt(all_e))
            if plot is not None:
                plot.update(rmse)
            if output and i % (n/10) == 0:
                print(f"Epoch {i}: {rmse}")
            if rmse < epsilon:
                break

SigmoidLayer = ActivationLayer("Sigmoid", lambda x: (1+np.exp(-x))**-1, lambda x: np.exp(-x)/(1+np.exp(-x))**2)
ReLULayer = ActivationLayer("ReLU", lambda x: (x >= 0)*x, lambda x: x >= 0)
BoolLayer = ActivationLayer("Bool", lambda x: x >= 0, np.ones_like)
