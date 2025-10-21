import numpy as np

class TestFunction:
    def __init__(self, lower, upper, minimum, param_len):
        self._lower_bound = lower
        self._upper_bound = upper
        self._real_minimum = minimum
        self._parameters_len = param_len

    def getLowerBound(self):
        return self._lower_bound

    def getUpperBound(self):
        return self._upper_bound

    def getParameterLen(self):
        return self._parameters_len

    def getRealMinimum(self):
        return self._real_minimum

    def inBound(self, x):
        x = np.asarray(x)
        return np.all((x >= self._lower_bound) & (x <= self._upper_bound))

    def clip(self, x):
        return np.clip(x, self._lower_bound, self._upper_bound)


class Rosenbrock(TestFunction):
    def __init__(self):
        super().__init__(-100, 100, [1, 1, 0], 2)

    def __call__(self, *arg):
        arg = np.ravel(arg)
        x, y = arg[0], arg[1]
        return (1 - x) ** 2 + 100 * (y - x ** 2) ** 2


class Easom(TestFunction):
    def __init__(self):
        super().__init__(-50, 50, [3.1415, 3.1415, -1], 2)

    def __call__(self, *arg):
        arg = np.ravel(arg)
        x, y = arg[0], arg[1]
        return -np.cos(x) * np.cos(y) * np.exp(-((x - np.pi) ** 2 + (y - np.pi) ** 2))


class Sphere(TestFunction):
    def __init__(self):
        super().__init__(-100, 100, [0, 0, 0], 2)

    def __call__(self, *arg):
        arg = np.ravel(arg)
        return np.sum(np.square(arg))


class Holder(TestFunction):
    def __init__(self):
        super().__init__(-10, 10, -19.2085, 2)

    def __call__(self, *arg):
        arg = np.ravel(arg)
        x, y = arg[0], arg[1]
        return -np.abs(np.sin(x) * np.cos(y) *
                       np.exp(np.abs(1 - np.sqrt(x ** 2 + y ** 2) / np.pi)))
