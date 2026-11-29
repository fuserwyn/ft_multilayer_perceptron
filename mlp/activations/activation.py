class Activation:
    def __call__(self, z):
        raise NotImplementedError

    def derivative(self, z):
        raise NotImplementedError
