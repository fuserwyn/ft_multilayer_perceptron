class SGD:
    def step(self, layers, dW, db, learning_rate):
        for layer, grad_w, grad_b in zip(layers, dW, db):
            layer.W -= learning_rate * grad_w
            layer.b -= learning_rate * grad_b
