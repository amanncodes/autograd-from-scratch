"""What happened during training, one entry per epoch."""


class History:
    def __init__(self):
        self.loss = []
        self.accuracy = []

    def add(self, loss, accuracy):
        self.loss.append(loss)
        self.accuracy.append(accuracy)

    def __len__(self):
        return len(self.loss)
