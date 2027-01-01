"""Loss and accuracy curves. Needs matplotlib, imported only when used."""


def save_curves(history, path, title=""):
    from matplotlib.figure import Figure

    epochs = range(1, len(history) + 1)
    figure = Figure(figsize=(10, 4), layout="constrained")
    left, right = figure.subplots(1, 2)
    left.plot(epochs, history.loss)
    left.set(xlabel="epoch", ylabel="loss")
    right.plot(epochs, history.accuracy)
    right.set(xlabel="epoch", ylabel="accuracy", ylim=(0, 1.05))
    figure.suptitle(title)
    figure.savefig(path, dpi=120)
