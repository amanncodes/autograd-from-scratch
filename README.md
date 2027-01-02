# autograd-from-scratch

A small deep learning library written from scratch, built so you can see the
gradients. This is **v8: CNN and SIREN**.

## What it does

- `Value`: add, subtract, multiply, divide, negate, constant powers
- `tanh`, `relu`, `exp`, `log`
- `backward()` using a loop-based topological sort
- Text and Graphviz printouts with values and gradients
- `softplus`, for a cross-entropy that cannot overflow
- `Neuron`, `Layer`, `MLP`, MSE and binary cross-entropy, mini-batch SGD
- XOR, moons and circles datasets, with loss and accuracy curves
- A live playground in the browser (FastAPI and a JavaScript canvas)
- `Tensor`: NumPy autograd with broadcasting and matrix multiply
- `TensorMLP` and softmax cross-entropy; the playground now trains on these
- Iris, Wine, Breast Cancer, 8x8 digits and CSV upload
- Train, validation and test splits, standardisation, PCA, confusion matrix,
  precision and recall

`Value` is plain Python, `Tensor` uses NumPy. PyTorch is used in tests only.

## Setup

Python 3.9 or newer (PyTorch may need a newer one).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Try it

```bash
python examples/worked_example.py
python examples/train.py moons   # or xor, circles
pytest                           # pytest -m "not slow" skips the long runs
```

The PyTorch tests are skipped if PyTorch is not installed. The engine is only fully
checked when they run and pass.

To draw the graph, if Graphviz is installed:

```bash
dot -Tpng worked_example.dot -o worked_example.png
```

## Two engines

`Value` works on one number at a time and keeps the maths visible. `Tensor` does
the same chain rule on whole arrays. Started from the same weights, they reach
the same result. Compare their speed with:

```bash
python examples/benchmark.py
```

## Playground

```bash
python -m autograd_from_scratch.app
```

Open http://127.0.0.1:8000 and press Start learning. Press Ctrl+C in the terminal to stop.
Use `--port 8001` if port 8000 is taken.

- Learning speed and batch size apply to the run in progress.
- Other controls start a new run, which also removes the points you added.
- The Rewind slider replays earlier rounds. Continue carries on from the latest one.
- It holds one run in memory, so it is for use on your own computer.

## Real datasets

```bash
python examples/real.py
```

Rows are split 60/20/20 into train, validation and test, class by class. Scaling
and PCA are fitted on the training rows only. Choose settings by looking at
validation scores, and look at the test score last.

In the playground, the "2D summary (PCA)" and "Two measurements" views train on just those two
numbers, so the boundary shows the whole model but accuracy can be lower than
with all features.

A CSV needs a header row, numeric feature columns and a target column with 2 to
10 classes. Text feature columns are left out. Limits: 5,000 rows, 100 columns
and about 2 MB. The file goes only to the server on your computer.

## Look inside

- **Look inside** shows the network diagram, each neuron's response, how a layer
  rearranges the data, and how large the gradients are in every layer.
- **Step by step** animates the forward and backward passes on small graphs.
- The sigmoid button builds a six-layer sigmoid network. A sigmoid's slope is at
  most 0.25 and each layer multiplies one in, so early layers get tiny
  gradients and learn slowly.

## Compare and tune

Two networks train on the same dots, side by side. Choose for each one the
optimiser (SGD, Momentum, RMSProp, Adam), learning-rate schedule, weight decay,
dropout and early stopping. The starting settings show overfitting: 40 training
dots and a large network, with weight decay on network B only.

The "new dots" are a validation set. Early stopping picks its round using them,
so its score on them is a little optimistic.

The loss landscape is a flat slice through hundreds of dimensions, along the two
directions in which the weights moved the most. Read it as a sketch.

## Pictures

- **Read my digit** in the website reads a digit you draw with a CNN and an MLP,
  and shows the CNN's filters and feature maps. The trained weights are included.
- **Redraw a picture** trains a sine network (SIREN) and a ReLU network to
  reproduce an image or a wiggly line.

```bash
python examples/mnist.py          # downloads MNIST and retrains both networks
python examples/mnist.py --save   # also replaces the model the website uses
python examples/siren.py          # compares sine and ReLU errors
```

With seed 0 and 5 epochs, the CNN (52,266 parameters) scored 99.11% on the MNIST
test set and the MLP (50,890 parameters) 97.67%.

MNIST is by Yann LeCun, Corinna Cortes and Christopher Burges. The model file
holds 30 of its test images as examples.

Convolution here uses stride 1 only, and pooling blocks do not overlap.

## Use

```python
from autograd_from_scratch import Value

x = Value(0.5)
y = (x * 3 - 1).tanh()
y.backward()
print(y.data, x.grad)
```

## How backward() works

1. Sort the graph so that every node comes after its parents.
2. Set the output's gradient to 1.
3. Walk the list in reverse, applying each node's local chain rule.

Gradients are added with `+=`, because a value used twice receives a share from
each use.

## Limits

- `Value` is slow for large networks; use `Tensor` and `TensorMLP` for those.
- `@` takes 2D tensors only.
- The exponent in `x ** n` must be a plain number.

## Roadmap

- [x] v1 Scalar autograd
- [x] v2 MLP and training
- [x] v3 Live playground
- [x] v4 Tensor engine
- [x] v5 Real datasets
- [x] v6 Network X-ray
- [x] v7 Optimisation lab
- [x] v8 CNN and SIREN
- [ ] v9 Shareable product
