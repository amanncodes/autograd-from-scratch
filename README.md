# autograd-from-scratch

**A neural network library built from scratch, with a website that lets anyone watch it learn.**

No PyTorch or TensorFlow inside. The maths is written by hand in Python and NumPy, and
PyTorch is used only in the tests, to check that the answers are right.

**Live demo:** _add your Render link here_

![A network learning to separate two crescents](docs/learn.gif)

## Contents

- [The idea](#the-idea)
- [What you can do](#what-you-can-do)
- [How it fits together](#how-it-fits-together)
- [The maths](#the-maths)
- [Results](#results)
- [Run it](#run-it)
- [Deploy on Render](#deploy-on-render)
- [Project layout](#project-layout)
- [Limits](#limits)

## The idea

A neural network learns by repeating four steps: guess, measure how wrong the guess was,
work out how each number inside contributed to the mistake, and nudge those numbers.
The third step is **backpropagation**, and libraries usually hide it.

This project builds it in the open, in two engines that share one idea:

| Engine | Each node holds | Good for |
|---|---|---|
| `Value` | one number | reading and understanding the chain rule |
| `Tensor` | a NumPy array | training real networks quickly |

Everything else (layers, losses, optimisers, convolutions, the website) sits on top.

## What you can do

| Tab | What it shows |
|---|---|
| Watch it learn | The decision boundary forming, with loss, accuracy and a rewind slider |
| Look inside | Weights, gradients, neuron responses and hidden space |
| Step by step | Forward and backward passes, one box at a time |
| Compare and tune | Two networks side by side: optimisers, regularisation, loss landscape |
| Read my digit | A CNN and an MLP guess the digit you draw |
| Redraw a picture | A sine network (SIREN) against a ReLU network |

### Look inside

![Weights, neuron responses and shrinking gradients](docs/inside.gif)

### Step by step

![Backpropagation through one neuron](docs/backprop.gif)

### Compare and tune

![Overfitting on the left, weight decay on the right](docs/lab.gif)

### Read my digit

![A hand-drawn 3 being recognised](docs/digits.gif)

### Redraw a picture

![A sine network and a ReLU network redrawing a face](docs/redraw.gif)

## How it fits together

```mermaid
flowchart TD
    subgraph core["The library"]
        E["engine<br/>Value and Tensor"] --> N["nn<br/>layers, losses, optimisers, CNN, SIREN"]
        N --> T["train<br/>mini-batches, schedules, early stopping"]
        D["data<br/>toy sets, real sets, CSV, MNIST"] --> T
        T --> V["viz<br/>boundary, x-ray, landscape"]
    end
    subgraph web["The website"]
        S["FastAPI server<br/>one workspace per visitor"]
        J["Browser<br/>plain JavaScript and canvas"]
        J <-->|JSON| S
    end
    V --> S
```

### One training step

```mermaid
flowchart LR
    B["Take a batch"] --> F["Forward pass<br/>make guesses"]
    F --> L["Loss<br/>how wrong?"]
    L --> Z["Reset gradients"]
    Z --> P["Backward pass<br/>who is to blame?"]
    P --> U["Optimiser<br/>nudge the weights"]
    U --> B
```

### What `backward()` does

```mermaid
flowchart TD
    A["Start at the output"] --> B["Sort the graph so every node<br/>comes after its inputs"]
    B --> C["Set the output gradient to 1"]
    C --> D["Take the next node, last first"]
    D --> E["Add its share of gradient to each input"]
    E --> F{"Nodes left?"}
    F -->|yes| D
    F -->|no| G["Every node has its gradient"]
```

The sort uses a loop and a stack, so deep graphs cannot hit Python's recursion limit.

### A forward and backward pass

For `L = (a×b + c)²` with `a = 2`, `b = 3`, `c = 1`. Each box shows value and gradient.

```mermaid
flowchart LR
    a["a = 2<br/>grad 42"] --> m(("×"))
    b["b = 3<br/>grad 28"] --> m
    m --> d["d = 6<br/>grad 14"]
    d --> p(("+"))
    c["c = 1<br/>grad 14"] --> p
    p --> e["e = 7<br/>grad 14"]
    e --> s(("square"))
    s --> L["L = 49<br/>grad 1"]
```

## The maths

### Chain rule

If a value `x` feeds several nodes `y`, its gradient is the sum of what comes back from each:

```math
\frac{\partial L}{\partial x} = \sum_{y} \frac{\partial L}{\partial y} \cdot \frac{\partial y}{\partial x}
```

This is why the code uses `+=` and never `=`.

### Local slopes

| Operation | Slope used in the backward pass |
|---|---|
| `a + b` | 1 for each input |
| `a * b` | `b` for `a`, and `a` for `b` |
| `x ** n` | `n * x ** (n - 1)` |
| `tanh(x)` | `1 - tanh(x) ** 2` |
| `relu(x)` | 1 if `x > 0`, otherwise 0 |
| `sigmoid(x)` | `s * (1 - s)`, where `s = sigmoid(x)` |
| `exp(x)` | `exp(x)` |
| `log(x)` | `1 / x` |
| `softplus(x)` | `sigmoid(x)` |
| `sin(x)` | `cos(x)` |

### Matrices and broadcasting

For `Z = XW`, with `G` the gradient arriving at `Z`:

```math
\frac{\partial L}{\partial X} = G\,W^{\top} \qquad \frac{\partial L}{\partial W} = X^{\top} G
```

When NumPy stretches an input to fit (broadcasting), each element is used several times.
Its gradient is summed back down to the input's own shape.

### Layers and starting weights

```math
h = f(XW + b)
```

Weights start uniformly in `[-limit, limit]`:

```math
\text{Xavier (tanh, sigmoid): } \sqrt{\frac{6}{n_{in} + n_{out}}} \qquad \text{He (ReLU): } \sqrt{\frac{6}{n_{in}}}
```

### Losses

Mean squared error:

```math
L = \frac{1}{n}\sum_{i=1}^{n} (\hat{y}_i - y_i)^2
```

Binary cross-entropy, computed straight from the score `z` so it never takes `log(0)`:

```math
L = \frac{1}{n}\sum_{i=1}^{n} \left[ \log(1 + e^{z_i}) - y_i z_i \right]
```

Softmax cross-entropy for several classes, where `c` is the true class:

```math
L = -\frac{1}{n}\sum_{i=1}^{n} \log \frac{e^{z_{i,c_i}}}{\sum_k e^{z_{i,k}}}
```

### Optimisers

With gradient `g`, learning rate `η` and weight `w`. Weight decay adds `λw` to `g` first.

```math
\text{SGD: } w \leftarrow w - \eta g
```

```math
\text{Momentum: } v \leftarrow \beta v + g, \qquad w \leftarrow w - \eta v
```

```math
\text{RMSProp: } s \leftarrow \beta s + (1-\beta) g^2, \qquad w \leftarrow w - \eta \frac{g}{\sqrt{s} + \epsilon}
```

```math
\text{Adam: } m \leftarrow \beta_1 m + (1-\beta_1) g, \qquad s \leftarrow \beta_2 s + (1-\beta_2) g^2
```

```math
w \leftarrow w - \eta \frac{m / (1-\beta_1^t)}{\sqrt{s / (1-\beta_2^t)} + \epsilon}
```

### Dropout, schedules and early stopping

While training, each hidden output is kept with probability `1 - p`, and survivors are scaled up:

```math
\tilde{h} = \frac{h \odot \text{mask}}{1 - p}
```

The step schedule halves the rate at each quarter of the run. The cosine schedule glides from
the starting rate down to 1% of it. Early stopping halts after 30 epochs without a better
validation loss and restores the best weights.

### Why deep sigmoid networks learn slowly

A sigmoid's slope is never above 0.25. Backpropagation multiplies in one slope per layer
(along with the weights), so the signal reaching the first layers can become tiny.

### Convolution and pooling

A filter slides over the image and takes a weighted sum at each position:

```math
Y_{f,i,j} = b_f + \sum_{c}\sum_{u}\sum_{v} W_{f,c,u,v}\, X_{c,\,i+u,\,j+v}
```

Max pooling keeps the largest value in each 2×2 block, and only that value receives gradient.

### SIREN

```math
h = \sin\big(\omega_0 (Wx + b)\big)
```

The first layer's weights start within `±1/n`, later ones within `±√(6/n)/ω₀`
([Sitzmann et al., 2020](https://arxiv.org/abs/2006.09661)).

### Data preparation and scores

- Each column is standardised, `(x - mean) / std`, using training rows only.
- PCA keeps the two directions of greatest variance, also fitted on training rows only.
- **Precision:** of the rows predicted as a class, the share that really are that class.
- **Recall:** of the rows that really are a class, the share that were found.

### Loss landscape

A slice through weight space along the two directions in which training moved the most
([Li et al., 2018](https://arxiv.org/abs/1712.09913)):

```math
f(a, b) = L(\theta^{*} + a\,d_1 + b\,d_2)
```

### Checking the gradients

Every operation is compared with PyTorch and with finite differences:

```math
f'(x) \approx \frac{f(x+h) - f(x-h)}{2h}, \qquad h = 10^{-5}
```

## Results

Measured with fixed seeds. Timings depend on the machine.

**One training step of a 2-16-16-1 network**

| Batch size | `Value` | `Tensor` | Speed-up |
|---|---|---|---|
| 1 | 1.38 ms | 0.181 ms | 8x |
| 16 | 46.22 ms | 0.180 ms | 257x |
| 128 | 602.50 ms | 0.261 ms | 2,309x |

**Test accuracy** (60/20/20 split, all features, one hidden layer of 16)

| Iris | Wine | Breast Cancer | 8×8 digits |
|---|---|---|---|
| 90.0% | 100% | 98.2% | 95.3% |

These test sets are small (30 to 359 rows), so a single row moves the score noticeably.

**MNIST, 10,000 test images**

| Network | Parameters | Accuracy |
|---|---|---|
| CNN | 52,266 | **99.11%** |
| MLP | 50,890 | 97.67% |

**Overfitting** (40 training points, 400 rounds): the mistake score on new points was 0.63
without regularisation and 0.40 with weight decay. Lower is better.

**Redrawing pictures** (500 steps, mean squared error)

| Target | SIREN | ReLU |
|---|---|---|
| Face | below 0.00001 | 0.0148 |
| Ripples | below 0.00001 | 0.0108 |
| Checkerboard | below 0.00001 | 0.0638 |
| Wiggly line | below 0.00001 | 0.0119 |

## Run it

Python 3.9 or newer. PyTorch, used by the tests, may need a newer one.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m autograd_from_scratch.app
```

Open http://127.0.0.1:8000.

```bash
pytest                               # pytest -m "not slow" is quicker
python examples/worked_example.py    # the graph above, in the terminal
python examples/train.py moons       # also xor, circles
python examples/benchmark.py         # Value against Tensor
python examples/real.py              # test scores on real datasets
python examples/mnist.py             # downloads MNIST and trains both networks
python examples/siren.py             # SIREN against ReLU
```

Use it as a library:

```python
from autograd_from_scratch import Value

x = Value(0.5)
y = (x * 3 - 1).tanh()
y.backward()
print(y.data, x.grad)
```

## Deploy on Render

The repository includes `render.yaml`.

1. Push the code to GitHub.
2. In the [Render dashboard](https://dashboard.render.com), choose **New > Blueprint**.
3. Connect this repository and apply the Blueprint.
4. When the build finishes, open the `onrender.com` address Render shows.

On the [free plan](https://render.com/docs/free) the site sleeps after 15 minutes without
traffic and takes about a minute to wake. It has 0.1 CPU and 512 MB of memory, so training,
especially the lab and picture tabs, is much slower than on a laptop.

Each visitor gets a private workspace held in memory. The 20 most recently used are kept,
so run it with **one worker process**. A restart clears them all.

## Project layout

```text
autograd_from_scratch/
  engine/   Value and Tensor
  nn/       layers, losses, optimisers, metrics, CNN, SIREN
  data/     toy and real datasets, preparation, MNIST, pictures
  train/    training loops, schedules, early stopping
  viz/      graph printout, boundary, curves, x-ray, landscape
  app/      FastAPI server, web page, trained digit models
examples/   runnable scripts
tests/      gradient checks and end-to-end tests
docs/       demo GIFs
```

## Limits

- `Value` is slow for large networks. That is what `Tensor` is for.
- `Tensor`'s `@` takes 2D arrays. Convolution uses stride 1, and pooling blocks do not overlap.
- Everything runs on the CPU.
- The lab's "new dots" are a validation set. Early stopping picks its round with them, so its
  score on them is a little optimistic.
- The loss landscape is a flat slice of a space with thousands of dimensions. Read it as a sketch.
- Digit reading is tuned to MNIST-style handwriting and may struggle with other styles.
- The demo is for learning. It is not a medical or diagnostic tool.

## Credits

- The scalar engine follows the approach popularised by Andrej Karpathy's
  [micrograd](https://github.com/karpathy/micrograd).
- MNIST is by Yann LeCun, Corinna Cortes and Christopher Burges.
- Iris, Wine, Breast Cancer and the 8×8 digits are loaded through scikit-learn.

Made by [amanncodes](https://github.com/amanncodes).
