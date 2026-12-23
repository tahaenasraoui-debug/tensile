<p align="center">
  <img src="assets/tensile-banner.jpg" alt="Tensile" width="100%">
</p>

# Tensile

[![CI](https://github.com/tahaenasraoui-debug/tensile/actions/workflows/ci.yml/badge.svg)](https://github.com/tahaenasraoui-debug/tensile/actions/workflows/ci.yml)

A small deep learning library written from scratch in NumPy: autograd, layers, optimizers and
training loops. It comes with two web pages for seeing what it does:

- **[Playground](https://tahaenasraoui-debug.github.io/tensile/)**: train a network in your browser and watch its decision boundary move.
- **[Graph inspector](https://tahaenasraoui-debug.github.io/tensile/visualizer/web/)**: step through backpropagation, one operation at a time.

![A network learning the double spiral in the playground](docs/assets/demo.gif)

## Does it work?

`benchmarks/compare_pytorch.py` trains the same convolutional network in Tensile and PyTorch, from
the same starting weights, on the same batches of real handwritten digits. The network uses Conv2d,
MaxPool2d, LayerNorm, BatchNorm1d, ReLU, GELU, Tanh, Linear and AdamW.

| After 460 training steps | |
| :--- | :--- |
| Largest loss difference at any step | 1.4e-15 |
| Largest weight difference at the end | 1.8e-14 |
| Test accuracy, Tensile / PyTorch | 98.61% / 98.61% |
| Test images where the predictions differ | 0 of 360 |
| Time per step, Tensile / PyTorch | 13.8 ms / 8.7 ms |

Both ran in float64 on the CPU with two threads. Differences this small come from floating-point
rounding. PyTorch is faster; timings are from one machine and will vary.

`examples/digits.py` trains on the same 1,797 digits using only NumPy. Accuracy on the 360 held-out
images over five seeds:

| Model | Mean | Range |
| :--- | :--- | :--- |
| Fully connected, 1 hidden layer | 97.9% | 97.8% to 98.1% |
| Convolutional, 2 layers | 97.8% | 96.9% to 98.6% |

## Install

Tensile needs Python 3.11 or later. NumPy is its only dependency.

```bash
git clone https://github.com/tahaenasraoui-debug/tensile.git
cd tensile
python -m venv .venv && source .venv/bin/activate
pip install -e .
python examples/digits.py
```

## Use

```python
import numpy as np
from tensile import Tensor, nn, no_grad, optim

x = np.random.randn(256, 2)
y = (x[:, 0] * x[:, 1] > 0).astype(int)

model = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 2))
optimizer = optim.Adam(model.parameters(), lr=0.02)

for _ in range(300):
    optimizer.zero_grad()
    loss = nn.cross_entropy(model(Tensor(x)), y)
    loss.backward()
    optimizer.step()

with no_grad():
    accuracy = (model(Tensor(x)).numpy().argmax(axis=1) == y).mean()
print(f"loss {loss.item():.3f}, accuracy {accuracy:.1%}")
```

Gradients work for any expression, so losses can be written by hand:

```python
p = model(Tensor(x))[:, 1].sigmoid()
loss = -(y * p.log() + (1 - y) * (1 - p).log()).mean()
loss.backward()
```

### What is included

| | |
| :--- | :--- |
| Tensor operations | `+ - * / ** @`, `exp`, `log`, `sum`, `mean`, `reshape`, `transpose`, indexing, broadcasting |
| Layers | `Linear`, `Conv2d`, `MaxPool2d`, `Flatten`, `LayerNorm`, `BatchNorm1d`, `Dropout`, `Sequential` |
| Activations | `ReLU`, `LeakyReLU`, `GELU` (tanh approximation), `Tanh`, `Sigmoid`, `Softmax` |
| Losses | `cross_entropy`, `mse_loss` |
| Optimizers | `SGD` with momentum, `Adam`, `AdamW`, `RMSprop` |
| Schedulers | `StepLR`, `CosineAnnealingLR` |
| Data and state | `TensorDataset`, `DataLoader`, `state_dict`, `load_state_dict` |

It runs on the CPU, in float64, and has no recurrent or attention layers. `Linear` stores its weight
as `(in, out)`, the transpose of PyTorch's layout.

## How it works

Each operation returns a new `Tensor` holding its result, its parents, and a function that turns the
gradient of the result into gradients for the parents. `backward()` sorts that graph and calls the
functions in reverse order. [`tensile/tensor.py`](tensile/tensor.py) contains all of it.

Three details that are easy to get wrong:

- **Broadcasting.** When a `(3,)` row is added to a `(4, 3)` table, the row's gradient arrives with
  shape `(4, 3)` and has to be summed back to `(3,)`.
- **Deep graphs.** The sort uses an explicit stack, so a chain of 100,000 operations does not hit
  Python's recursion limit.
- **Memory.** A backward function never refers to its own result. If it did, every graph would be a
  reference cycle and stay in memory until the garbage collector ran.

## Graph inspector

![The inspector showing gradients flowing through a residual block](docs/assets/graph.png)

The hosted page shows graphs recorded from the Python engine. To inspect a network while it trains
on your machine:

```bash
pip install -e ".[visualizer]"
uvicorn visualizer.server:app
```

Then open http://127.0.0.1:8000. `Tensor.to_graph_dict()` exports any graph in the same format, and
`tensile.utils.draw_graph()` renders one with Graphviz.

## Playground

Open `index.html`, or use the [hosted version](https://tahaenasraoui-debug.github.io/tensile/). It
works on phones too.

The page runs its own JavaScript engine, [`engine.js`](engine.js). The test suite trains the same
network with both engines and checks that the losses and weights match. "Export weights" saves a file
that Python can load:

```python
from tensile.utils import load_browser_model

model = load_browser_model("tensile-2-6-1.json")
model(Tensor([[0.5, -0.5]]))  # probability of class B at that point
```

## Tests

```bash
pip install -e ".[dev,visualizer]"
ruff check .
pytest                             # Python engine, PyTorch comparison, browser parity, server
node --test tests/js/*.test.js     # browser engine and graph layout, needs Node.js 22 or later
```

The Python tests compare gradients with finite differences, and outputs, gradients and optimizer
steps with PyTorch.

## Contributing

Bug reports and focused pull requests are welcome. Please open an issue before starting on a larger
change. The library itself should keep NumPy as its only dependency.

## License

MIT, see [LICENSE](LICENSE). The digits in `examples/data` are from the UCI Machine Learning
Repository under CC BY 4.0, see [`examples/data/README.md`](examples/data/README.md).
