"""The playground's JavaScript engine must agree with the Python engine."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tensile import Tensor, nn, optim
from tensile.utils import load_browser_model

ENGINE = Path(__file__).resolve().parents[1] / "engine.js"

# Builds a network, exports it, trains it for 25 full-batch steps, and exports it again.
SCRIPT = """
const engine = require(process.argv[1]);
const { activation, optimizer } = JSON.parse(process.argv[2]);
const rng = engine.createRng(5);
const points = engine.makeDataset('moons', 40, 0.2, rng);
const features = ['x1', 'x2', 'x1_sq', 'x2_sq', 'x1_x2', 'sin_x1', 'sin_x2'];
const net = engine.createNetwork({ features, hidden: [6, 5], activation }, rng);
const before = engine.toJSON(net);
const losses = [];
for (let i = 0; i < 25; i++) {
  losses.push(engine.evaluate(net, points).loss);
  engine.update(net, engine.gradients(net, points), optimizer, 0.05);
}
console.log(JSON.stringify({ points, before, losses, after: engine.toJSON(net) }));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
@pytest.mark.parametrize("optimizer", ["adam", "sgd"])
@pytest.mark.parametrize("activation", ["tanh", "relu", "leaky_relu", "sigmoid"])
def test_training_in_the_browser_matches_python(activation: str, optimizer: str) -> None:
    config = json.dumps({"activation": activation, "optimizer": optimizer})
    result = subprocess.run(
        ["node", "-e", SCRIPT, str(ENGINE), config], capture_output=True, text=True, check=True
    )
    run = json.loads(result.stdout)
    points = Tensor([[p["x"], p["y"]] for p in run["points"]])
    labels = np.array([[p["label"]] for p in run["points"]], dtype=float)

    model = load_browser_model(run["before"])
    params = model.parameters()
    opt = optim.Adam(params, lr=0.05) if optimizer == "adam" else optim.SGD(params, lr=0.05, momentum=0.9)
    for expected in run["losses"]:
        p = model(points)
        loss = -(labels * p.log() + (1.0 - labels) * (1.0 - p).log()).mean()
        assert loss.item() == pytest.approx(expected, abs=1e-10)
        opt.zero_grad()
        loss.backward()
        opt.step()

    for name, value in load_browser_model(run["after"]).state_dict().items():
        np.testing.assert_allclose(model.state_dict()[name], value, atol=1e-9)


def test_load_browser_model_from_file(tmp_path: Path) -> None:
    spec = {
        "format": "tensile-playground", "version": 1, "features": ["x1", "x1_x2"], "sizes": [2, 1],
        "activation": "tanh", "weights": [[[1.0, 2.0]]], "biases": [[-0.5]],
    }  # fmt: skip
    path = tmp_path / "model.json"
    path.write_text(json.dumps(spec))
    model = load_browser_model(path)
    assert isinstance(model, nn.Sequential)
    expected = 1 / (1 + np.exp(-(3.0 + 2.0 * 12.0 - 0.5)))
    assert model(Tensor([[3.0, 4.0]])).item() == pytest.approx(expected)

    with pytest.raises(ValueError, match="playground export"):
        load_browser_model({"weights": []})
