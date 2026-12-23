"""The inspector page must load when served, and show what the engine really computes."""

import json
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator

import numpy as np
import pytest

from tensile import Tensor
from visualizer import record_graphs


def test_to_graph_dict() -> None:
    x = Tensor([[1.0, -2.0]], requires_grad=True, name="x")
    loss = (x * x + 1.0).sum()
    loss.backward()
    graph = json.loads(json.dumps(loss.to_graph_dict()))

    assert [n["op"] for n in graph["nodes"]] == ["", "Mul", "", "Add", "Sum"]
    assert [n["parents"] for n in graph["nodes"]] == [[], [0, 0], [], [1, 2], [3]]
    assert graph["backward_order"] == [4, 3, 1]
    assert graph["nodes"][0]["name"] == "x"
    assert graph["nodes"][0]["shape"] == [1, 2]
    assert graph["nodes"][0]["grad"] == {"min": -4.0, "max": 2.0, "norm": pytest.approx(np.sqrt(20))}
    assert graph["nodes"][2]["grad"] is None


def test_recorded_graphs_are_up_to_date() -> None:
    text = record_graphs.OUTPUT.read_text(encoding="utf-8")
    saved = json.loads(text[text.index("[") : text.rindex(";")])
    fresh = record_graphs.record()
    assert [g["title"] for g in saved] == [g["title"] for g in fresh]
    for old, new in zip(saved, fresh, strict=True):
        assert old["note"] == new["note"]
        assert old["graph"]["backward_order"] == new["graph"]["backward_order"]
        for a, b in zip(old["graph"]["nodes"], new["graph"]["nodes"], strict=True):
            for key in ("id", "op", "name", "shape", "requires_grad", "parents"):
                assert a[key] == b[key]
            for key in ("value", "grad"):
                assert (a[key] is None) == (b[key] is None)
                if a[key]:
                    assert a[key] == pytest.approx(b[key], rel=1e-4, abs=1e-6)


@pytest.fixture(scope="module")
def server_url() -> Iterator[str]:
    pytest.importorskip("fastapi")
    uvicorn = pytest.importorskip("uvicorn")
    from visualizer.server import app

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        deadline = time.monotonic() + 10
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.02)
        assert server.started
        yield f"http://127.0.0.1:{sock.getsockname()[1]}/"
        server.should_exit = True
        thread.join(timeout=5)


def post(url: str, **body: object) -> dict:
    request = urllib.request.Request(
        url + "api/step", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response)


def test_page_and_every_file_it_uses_are_served(server_url: str) -> None:
    page = urllib.request.urlopen(server_url, timeout=10).read().decode()
    assert 'data-live="true"' in page
    files = re.findall(r'(?:src|href)="\./([^"]+)"', page)
    assert {"app.js", "layout.js", "graphs.js", "style.css"} <= set(files)
    for name in files:
        assert urllib.request.urlopen(server_url + name, timeout=10).status == 200


def test_live_training(server_url: str) -> None:
    start = post(server_url, dataset="circles", activation="gelu", hidden=8, steps=0, reset=True)
    assert start["steps"] == 0
    end = post(server_url, dataset="circles", activation="gelu", hidden=8, steps=50)
    assert end["steps"] == 50
    assert end["loss"] < start["loss"] / 2
    assert end["graph"]["nodes"][-1]["value"]["max"] == end["loss"], "graph must match the reported loss"
    assert len(end["surface"]["probs"]) == end["surface"]["size"] ** 2

    # A different configuration starts over.
    assert post(server_url, dataset="spiral", steps=0)["steps"] == 0


def test_bad_requests_get_an_error(server_url: str) -> None:
    for body in ({"dataset": "nope"}, {"hidden": 0}, {"steps": 10_000}):
        with pytest.raises(urllib.error.HTTPError) as error:
            post(server_url, **body)
        assert error.value.code == 422
