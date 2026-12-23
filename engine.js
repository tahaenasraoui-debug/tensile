// The playground's neural network: datasets, forward pass, backpropagation, optimizers.
// No DOM access, so tests can run it in Node and compare it with the Python engine.
(function (root) {
  'use strict';

  const LEAKY_SLOPE = 0.01; // same default as tensile.nn.LeakyReLU
  const MOMENTUM = 0.9;
  const BETA1 = 0.9, BETA2 = 0.999, EPS = 1e-8;
  const DATA_LIMIT = 1.1; // points never land further out than this on either axis

  // ---------------------------------------------------------------- random numbers
  function createRng(seed) {
    let state = seed >>> 0;
    function uniform() { // mulberry32
      state = (state + 0x6d2b79f5) >>> 0;
      let t = Math.imul(state ^ (state >>> 15), state | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }
    function normal() {
      return Math.sqrt(-2 * Math.log(1 - uniform())) * Math.cos(2 * Math.PI * uniform());
    }
    return { uniform, normal };
  }

  // ---------------------------------------------------------------- datasets
  const samplers = {
    xor(rng) {
      const x = (rng.uniform() * 2 - 1) * 0.88, y = (rng.uniform() * 2 - 1) * 0.88;
      return { x, y, label: x * y >= 0 ? 1 : 0, spread: 0.2 };
    },
    moons(rng) {
      const label = rng.uniform() < 0.5 ? 0 : 1;
      const t = rng.uniform() * Math.PI;
      const x = label ? 1 - Math.cos(t) : Math.cos(t);
      const y = label ? 0.5 - Math.sin(t) : Math.sin(t);
      return { x: (x - 0.5) * 0.6, y: (y - 0.25) * 0.6, label, spread: 0.25 };
    },
    circles(rng) {
      const label = rng.uniform() < 0.5 ? 0 : 1;
      const angle = rng.uniform() * 2 * Math.PI, r = label ? 0.72 : 0.3;
      return { x: Math.cos(angle) * r, y: Math.sin(angle) * r, label, spread: 0.22 };
    },
    spiral(rng) {
      const label = rng.uniform() < 0.5 ? 0 : 1;
      const t = 0.12 + rng.uniform() * 0.88;
      const angle = t * Math.PI * 2.3 + label * Math.PI, r = 0.08 + t * 0.76;
      return { x: Math.cos(angle) * r, y: Math.sin(angle) * r, label, spread: 0.12 };
    }
  };

  // `noise` runs from 0 to 1. Points that land outside the plane are drawn again, not moved
  // to its edge, which would pile them up in a line.
  function makeDataset(kind, count, noise, rng) {
    const points = [];
    while (points.length < count) {
      const p = samplers[kind](rng);
      const sigma = 0.015 + noise * p.spread;
      const x = p.x + rng.normal() * sigma, y = p.y + rng.normal() * sigma;
      if (Math.abs(x) <= DATA_LIMIT && Math.abs(y) <= DATA_LIMIT) points.push({ x, y, label: p.label });
    }
    return points;
  }

  // ---------------------------------------------------------------- input features
  const features = {
    x1: (x) => x,
    x2: (x, y) => y,
    x1_sq: (x) => x * x,
    x2_sq: (x, y) => y * y,
    x1_x2: (x, y) => x * y,
    sin_x1: (x) => Math.sin(Math.PI * x),
    sin_x2: (x, y) => Math.sin(Math.PI * y)
  };

  // ---------------------------------------------------------------- network
  const sigmoid = (z) => 1 / (1 + Math.exp(-z));

  const activations = {
    tanh: { f: Math.tanh, slope: (z, a) => 1 - a * a },
    relu: { f: (z) => (z > 0 ? z : 0), slope: (z) => (z > 0 ? 1 : 0) },
    leaky_relu: { f: (z) => (z > 0 ? z : LEAKY_SLOPE * z), slope: (z) => (z > 0 ? 1 : LEAKY_SLOPE) },
    sigmoid: { f: sigmoid, slope: (z, a) => a * (1 - a) }
  };

  // weights[l][j][i] connects neuron i of layer l to neuron j of layer l + 1.
  const zerosLike = (net) => ({
    weights: net.weights.map((layer) => layer.map((row) => new Float64Array(row.length))),
    biases: net.biases.map((layer) => new Float64Array(layer.length))
  });

  function createNetwork({ features: names, hidden, activation }, rng) {
    const sizes = [names.length, ...hidden, 1];
    const net = { features: [...names], sizes, activation, weights: [], biases: [], step: 0 };
    for (let l = 0; l + 1 < sizes.length; l++) {
      const scale = Math.sqrt(2 / (sizes[l] + sizes[l + 1]));
      net.weights.push(Array.from({ length: sizes[l + 1] }, () =>
        Float64Array.from({ length: sizes[l] }, () => rng.normal() * scale)));
      net.biases.push(new Float64Array(sizes[l + 1]));
    }
    net.first = zerosLike(net);  // momentum, or Adam's first moment
    net.second = zerosLike(net); // Adam's second moment
    return net;
  }

  function forward(net, x, y) {
    const { f } = activations[net.activation];
    const last = net.weights.length - 1;
    const input = new Float64Array(net.sizes[0]);
    for (let i = 0; i < input.length; i++) input[i] = features[net.features[i]](x, y);
    const values = [input], sums = [];
    for (let l = 0; l <= last; l++) {
      const z = new Float64Array(net.sizes[l + 1]), a = new Float64Array(z.length);
      propagate(net, l, values[l], z, a, l === last ? sigmoid : f);
      sums.push(z);
      values.push(a);
    }
    return { sums, values, logit: sums[last][0], output: values[last + 1][0] };
  }

  // Writes layer l's weighted sums to z and its activations to a.
  function propagate(net, l, input, z, a, f) {
    const rows = net.weights[l], bias = net.biases[l];
    for (let j = 0; j < z.length; j++) {
      const row = rows[j];
      let total = bias[j];
      for (let i = 0; i < row.length; i++) total += row[i] * input[i];
      z[j] = total;
      a[j] = f(total);
    }
  }

  // Returns a function (x, y) => probability of class B. It reuses its buffers between calls,
  // which matters when evaluating thousands of pixels per frame.
  function predictor(net) {
    const { f } = activations[net.activation];
    const last = net.weights.length - 1;
    const inputs = net.features.map((name) => features[name]);
    const buffers = net.sizes.map((size) => new Float64Array(size));
    return (x, y) => {
      for (let i = 0; i < inputs.length; i++) buffers[0][i] = inputs[i](x, y);
      for (let l = 0; l <= last; l++) {
        propagate(net, l, buffers[l], buffers[l + 1], buffers[l + 1], l === last ? sigmoid : f);
      }
      return buffers[last + 1][0];
    };
  }

  // Mean gradient of binary cross-entropy over `points`.
  function gradients(net, points) {
    const { slope } = activations[net.activation];
    const grads = zerosLike(net);
    const last = net.weights.length - 1;
    for (const p of points) {
      const { sums, values, output } = forward(net, p.x, p.y);
      let delta = [(output - p.label) / points.length]; // d(loss)/d(logit)
      for (let l = last; l >= 0; l--) {
        const input = values[l];
        for (let j = 0; j < delta.length; j++) {
          grads.biases[l][j] += delta[j];
          const row = grads.weights[l][j];
          for (let i = 0; i < row.length; i++) row[i] += delta[j] * input[i];
        }
        if (l === 0) break;
        const previous = new Float64Array(input.length);
        for (let i = 0; i < previous.length; i++) {
          let total = 0;
          for (let j = 0; j < delta.length; j++) total += net.weights[l][j][i] * delta[j];
          previous[i] = total * slope(sums[l - 1][i], input[i]);
        }
        delta = previous;
      }
    }
    return grads;
  }

  function update(net, grads, optimizer, lr) {
    net.step++;
    const fix1 = 1 - Math.pow(BETA1, net.step), fix2 = 1 - Math.pow(BETA2, net.step);
    function apply(param, g, m, v) {
      for (let i = 0; i < param.length; i++) {
        if (optimizer === 'adam') {
          m[i] = BETA1 * m[i] + (1 - BETA1) * g[i];
          v[i] = BETA2 * v[i] + (1 - BETA2) * g[i] * g[i];
          param[i] -= lr * (m[i] / fix1) / (Math.sqrt(v[i] / fix2) + EPS);
        } else {
          m[i] = MOMENTUM * m[i] + g[i];
          param[i] -= lr * m[i];
        }
      }
    }
    for (let l = 0; l < net.weights.length; l++) {
      apply(net.biases[l], grads.biases[l], net.first.biases[l], net.second.biases[l]);
      for (let j = 0; j < net.weights[l].length; j++) {
        apply(net.weights[l][j], grads.weights[l][j], net.first.weights[l][j], net.second.weights[l][j]);
      }
    }
  }

  // Forgets momentum and Adam state, whose meaning differs between optimizers.
  function resetOptimizer(net) {
    net.step = 0;
    net.first = zerosLike(net);
    net.second = zerosLike(net);
  }

  function trainEpoch(net, points, { batchSize, optimizer, lr }, rng) {
    const order = points.slice();
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(rng.uniform() * (i + 1));
      [order[i], order[j]] = [order[j], order[i]];
    }
    for (let start = 0; start < order.length; start += batchSize) {
      update(net, gradients(net, order.slice(start, start + batchSize)), optimizer, lr);
    }
  }

  function evaluate(net, points) {
    let loss = 0, correct = 0;
    for (const p of points) {
      const { logit } = forward(net, p.x, p.y);
      // log(1 + e^z) - y*z, written so that large |z| cannot overflow
      loss += Math.max(logit, 0) - logit * p.label + Math.log1p(Math.exp(-Math.abs(logit)));
      if ((logit >= 0 ? 1 : 0) === p.label) correct++;
    }
    return { loss: loss / points.length, accuracy: correct / points.length };
  }

  const countParameters = (net) =>
    net.weights.reduce((sum, layer, l) => sum + layer.length * (layer[0].length + 1), 0);

  // Read by tensile.utils.load_browser_model.
  function toJSON(net) {
    return {
      format: 'tensile-playground',
      version: 1,
      features: net.features,
      sizes: net.sizes,
      activation: net.activation,
      weights: net.weights.map((layer) => layer.map((row) => Array.from(row))),
      biases: net.biases.map((layer) => Array.from(layer))
    };
  }

  // ---------------------------------------------------------------- decision boundary
  // Marching squares: line segments, in grid coordinates, where `grid` crosses `level`.
  function contour(grid, cols, rows, level) {
    const segments = [];
    const cross = (a, b) => (level - a) / (b - a);
    for (let r = 0; r + 1 < rows; r++) {
      for (let c = 0; c + 1 < cols; c++) {
        const tl = grid[r * cols + c], tr = grid[r * cols + c + 1];
        const bl = grid[(r + 1) * cols + c], br = grid[(r + 1) * cols + c + 1];
        const hits = [];
        if ((tl >= level) !== (tr >= level)) hits.push([c + cross(tl, tr), r]);
        if ((tr >= level) !== (br >= level)) hits.push([c + 1, r + cross(tr, br)]);
        if ((bl >= level) !== (br >= level)) hits.push([c + cross(bl, br), r + 1]);
        if ((tl >= level) !== (bl >= level)) hits.push([c, r + cross(tl, bl)]);
        for (let k = 0; k + 1 < hits.length; k += 2) segments.push([hits[k], hits[k + 1]]);
      }
    }
    return segments;
  }

  const api = {
    DATA_LIMIT, createRng, makeDataset, features, createNetwork, forward, predictor, gradients,
    update, resetOptimizer, trainEpoch, evaluate, countParameters, toJSON, contour
  };
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.TensileEngine = api;
})(typeof self === 'undefined' ? this : self);
