'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const engine = require('../../engine.js');

const KINDS = ['xor', 'moons', 'circles', 'spiral'];

// Median test accuracy over three seeds: a single run can get stuck in a poor local minimum.
function medianAccuracy(kind, { hidden = [8], optimizer = 'adam', lr = 0.02 } = {}) {
  const runs = [1, 2, 3].map((seed) => {
    const rng = engine.createRng(seed);
    const points = engine.makeDataset(kind, 320, 0.1, rng);
    const net = engine.createNetwork({ features: ['x1', 'x2'], hidden, activation: 'tanh' }, rng);
    for (let i = 0; i < 250; i++) {
      engine.trainEpoch(net, points.slice(0, 256), { batchSize: 32, optimizer, lr }, rng);
    }
    return engine.evaluate(net, points.slice(256)).accuracy;
  });
  return runs.sort((a, b) => a - b)[1];
}

test('datasets are balanced, inside the plane, and not piled up on its edge', () => {
  for (const kind of KINDS) {
    for (const noise of [0, 0.15, 0.5]) {
      const points = engine.makeDataset(kind, 2000, noise, engine.createRng(1));
      const share = points.filter((p) => p.label === 1).length / points.length;
      assert.ok(share > 0.4 && share < 0.6, `${kind}: ${share} in class B`);
      assert.equal(new Set(points.map((p) => p.x)).size, points.length, `${kind}: repeated x values`);
      for (const p of points) {
        assert.ok(Math.abs(p.x) <= engine.DATA_LIMIT && Math.abs(p.y) <= engine.DATA_LIMIT);
      }
    }
  }
});

test('gradients match finite differences', () => {
  for (const activation of ['tanh', 'relu', 'leaky_relu', 'sigmoid']) {
    const rng = engine.createRng(3);
    const points = engine.makeDataset('moons', 12, 0.2, rng);
    const net = engine.createNetwork({ features: Object.keys(engine.features), hidden: [5, 4], activation }, rng);
    // With zero biases, a point that switches off all of layer 1 puts layer 2 exactly on the
    // ReLU kink, where the derivative does not exist and finite differences are meaningless.
    net.biases.forEach((row) => row.forEach((_, j) => { row[j] = 0.1 * rng.normal(); }));
    const grads = engine.gradients(net, points);
    const h = 1e-6;
    const check = (param, grad) => param.forEach((value, i) => {
      param[i] = value + h; const up = engine.evaluate(net, points).loss;
      param[i] = value - h; const down = engine.evaluate(net, points).loss;
      param[i] = value;
      assert.ok(Math.abs((up - down) / (2 * h) - grad[i]) < 1e-7, `${activation}: ${(up - down) / (2 * h)} vs ${grad[i]}`);
    });
    net.weights.forEach((layer, l) => layer.forEach((row, j) => check(row, grads.weights[l][j])));
    net.biases.forEach((row, l) => check(row, grads.biases[l]));
  }
});

for (const [kind, options] of [
  ['xor', {}],
  ['moons', {}],
  ['moons', { optimizer: 'sgd', lr: 0.05 }],
  ['circles', {}],
  ['spiral', { hidden: [12, 12] }]
]) {
  test(`learns ${kind} ${JSON.stringify(options)}`, () => {
    const accuracy = medianAccuracy(kind, options);
    assert.ok(accuracy > 0.93, `median test accuracy ${accuracy}`);
  });
}

test('predictor agrees with the full forward pass', () => {
  const rng = engine.createRng(9);
  const net = engine.createNetwork({ features: Object.keys(engine.features), hidden: [7, 3], activation: 'leaky_relu' }, rng);
  const predict = engine.predictor(net);
  for (const { x, y } of engine.makeDataset('xor', 50, 0.2, rng)) {
    assert.equal(predict(x, y), engine.forward(net, x, y).output);
  }
});

test('loss stays finite for extreme weights', () => {
  const rng = engine.createRng(1);
  const net = engine.createNetwork({ features: ['x1', 'x2'], hidden: [2], activation: 'relu' }, rng);
  net.weights.flat().forEach((row) => row.fill(1e4));
  assert.ok(Number.isFinite(engine.evaluate(net, engine.makeDataset('xor', 50, 0.1, rng)).loss));
});

test('contour finds a straight boundary exactly', () => {
  const cols = 5, rows = 4;
  const grid = Float64Array.from({ length: cols * rows }, (_, i) => i % cols); // value = column
  const segments = engine.contour(grid, cols, rows, 1.5);
  assert.equal(segments.length, rows - 1);
  for (const [a, b] of segments) assert.deepEqual([a[0], b[0]], [1.5, 1.5]);
});
