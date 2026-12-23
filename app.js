// Playground page: controls, canvases and the training loop. The maths lives in engine.js.
(() => {
  'use strict';

  const engine = window.TensileEngine;
  const $ = (id) => document.getElementById(id);
  const ORANGE = '#b93815', TEAL = '#0f766e', MUTED = '#475569';
  const CANVAS_FONT = "'IBM Plex Mono', monospace";

  const POINT_COUNT = 320, TRAIN_COUNT = 256;
  const SURFACE_ROWS = 64;    // resolution of the decision surface; columns follow the aspect ratio
  const VIEW = 1.15;          // the plane's shorter half-extent, in data units
  const HISTORY_LIMIT = 400;  // the loss history is thinned out beyond this many samples

  const datasets = {
    xor: {
      name: 'XOR',
      hint: 'Opposite corners share a class, so no straight line separates them.',
      tip: 'Switch on X₁X₂ and turn off everything else: its sign alone gives the answer.'
    },
    moons: {
      name: 'Two moons',
      hint: 'Two crescents, each curling into the other.',
      tip: 'Compare 2 neurons with 8. With too few, the boundary cannot bend twice.'
    },
    circles: {
      name: 'Concentric circles',
      hint: 'One class sits inside a ring of the other.',
      tip: 'Use only X₁² and X₂². In those coordinates the ring becomes a straight line.'
    },
    spiral: {
      name: 'Double spiral',
      hint: 'Two arms wound around each other. The hardest of the four.',
      tip: 'Try 2 layers of 12 neurons. If training gets stuck, reset: some starting weights do.'
    }
  };

  const activeFeatures = new Set(['x1', 'x2']);
  let rng = engine.createRng(Math.floor(Math.random() * 2 ** 32));
  let trainPoints = [], testPoints = [];
  let net = null;
  let epoch = 0;
  let history = { every: 1, train: [], test: [] };
  let latest = null; // most recent { train, test } metrics
  let frame = null;  // pending animation frame while training
  let paintLabel = 0;

  // ---------------------------------------------------------------- state changes
  const learningRate = () => 0.0005 * Math.pow(100, Number($('learning-rate').value) / 100);

  function newData() {
    const points = engine.makeDataset($('dataset').value, POINT_COUNT, Number($('noise').value) / 100, rng);
    trainPoints = points.slice(0, TRAIN_COUNT);
    testPoints = points.slice(TRAIN_COUNT);
    showPointCount();
  }

  function newNetwork() {
    net = engine.createNetwork({
      // Object.keys keeps the inputs in the order the buttons are shown.
      features: Object.keys(engine.features).filter((name) => activeFeatures.has(name)),
      hidden: Array(Number($('depth').value)).fill(Number($('hidden').value)),
      activation: $('activation').value
    }, rng);
    epoch = 0;
    history = { every: 1, train: [], test: [] };
    measure();
    $('architecture-label').textContent = net.sizes.join('-');
    $('parameters').textContent = engine.countParameters(net);
    $('features-count').textContent = `${activeFeatures.size} active`;
    if (!frame) showStatus('READY', 'New weights. Ready to train.');
    render();
  }

  function trainOneEpoch() {
    engine.trainEpoch(net, trainPoints, {
      batchSize: Number($('batch-size').value),
      optimizer: $('optimizer').value,
      lr: learningRate()
    }, rng);
    epoch++;
    measure();
    render();
  }

  function measure() {
    latest = { train: engine.evaluate(net, trainPoints), test: engine.evaluate(net, testPoints) };
    if (epoch % history.every === 0) {
      history.train.push(latest.train.loss);
      history.test.push(latest.test.loss);
    }
    if (history.train.length > HISTORY_LIMIT) {
      // Keep every other sample, so the chart always starts at epoch 0.
      history.train = history.train.filter((_, i) => i % 2 === 0);
      history.test = history.test.filter((_, i) => i % 2 === 0);
      history.every *= 2;
    }
  }

  function setTraining(running) {
    if (running === Boolean(frame)) return;
    if (running) {
      const loop = () => { frame = requestAnimationFrame(loop); trainOneEpoch(); };
      frame = requestAnimationFrame(loop);
      showStatus('TRAINING', 'One epoch per frame. Optimizer, learning rate and batch size apply right away.');
    } else {
      cancelAnimationFrame(frame);
      frame = null;
      showStatus('PAUSED', `Paused after ${epoch} epochs.`);
    }
    $('train').dataset.running = String(running);
    $('train-label').textContent = running ? 'Pause' : 'Start training';
  }

  // ---------------------------------------------------------------- text
  function showStatus(label, message) {
    $('status').classList.toggle('running', label === 'TRAINING');
    $('status').replaceChildren(document.createElement('i'), ` ${label}`);
    $('training-message').textContent = message;
  }

  function showPointCount() {
    const { name } = datasets[$('dataset').value];
    $('surface-caption').textContent = `${name} · ${trainPoints.length} train / ${testPoints.length} test`;
  }

  function showMetrics() {
    const { train, test } = latest;
    const pair = (el, a, b) => {
      const second = document.createElement('em');
      second.textContent = `/ ${b}`;
      el.replaceChildren(`${a} `, second);
    };
    const percent = (v) => `${(v * 100).toFixed(1)}%`;
    $('epoch').textContent = epoch;
    pair($('loss'), train.loss.toFixed(3), test.loss.toFixed(3));
    pair($('accuracy'), percent(train.accuracy), percent(test.accuracy));
    $('confidence').textContent = percent(test.accuracy);
    $('chart-end').textContent = `EPOCH ${epoch}`;
  }

  // ---------------------------------------------------------------- canvases
  // Sizes the canvas for the screen's pixel density and returns a context in CSS pixels.
  function prepare(canvas) {
    const { width, height } = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(width * dpr)), h = Math.max(1, Math.round(height * dpr));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    return { ctx, w: width, h: height };
  }

  // Both axes share one scale, so circles look round whatever shape the canvas has.
  function planeTransform(w, h) {
    const scale = Math.min(w, h) / 2 / VIEW;
    return {
      toScreen: (x, y) => [w / 2 + x * scale, h / 2 - y * scale],
      toPlane: (px, py) => [(px - w / 2) / scale, (h / 2 - py) / scale]
    };
  }

  const scratch = document.createElement('canvas');

  function drawSurface() {
    const { ctx, w, h } = prepare($('surface'));
    const { toScreen, toPlane } = planeTransform(w, h);
    const rows = SURFACE_ROWS, cols = Math.max(2, Math.round(rows * w / h));
    const cellW = w / cols, cellH = h / rows;
    const grid = new Float64Array(rows * cols);
    const image = new ImageData(cols, rows);
    const predict = engine.predictor(net);

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const p = predict(...toPlane((c + 0.5) * cellW, (r + 0.5) * cellH));
        const i = r * cols + c;
        grid[i] = p;
        // Teal for class A, through near-white where the network is unsure, to orange for B.
        const strength = Math.abs(p - 0.5) * 2;
        const [red, green, blue] = p < 0.5 ? [15, 118, 110] : [185, 56, 21];
        image.data[i * 4] = 248 + (red - 248) * strength;
        image.data[i * 4 + 1] = 250 + (green - 250) * strength;
        image.data[i * 4 + 2] = 252 + (blue - 252) * strength;
        image.data[i * 4 + 3] = 190;
      }
    }
    scratch.width = cols;
    scratch.height = rows;
    scratch.getContext('2d').putImageData(image, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(scratch, 0, 0, w, h);

    ctx.beginPath();
    for (const [a, b] of engine.contour(grid, cols, rows, 0.5)) {
      ctx.moveTo((a[0] + 0.5) * cellW, (a[1] + 0.5) * cellH);
      ctx.lineTo((b[0] + 0.5) * cellW, (b[1] + 0.5) * cellH);
    }
    ctx.strokeStyle = '#111827';
    ctx.lineWidth = 1.5;
    ctx.stroke();

    const drawPoint = (p, isTest) => {
      const color = p.label ? ORANGE : TEAL;
      ctx.beginPath();
      ctx.arc(...toScreen(p.x, p.y), 3.6, 0, Math.PI * 2);
      ctx.fillStyle = isTest ? '#ffffff' : color;
      ctx.strokeStyle = isTest ? color : '#ffffff';
      ctx.lineWidth = isTest ? 1.8 : 1;
      ctx.fill();
      ctx.stroke();
    };
    trainPoints.forEach((p) => drawPoint(p, false));
    testPoints.forEach((p) => drawPoint(p, true));
  }

  function drawNetwork() {
    const { ctx, w, h } = prepare($('network'));
    const top = 28, bottom = 20, side = 26, shown = 8;
    const layers = net.sizes.map((size, l) => {
      const count = Math.min(size, shown);
      const gap = Math.min(24, (h - top - bottom) / Math.max(1, count - 1));
      const x = side + (w - side * 2) * l / (net.sizes.length - 1);
      return Array.from({ length: count }, (_, i) => [x, (h + top - bottom) / 2 + (i - (count - 1) / 2) * gap]);
    });

    net.weights.forEach((layer, l) => {
      layers[l + 1].forEach((to, j) => layers[l].forEach((from, i) => {
        const weight = layer[j][i];
        ctx.beginPath();
        ctx.moveTo(...from);
        ctx.lineTo(...to);
        ctx.strokeStyle = weight >= 0 ? 'rgba(185,56,21,.5)' : 'rgba(15,118,110,.5)';
        ctx.lineWidth = 0.4 + Math.min(2.6, Math.abs(weight) * 0.6);
        ctx.stroke();
      }));
    });

    ctx.font = `10px ${CANVAS_FONT}`;
    ctx.textAlign = 'center';
    layers.forEach((nodes, l) => {
      const isInput = l === 0, isOutput = l === layers.length - 1;
      for (const [x, y] of nodes) {
        ctx.beginPath();
        ctx.arc(x, y, 5, 0, Math.PI * 2);
        ctx.fillStyle = '#ffffff';
        ctx.strokeStyle = isInput ? TEAL : isOutput ? ORANGE : '#64748b';
        ctx.lineWidth = 1.5;
        ctx.fill();
        ctx.stroke();
      }
      ctx.fillStyle = MUTED;
      ctx.fillText(isInput ? 'IN' : isOutput ? 'OUT' : `H${l}`, nodes[0][0], 12);
      const hidden = net.sizes[l] - nodes.length;
      if (hidden > 0) ctx.fillText(`+${hidden}`, nodes[0][0], h - 4);
    });
  }

  function drawLoss() {
    const { ctx, w, h } = prepare($('loss-chart'));
    const left = 30, right = 4, top = 8, bottom = 6;
    const max = Math.min(3, Math.max(0.7, ...history.train, ...history.test));
    const yAt = (loss) => top + (h - top - bottom) * (1 - Math.min(loss, max) / max);

    ctx.font = `10px ${CANVAS_FONT}`;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.lineWidth = 1;
    for (const value of [0, max / 2, max]) {
      ctx.beginPath();
      ctx.moveTo(left, yAt(value));
      ctx.lineTo(w - right, yAt(value));
      ctx.strokeStyle = '#e2e8f0';
      ctx.stroke();
      ctx.fillStyle = MUTED;
      ctx.fillText(value.toFixed(2), left - 5, yAt(value));
    }
    ctx.textBaseline = 'alphabetic';
    if (epoch === 0) return;

    const plot = (samples, now, color, dash) => {
      const xAt = (e) => left + (w - left - right) * e / epoch;
      ctx.beginPath();
      samples.forEach((loss, i) => ctx.lineTo(xAt(i * history.every), yAt(loss)));
      ctx.lineTo(xAt(epoch), yAt(now));
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.8;
      ctx.setLineDash(dash);
      ctx.stroke();
      ctx.setLineDash([]);
    };
    plot(history.train, latest.train.loss, ORANGE, []);
    plot(history.test, latest.test.loss, TEAL, [4, 3]);
  }

  function render() {
    showMetrics();
    drawSurface();
    drawNetwork();
    drawLoss();
  }

  // ---------------------------------------------------------------- controls
  function showDatasetText() {
    const { hint, tip } = datasets[$('dataset').value];
    $('dataset-hint').textContent = hint;
    $('insight-text').textContent = tip;
  }

  $('dataset').addEventListener('change', () => { showDatasetText(); newData(); newNetwork(); });
  $('regenerate').addEventListener('click', () => { newData(); newNetwork(); });
  $('noise').addEventListener('input', () => {
    $('noise-value').textContent = `${$('noise').value}%`;
    newData();
    newNetwork();
  });
  $('depth').addEventListener('change', newNetwork);
  $('activation').addEventListener('change', newNetwork);
  $('hidden').addEventListener('input', () => {
    $('hidden-value').textContent = $('hidden').value;
    newNetwork();
  });
  $('optimizer').addEventListener('change', () => engine.resetOptimizer(net));
  $('learning-rate').addEventListener('input', () => {
    $('lr-value').textContent = learningRate().toFixed(4);
  });

  $('feature-toggles').addEventListener('click', (event) => {
    const button = event.target.closest('.feature-pill');
    if (!button) return;
    const name = button.dataset.feature;
    if (!activeFeatures.delete(name)) activeFeatures.add(name);
    if (activeFeatures.size === 0) activeFeatures.add(name); // a network needs an input
    button.setAttribute('aria-pressed', String(activeFeatures.has(name)));
    newNetwork();
  });

  $('train').addEventListener('click', () => setTraining(!frame));
  $('step').addEventListener('click', () => {
    setTraining(false);
    trainOneEpoch();
    showStatus('PAUSED', `Paused after ${epoch} epoch${epoch === 1 ? '' : 's'}.`);
  });
  $('reset').addEventListener('click', () => { setTraining(false); newNetwork(); });

  const paintButtons = [...document.querySelectorAll('[data-paint]')];
  for (const button of paintButtons) {
    button.addEventListener('click', () => {
      paintLabel = Number(button.dataset.paint);
      for (const b of paintButtons) b.setAttribute('aria-pressed', String(b === button));
    });
  }

  function planePosition(event) {
    const rect = $('surface').getBoundingClientRect();
    const px = event.clientX - rect.left, py = event.clientY - rect.top;
    const [x, y] = planeTransform(rect.width, rect.height).toPlane(px, py);
    return { px, py, x, y, width: rect.width };
  }

  $('surface').addEventListener('click', (event) => {
    const { x, y } = planePosition(event);
    trainPoints.push({ x, y, label: event.shiftKey ? 1 - paintLabel : paintLabel });
    latest.train = engine.evaluate(net, trainPoints);
    showPointCount();
    render();
  });

  $('surface').addEventListener('pointermove', (event) => {
    if (event.pointerType === 'touch') return;
    const { px, py, x, y, width } = planePosition(event);
    const probe = $('canvas-probe');
    probe.hidden = false;
    probe.textContent = `(${x.toFixed(2)}, ${y.toFixed(2)})  P(B) = ${(engine.predictor(net)(x, y) * 100).toFixed(1)}%`;
    probe.style.left = `${Math.min(width - probe.offsetWidth - 16, px)}px`;
    probe.style.top = `${py}px`;
  });
  $('surface').addEventListener('pointerleave', () => { $('canvas-probe').hidden = true; });

  $('export-weights').addEventListener('click', () => {
    const blob = new Blob([JSON.stringify(engine.toJSON(net), null, 2)], { type: 'application/json' });
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = `tensile-${net.sizes.join('-')}.json`;
    link.click();
    URL.revokeObjectURL(link.href);
  });

  new ResizeObserver(render).observe($('surface'));
  document.fonts.ready.then(() => render()); // canvas text needs the web font

  // Browsers restore form values on reload; start from what the controls actually show.
  $('hidden-value').textContent = $('hidden').value;
  $('noise-value').textContent = `${$('noise').value}%`;
  $('lr-value').textContent = learningRate().toFixed(4);
  showDatasetText();
  newData();
  newNetwork();
})();
