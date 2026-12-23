// Graph inspector page: draws a graph exported by Tensor.to_graph_dict() and steps through its
// backward pass.
(() => {
  'use strict';

  const { NODE, layout } = window.GraphLayout;
  const $ = (id) => document.getElementById(id);
  const live = document.documentElement.dataset.live === 'true';
  const PLAY_INTERVAL = 900, TRAIN_INTERVAL = 80, STEPS_PER_REQUEST = 2;

  // What each operation computes, and what it passes back. g is the gradient of its result.
  const rules = {
    Add: ['a + b', 'Passes g to both inputs unchanged. Inputs that were broadcast get it summed back to their own shape.'],
    Sub: ['a − b', 'Passes g to a and −g to b.'],
    Neg: ['−a', 'Passes back −g.'],
    Mul: ['a · b', 'Passes g · b to a, and g · a to b.'],
    Div: ['a / b', 'Passes g / b to a, and −g · a / b² to b.'],
    Pow: ['aⁿ', 'Passes back g · n · aⁿ⁻¹.'],
    MatMul: ['A B', 'Passes g Bᵀ to A, and Aᵀ g to B.'],
    Exp: ['eᵃ', 'Passes back g · eᵃ, reusing its own result.'],
    Log: ['ln a', 'Passes back g / a.'],
    ReLU: ['max(0, a)', 'Passes g where a was positive, and 0 elsewhere.'],
    LeakyReLU: ['a, or slope · a when negative', 'Passes g where a was positive, and slope · g elsewhere.'],
    Sigmoid: ['s = 1 / (1 + e⁻ᵃ)', 'Passes back g · s · (1 − s). At most a quarter of g gets through.'],
    Tanh: ['t = tanh a', 'Passes back g · (1 − t²). Little gets through where t is close to ±1.'],
    GELU: ['a · Φ(a), approximated with tanh', 'Passes back g times the derivative of the approximation.'],
    Sum: ['sum of a', 'Copies g to every element that was summed.'],
    Mean: ['mean of a', 'Shares g equally: every element gets g / n.'],
    Reshape: ['same values, new shape', 'Reshapes g back to the input’s shape.'],
    Transpose: ['axes reordered', 'Puts the axes of g back in their original order.'],
    Index: ['selected elements', 'Puts g back where the elements came from, and 0 elsewhere.'],
    Conv2d: ['slides each kernel over the image', 'The kernel gets g correlated with the input patches. The image gets g spread back through the kernel.'],
    MaxPool2d: ['largest value in each window', 'Passes g only to the element that won each window. The others get 0.'],
    LayerNorm: ['normalizes each sample', 'Accounts for the mean and variance also depending on the input.'],
    BatchNorm1d: ['normalizes each feature over the batch', 'Accounts for the mean and variance also depending on the input.'],
    Dropout: ['zeroes random elements', 'Passes g through the elements that were kept.'],
    Softmax: ['p = eᵃ / Σeᵃ', 'Passes back p · (g − Σ g · p).'],
    CrossEntropyLoss: ['−log of the probability given to the right class, averaged', 'Passes back (softmax(logits) − target) / N.']
  };

  let graph = null;
  let position = 0;    // how many operations have run backward
  let selected = null; // id of the node shown in the details panel
  let playing = null;
  let boxes = [], paths = [];

  // ---------------------------------------------------------------- helpers
  const number = (v) => (v !== 0 && (Math.abs(v) < 0.001 || Math.abs(v) >= 10000) ? v.toExponential(2) : String(Number(v.toPrecision(4))));
  const shapeText = (shape) => (shape.length ? shape.join(' × ') : 'scalar');
  const operation = (node) => node.op.replace(/\(.*/, '');
  const title = (node) => node.op || node.name || 'constant';
  const describe = (node) => (node.op && node.name ? `${node.name} (${node.op})` : title(node));

  function element(tag, attributes = {}, ...content) {
    const el = document.createElement(tag);
    Object.assign(el, attributes);
    el.append(...content);
    return el;
  }

  function svgElement(tag, attributes, text) {
    const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [name, value] of Object.entries(attributes)) el.setAttribute(name, value);
    if (text !== undefined) el.textContent = text;
    return el;
  }

  // ---------------------------------------------------------------- drawing
  function drawGraph() {
    const placed = layout(graph.nodes);
    const svg = $('graph'), margin = 6;
    svg.setAttribute('viewBox', `${-margin} ${-margin} ${placed.width + margin * 2} ${placed.height + margin * 2}`);
    svg.style.maxWidth = `${placed.width + margin * 2}px`;
    svg.style.minWidth = `${(placed.width + margin * 2) * 0.68}px`; // smaller than this, text is unreadable
    svg.replaceChildren();

    paths = placed.edges.map(({ from, to, points }) => {
      let d = `M${points[0]}`;
      for (let i = 1; i < points.length; i++) {
        const [x0, y0] = points[i - 1], [x1, y1] = points[i], middle = (x0 + x1) / 2;
        d += ` C${middle},${y0} ${middle},${y1} ${x1},${y1}`;
      }
      const el = svgElement('path', { d });
      svg.append(el);
      return { from, to, el };
    });

    boxes = placed.nodes.map(({ id, x, y }) => {
      const node = graph.nodes[id];
      const kind = node.op ? 'result' : node.requires_grad ? 'parameter' : 'data';
      const group = svgElement('g', {
        class: `node ${kind}`, transform: `translate(${x - NODE.width / 2},${y - NODE.height / 2})`,
        tabindex: 0, role: 'button', 'aria-label': `${describe(node)}, ${shapeText(node.shape)}`
      });
      const center = NODE.width / 2;
      const gradient = svgElement('text', { x: center, y: 52, class: 'gradient' });
      group.append(
        svgElement('rect', { width: NODE.width, height: NODE.height, rx: 5 }),
        svgElement('text', { x: center, y: 19, class: 'title' }, title(node)),
        svgElement('text', { x: center, y: 35 }, shapeText(node.shape)),
        gradient
      );
      group.addEventListener('click', () => select(id));
      group.addEventListener('keydown', (event) => {
        if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); select(id); }
      });
      svg.append(group);
      return { group, gradient };
    });
  }

  function update() {
    const order = graph.backward_order;
    const done = new Set(order.slice(0, position));
    const active = position > 0 ? graph.nodes[order[position - 1]] : null;

    // A gradient is final once every operation that used the tensor has run backward.
    const waiting = graph.nodes.map(() => 0);
    for (const node of graph.nodes) {
      if (!done.has(node.id)) for (const p of new Set(node.parents)) waiting[p]++;
    }

    graph.nodes.forEach((node, id) => {
      const { group, gradient } = boxes[id];
      const touched = active && (id === active.id || (active.parents.includes(id) && node.requires_grad));
      group.classList.toggle('active', Boolean(touched));
      group.classList.toggle('selected', id === selected);
      gradient.textContent = !node.grad ? 'no gradient' : waiting[id] ? '· · ·' : `‖grad‖ ${number(node.grad.norm)}`;
    });
    for (const { from, to, el } of paths) {
      el.classList.toggle('active', Boolean(active) && to === active.id && graph.nodes[from].requires_grad);
      el.classList.toggle('done', done.has(to) && graph.nodes[from].requires_grad);
    }

    $('position').max = order.length;
    $('position').value = position;
    $('back').disabled = position === 0;
    $('forward').disabled = position === order.length;
    if (!active) {
      $('caption').textContent = 'The backward pass starts at the result, whose gradient with respect to itself is 1.';
    } else {
      const inputs = [...new Set(active.parents)].map((p) => graph.nodes[p]).filter((p) => p.requires_grad);
      $('caption').textContent = `Step ${position} of ${order.length}. ${describe(active)} passes gradients to ${inputs.map(describe).join(' and ')}.`;
    }
    showDetails();
  }

  function showDetails() {
    const node = graph.nodes[selected];
    const rows = [['Shape', shapeText(node.shape)]];
    const range = (s) => (node.shape.every((n) => n === 1) ? number(s.min) : `${number(s.min)} to ${number(s.max)}, norm ${number(s.norm)}`);
    if (node.value) rows.push(['Values', range(node.value)]);
    rows.push(['Gradient', node.grad ? range(node.grad) : 'Not needed: nothing trainable depends on it']);
    const rule = rules[operation(node)];
    if (rule) rows.push(['Computes', rule[0]], ['Backward', rule[1]]);
    $('details').replaceChildren(
      element('h2', {}, describe(node)),
      element('dl', {}, ...rows.flatMap(([term, text]) => [element('dt', {}, term), element('dd', {}, text)]))
    );
  }

  // ---------------------------------------------------------------- stepping
  function select(id) { selected = id; update(); }

  function goTo(step) {
    position = Math.max(0, Math.min(graph.backward_order.length, step));
    selected = position > 0 ? graph.backward_order[position - 1] : graph.backward_order[0];
    update();
  }

  function setPlaying(on) {
    clearInterval(playing);
    playing = null;
    if (on) {
      if (position === graph.backward_order.length) goTo(0);
      playing = setInterval(() => {
        goTo(position + 1);
        if (position === graph.backward_order.length) setPlaying(false);
      }, PLAY_INTERVAL);
    }
    $('play').textContent = playing ? 'Pause' : 'Play';
  }

  $('back').addEventListener('click', () => { setPlaying(false); goTo(position - 1); });
  $('forward').addEventListener('click', () => { setPlaying(false); goTo(position + 1); });
  $('position').addEventListener('input', () => { setPlaying(false); goTo(Number($('position').value)); });
  $('play').addEventListener('click', () => setPlaying(!playing));

  // ---------------------------------------------------------------- recorded graphs
  function showExample(index) {
    const example = window.TENSILE_GRAPHS[index];
    setPlaying(false);
    $('example-note').textContent = example.note;
    graph = example.graph;
    drawGraph();
    goTo(0);
  }

  // ---------------------------------------------------------------- live training
  function drawSurface({ surface, points, labels }) {
    const canvas = $('surface'), ctx = canvas.getContext('2d'), size = canvas.width;
    const cell = size / surface.size;
    surface.probs.forEach((p, i) => {
      const [r, g, b] = p < 0.5 ? [15, 118, 110] : [185, 56, 21], s = Math.abs(p - 0.5) * 1.5;
      ctx.fillStyle = `rgb(${248 + (r - 248) * s},${250 + (g - 250) * s},${252 + (b - 252) * s})`;
      ctx.fillRect((i % surface.size) * cell, Math.floor(i / surface.size) * cell, cell + 1, cell + 1);
    });
    points.forEach(([x, y], i) => {
      ctx.beginPath();
      ctx.arc((x / surface.limit + 1) * size / 2, (1 - y / surface.limit) * size / 2, 2.6, 0, Math.PI * 2);
      ctx.fillStyle = labels[i] ? '#b93815' : '#0f766e';
      ctx.strokeStyle = '#ffffff';
      ctx.fill();
      ctx.stroke();
    });
  }

  let training = false;

  async function requestStep(steps, reset = false) {
    const form = $('config');
    if (!form.reportValidity()) return false;
    const values = Object.fromEntries(new FormData(form));
    try {
      const response = await fetch('api/step', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...values, hidden: Number(values.hidden), lr: Number(values.lr), steps, reset })
      });
      const data = await response.json();
      if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : `Server error ${response.status}`);
      const sameShape = graph && JSON.stringify(graph.nodes.map((n) => [n.op, n.shape])) === JSON.stringify(data.graph.nodes.map((n) => [n.op, n.shape]));
      graph = data.graph;
      if (sameShape) update();
      else { drawGraph(); goTo(graph.backward_order.length); }
      drawSurface(data);
      showMetrics([['Steps', data.steps], ['Loss', data.loss.toFixed(4)], ['Accuracy', `${(data.accuracy * 100).toFixed(1)}%`]]);
      return true;
    } catch (error) {
      showMetrics([['Error', error instanceof TypeError ? 'The server is not responding.' : error.message]]);
      return false;
    }
  }

  function showMetrics(rows) {
    $('metrics').replaceChildren(...rows.flatMap(([k, v]) => [element('dt', {}, k), element('dd', {}, String(v))]));
  }

  async function setTraining(on) {
    training = on;
    $('train').textContent = on ? 'Pause' : 'Train';
    if (!on) return;
    // Waits for each answer before asking again, so a slow server never builds up a queue.
    while (training) {
      if (!(await requestStep(STEPS_PER_REQUEST))) return setTraining(false);
      await new Promise((resolve) => setTimeout(resolve, TRAIN_INTERVAL));
    }
  }

  if (live) {
    $('train').addEventListener('click', () => setTraining(!training));
    $('train-step').addEventListener('click', () => { setTraining(false); requestStep(1); });
    $('reset').addEventListener('click', () => { setTraining(false); requestStep(0, true); });
    $('config').addEventListener('change', (event) => {
      if (event.target.name !== 'lr') { setTraining(false); requestStep(0); }
    });
    $('config').addEventListener('submit', (event) => event.preventDefault());
    requestStep(0);
  } else {
    window.TENSILE_GRAPHS.forEach(({ title: text }, i) => $('example').append(new Option(text, i)));
    $('example').addEventListener('change', () => showExample(Number($('example').value)));
    showExample(Number($('example').value));
  }
})();
