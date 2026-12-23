'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { NODE, layout } = require('../../visualizer/web/layout.js');

const source = fs.readFileSync(path.join(__dirname, '../../visualizer/web/graphs.js'), 'utf8');
const window = {};
new Function('window', source)(window);

for (const { title, graph } of window.TENSILE_GRAPHS) {
  test(`${title}: no overlaps, edges run forward and avoid boxes`, () => {
    const { nodes, edges, width, height } = layout(graph.nodes);
    for (const a of nodes) {
      assert.ok(a.x - NODE.width / 2 >= 0 && a.x + NODE.width / 2 <= width);
      assert.ok(a.y - NODE.height / 2 >= -1e-9 && a.y + NODE.height / 2 <= height + 1e-9);
      for (const b of nodes) {
        if (a.id >= b.id) continue;
        assert.ok(Math.abs(a.x - b.x) >= NODE.width || Math.abs(a.y - b.y) >= NODE.height - 1e-9, `${a.id} overlaps ${b.id}`);
      }
    }
    for (const { from, to, points } of edges) {
      for (let i = 1; i < points.length; i++) assert.ok(points[i][0] > points[i - 1][0], `${from} to ${to} turns back`);
      for (const [x, y] of points) {
        const inside = nodes.find((n) => Math.abs(x - n.x) < NODE.width / 2 - 1 && Math.abs(y - n.y) < NODE.height / 2);
        assert.equal(inside, undefined);
      }
      // Pairs of points beyond the first and last cross a column at a constant height.
      for (let i = 1; i + 1 < points.length; i += 2) {
        const [x0, y] = points[i], x = (x0 + points[i + 1][0]) / 2;
        assert.ok(!nodes.some((n) => n.x === x && Math.abs(n.y - y) < NODE.height / 2), `${from} to ${to} crosses a box`);
      }
    }
  });
}
