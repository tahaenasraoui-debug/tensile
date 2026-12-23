// Places a computation graph on a grid of columns, left to right. No DOM access, so it can be
// tested in Node.
(function (root) {
  'use strict';

  const NODE = { width: 148, height: 62 };
  const GAP = { column: 46, row: 20 };
  const LANE = 14; // height reserved for an edge passing through a column

  // Returns { width, height, nodes: [{ id, x, y }], edges: [{ from, to, points }] }, where
  // x and y are box centers and points run from the parent's right side to the child's left.
  function layout(nodes) {
    const children = nodes.map(() => []);
    for (const node of nodes) for (const p of node.parents) children[p].push(node.id);

    // Column = longest path from an input. Inputs then move right, next to their first use.
    const column = [];
    for (const node of nodes) {
      column[node.id] = node.parents.length ? 1 + Math.max(...node.parents.map((p) => column[p])) : 0;
    }
    for (const node of nodes) {
      if (!node.parents.length && children[node.id].length) {
        column[node.id] = Math.min(...children[node.id].map((c) => column[c])) - 1;
      }
    }

    // Edges that skip columns get a placeholder in each one, so they are routed around boxes.
    const items = nodes.map((node) => ({ column: column[node.id], height: NODE.height, near: [] }));
    const link = (a, b) => { items[a].near.push(b); items[b].near.push(a); };
    const edges = [];
    for (const node of nodes) {
      for (const parent of new Set(node.parents)) {
        const via = [];
        let previous = parent;
        for (let c = column[parent] + 1; c < column[node.id]; c++) {
          items.push({ column: c, height: LANE, near: [] });
          link(previous, items.length - 1);
          previous = items.length - 1;
          via.push(previous);
        }
        link(previous, node.id);
        edges.push({ from: parent, to: node.id, via });
      }
    }

    // Pull every item toward its neighbours, then push overlapping ones apart.
    const columns = [];
    items.forEach((item, i) => (columns[item.column] ??= []).push(i));
    const distance = (a, b) => (items[a].height + items[b].height) / 2 + GAP.row;
    const separate = (list) => {
      const target = list.map((i) => items[i].y);
      for (let k = 1; k < list.length; k++) {
        items[list[k]].y = Math.max(items[list[k]].y, items[list[k - 1]].y + distance(list[k - 1], list[k]));
      }
      const shift = list.reduce((sum, i, k) => sum + target[k] - items[i].y, 0) / list.length;
      for (const i of list) items[i].y += shift;
    };
    for (const list of columns) {
      list.forEach((i, k) => { items[i].y = k; });
      separate(list);
    }
    for (let sweep = 0; sweep < 24; sweep++) {
      for (const list of sweep % 2 ? columns.slice().reverse() : columns) {
        for (const i of list) {
          const { near } = items[i];
          if (near.length) items[i].y = near.reduce((sum, n) => sum + items[n].y, 0) / near.length;
        }
        list.sort((a, b) => items[a].y - items[b].y || a - b);
        separate(list);
      }
    }

    const top = Math.min(...items.map((item) => item.y - item.height / 2));
    const bottom = Math.max(...items.map((item) => item.y + item.height / 2));
    const x = (item) => item.column * (NODE.width + GAP.column) + NODE.width / 2;
    const y = (item) => item.y - top;
    return {
      width: columns.length * (NODE.width + GAP.column) - GAP.column,
      height: bottom - top,
      nodes: nodes.map((node) => ({ id: node.id, x: x(items[node.id]), y: y(items[node.id]) })),
      edges: edges.map(({ from, to, via }) => ({
        from,
        to,
        points: [
          [x(items[from]) + NODE.width / 2, y(items[from])],
          ...via.flatMap((v) => [-1, 1].map((s) => [x(items[v]) + s * NODE.width / 2, y(items[v])])),
          [x(items[to]) - NODE.width / 2, y(items[to])]
        ]
      }))
    };
  }

  const api = { NODE, layout };
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.GraphLayout = api;
})(typeof self === 'undefined' ? this : self);
