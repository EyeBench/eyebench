/* Sortable leaderboard tables for the EyeBench docs.
 *
 * Tables rendered by docs/gen_metric_tables.py carry `data-eb-sortable`.
 * Each sortable <th> has `data-sort` ("num" or "text") and, for metrics,
 * `data-dir` with the direction that puts the best model first. Each <td>
 * has a `data-v` sort key. No external dependencies.
 */
(function () {
  "use strict";

  function sortTable(table, th) {
    var headRow = th.parentElement;
    var index = Array.prototype.indexOf.call(headRow.children, th);
    var type = th.getAttribute("data-sort");
    var best = th.getAttribute("data-dir") || (type === "text" ? "asc" : "desc");
    var current = th.getAttribute("aria-sort");
    var dir;
    if (current === "ascending") dir = "desc";
    else if (current === "descending") dir = "asc";
    else dir = best;

    headRow.querySelectorAll("th[aria-sort]").forEach(function (el) {
      el.removeAttribute("aria-sort");
    });
    th.setAttribute("aria-sort", dir === "asc" ? "ascending" : "descending");

    var tbody = table.tBodies[0];
    var rows = Array.prototype.slice.call(tbody.rows);
    var sign = dir === "asc" ? 1 : -1;
    rows.sort(function (a, b) {
      var va = a.cells[index] ? a.cells[index].getAttribute("data-v") : "";
      var vb = b.cells[index] ? b.cells[index].getAttribute("data-v") : "";
      if (type === "text") return sign * String(va).localeCompare(String(vb));
      var na = va === "" || va === null ? NaN : parseFloat(va);
      var nb = vb === "" || vb === null ? NaN : parseFloat(vb);
      if (isNaN(na) && isNaN(nb)) return 0;
      if (isNaN(na)) return 1; // missing values always last
      if (isNaN(nb)) return -1;
      return sign * (na - nb);
    });
    rows.forEach(function (row) {
      tbody.appendChild(row);
    });
  }

  function init() {
    document.querySelectorAll("table[data-eb-sortable]").forEach(function (table) {
      if (table.dataset.ebReady) return;
      table.dataset.ebReady = "1";
      var head = table.tHead.rows[table.tHead.rows.length - 1];
      Array.prototype.forEach.call(head.cells, function (th) {
        if (!th.hasAttribute("data-sort")) return;
        th.tabIndex = 0;
        th.setAttribute("role", "columnheader button");
        th.addEventListener("click", function (event) {
          if (event.target.closest("a")) return; // let header links work
          sortTable(table, th);
        });
        th.addEventListener("keydown", function (event) {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            sortTable(table, th);
          }
        });
      });
    });
  }

  // Material's instant navigation swaps pages without a reload.
  if (window.document$ && typeof window.document$.subscribe === "function") {
    window.document$.subscribe(init);
  } else if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
