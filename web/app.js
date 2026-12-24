/* app.js - front end for the Numerical Analysis Toolkit.
 *
 * The page is a thin client: every panel collects the user's own inputs and
 * POSTs them to /api/compute, which runs the Python code in methods.py and
 * returns a headline, summary chips, tables and PNG figures.
 */

const TOPICS = [
  {
    topic: "interpolation",
    num: "1",
    title: "Interpolation",
    heading: "Newton divided differences & Lagrange",
    sub: "Type your own data points, or a function f(x) to sample. Both methods build the same polynomial.",
    fields: [
      { name: "fx", label: "f(x)", optional: "optional", wide: true, mono: true,
        value: "exp(x)", hint: "used only when the y values are left empty" },
      { name: "x_values", label: "x values", wide: true, mono: true,
        value: "0, 0.5, 1, 1.5, 2" },
      { name: "y_values", label: "y values", optional: "optional", wide: true, mono: true,
        value: "", placeholder: "leave empty to use f(x)" },
      { name: "eval_at", label: "evaluate P at x =", narrow: true, value: "1.25" }
    ]
  },
  {
    topic: "bisection",
    num: "2",
    title: "Bisection",
    heading: "Solving f(x) = 0 by bisection",
    sub: "Give an interval [a, b] where f changes sign. The interval is halved until it is smaller than the tolerance.",
    fields: [
      { name: "fx", label: "f(x)", wide: true, mono: true, value: "x**3 - x - 2" },
      { name: "a", label: "a", narrow: true, value: "1" },
      { name: "b", label: "b", narrow: true, value: "2" },
      { name: "tol", label: "tolerance", narrow: true, value: "1e-6" },
      { name: "max_iter", label: "max iterations", narrow: true, value: "100" }
    ]
  },
  {
    topic: "open",
    num: "3",
    title: "Secant & Newton",
    heading: "Open methods: secant and Newton-Raphson",
    sub: "Faster than bisection, but they need a good starting point and no bracket.",
    fields: [
      { name: "method", label: "method", type: "select", wide: true,
        value: "newton",
        options: [
          { value: "newton", label: "Newton-Raphson  x - f(x)/f'(x)" },
          { value: "secant", label: "Secant method (two initial guesses)" }
        ] },
      { name: "fx", label: "f(x)", wide: true, mono: true, value: "x**3 - x - 2" },
      { name: "dfx", label: "f'(x)", optional: "optional", wide: true, mono: true,
        value: "3*x**2 - 1", hint: "leave empty for a numerical derivative" },
      { name: "x0", label: "x0", narrow: true, value: "1.5" },
      { name: "x1", label: "x1", optional: "secant only", narrow: true, value: "2" },
      { name: "tol", label: "tolerance", narrow: true, value: "1e-8" },
      { name: "max_iter", label: "max iterations", narrow: true, value: "50" }
    ]
  },
  {
    topic: "integration",
    num: "4",
    title: "Integration",
    heading: "Trapezoidal and Simpson rules",
    sub: "Type the integrand and the interval. Simpson 1/3 needs an even n, Simpson 3/8 a multiple of 3 (the code fixes n and says so).",
    fields: [
      { name: "fx", label: "f(x)", wide: true, mono: true, value: "sin(x)" },
      { name: "a", label: "a", narrow: true, value: "0" },
      { name: "b", label: "b", narrow: true, value: "3.141592653589793" },
      { name: "n", label: "n (sub-intervals)", narrow: true, value: "8" },
      { name: "method", label: "rule", type: "select", wide: true, value: "simpson13",
        options: [
          { value: "trapezoidal", label: "Trapezoidal rule" },
          { value: "simpson13", label: "Simpson 1/3 rule" },
          { value: "simpson38", label: "Simpson 3/8 rule" },
          { value: "all", label: "All three, side by side" }
        ] }
    ]
  },
  {
    topic: "linear_systems",
    num: "5",
    title: "Linear systems",
    heading: "Jacobi and Gauss-Seidel iteration",
    sub: "One row of A per line. Both methods need a diagonally dominant matrix to be safe.",
    fields: [
      { name: "A", label: "matrix A", type: "textarea", wide: true, mono: true, rows: 4,
        value: "10 -1 2 0\n-1 11 -1 3\n2 -1 10 -1\n0 3 -1 8" },
      { name: "b", label: "vector b", wide: true, mono: true, value: "6, 25, -11, 15" },
      { name: "method", label: "method", type: "select", wide: true,
        value: "gauss_seidel",
        options: [
          { value: "gauss_seidel", label: "Gauss-Seidel" },
          { value: "jacobi", label: "Jacobi" }
        ] },
      { name: "tol", label: "tolerance", narrow: true, value: "1e-10" },
      { name: "max_iter", label: "max iterations", narrow: true, value: "500" },
      { name: "x0", label: "initial guess x0", optional: "optional", wide: true,
        mono: true, value: "", placeholder: "leave empty to start from zeros" }
    ]
  },
  {
    topic: "lu",
    num: "6",
    title: "LU decomposition",
    heading: "Doolittle LU with partial pivoting",
    sub: "Factor P A = L U once, then solve with two triangular systems.",
    fields: [
      { name: "A", label: "matrix A", type: "textarea", wide: true, mono: true, rows: 3,
        value: "2 1 -1\n-3 -1 2\n-2 1 2" },
      { name: "b", label: "vector b", wide: true, mono: true, value: "8, -11, -3" }
    ]
  },
  {
    topic: "curve_fitting",
    num: "7",
    title: "Curve fitting",
    heading: "Least squares, linear and nonlinear",
    sub: "The nonlinear models are linearised first (ln y, ln x or 1/y), fitted by least squares, then converted back.",
    fields: [
      { name: "x_values", label: "x values", wide: true, mono: true, value: "1, 2, 3, 4, 5, 6" },
      { name: "y_values", label: "y values", wide: true, mono: true,
        value: "4.9, 8.1, 13.4, 22.1, 36.4, 60.2" },
      { name: "model", label: "model", type: "select", wide: true, value: "exponential",
        options: [
          { value: "linear", label: "linear        y = a + b x" },
          { value: "exponential", label: "exponential   y = a e^(b x)" },
          { value: "power", label: "power         y = a x^b" },
          { value: "logarithmic", label: "logarithmic   y = a + b ln x" },
          { value: "saturation", label: "saturation    y = a x / (b + x)" }
        ] },
      { name: "predict_at", label: "predict at x", optional: "optional", wide: true,
        value: "7" }
    ]
  }
];

const state = { topic: TOPICS[0].topic };

/* ---------------------------------------------------------------- render */

function fieldHtml(f) {
  const cls = "field" + (f.wide ? " wide" : "") + (f.narrow ? " narrow" : "");
  const mono = f.mono ? " mono" : "";
  const opt = f.optional ? ` <span class="opt">(${f.optional})</span>` : "";
  const hint = f.hint ? `<span class="hint">${f.hint}</span>` : "";
  let control;
  if (f.type === "select") {
    const opts = f.options.map(o =>
      `<option value="${o.value}"${o.value === f.value ? " selected" : ""}>${o.label}</option>`
    ).join("");
    control = `<select name="${f.name}">${opts}</select>`;
  } else if (f.type === "textarea") {
    control = `<textarea name="${f.name}" rows="${f.rows || 3}" class="mono" ` +
      `placeholder="${f.placeholder || ""}">${f.value || ""}</textarea>`;
  } else {
    control = `<input type="text" name="${f.name}" class="${mono.trim()}" ` +
      `value="${f.value || ""}" placeholder="${f.placeholder || ""}">`;
  }
  return `<label class="${cls}"><span class="label">${f.label}${opt}</span>` +
         `${control}${hint}</label>`;
}

function build() {
  const tabs = document.getElementById("tabs");
  const panels = document.getElementById("panels");
  tabs.innerHTML = TOPICS.map(t =>
    `<button class="tab" data-topic="${t.topic}" type="button">` +
    `<span class="num">${t.num}</span>${t.title}</button>`
  ).join("");
  panels.innerHTML = TOPICS.map(t => `
    <section class="panel" id="panel-${t.topic}" data-topic="${t.topic}">
      <div class="layout">
        <div class="card">
          <h2>${t.heading}</h2>
          <p class="sub">${t.sub}</p>
          <form>
            <div class="fields">${t.fields.map(fieldHtml).join("")}</div>
            <div class="actions">
              <button class="primary" type="submit">Compute</button>
              <button class="ghost" type="button" data-reset>Reset example</button>
            </div>
          </form>
        </div>
        <div class="card results-card">
          <div class="placeholder">Enter your values on the left and press <b>Compute</b>.</div>
          <div class="results" hidden></div>
        </div>
      </div>
    </section>`).join("");

  tabs.querySelectorAll(".tab").forEach(btn => {
    btn.addEventListener("click", () => activate(btn.dataset.topic));
  });

  TOPICS.forEach(t => {
    const panel = document.getElementById("panel-" + t.topic);
    panel.querySelector("form").addEventListener("submit", ev => {
      ev.preventDefault();
      run(panel);
    });
    panel.querySelector("[data-reset]").addEventListener("click", () => {
      resetExample(panel);
    });
  });

  activate(TOPICS[0].topic);
}

function activate(topic) {
  if (!TOPICS.some(t => t.topic === topic)) return;
  state.topic = topic;
  document.querySelectorAll(".tab").forEach(b =>
    b.classList.toggle("active", b.dataset.topic === topic));
  document.querySelectorAll(".panel").forEach(p =>
    p.classList.toggle("active", p.dataset.topic === topic));
}

function resetExample(panel) {
  const spec = TOPICS.find(t => t.topic === panel.dataset.topic);
  spec.fields.forEach(f => {
    const input = panel.querySelector(`[name="${f.name}"]`);
    if (input) input.value = f.value || "";
  });
}

/* ---------------------------------------------------------------- submit */

async function run(panel) {
  const form = panel.querySelector("form");
  const button = form.querySelector("button.primary");
  const data = { topic: panel.dataset.topic };
  new FormData(form).forEach((value, key) => { data[key] = value; });

  button.disabled = true;
  const label = button.textContent;
  button.textContent = "Computing...";
  const t0 = performance.now();
  try {
    const resp = await fetch("/api/compute", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data)
    });
    const json = await resp.json();
    if (!json.ok) {
      showError(panel, json.error || "the server could not compute this input");
    } else {
      render(panel, json, performance.now() - t0);
    }
  } catch (err) {
    showError(panel, "could not reach the Python server: " + err);
  } finally {
    button.disabled = false;
    button.textContent = label;
  }
}

function showError(panel, message) {
  const out = panel.querySelector(".results");
  out.hidden = false;
  panel.querySelector(".placeholder").hidden = true;
  out.innerHTML = `<div class="error"><b>Input problem:</b> ${escapeHtml(message)}</div>`;
}

function render(panel, r, ms) {
  const out = panel.querySelector(".results");
  out.hidden = false;
  panel.querySelector(".placeholder").hidden = true;

  let html = `<div class="headline">${escapeHtml(r.headline)}</div>`;
  html += `<div class="status">computed in ${ms.toFixed(0)} ms on the local Python server</div>`;

  if (r.summary && r.summary.length) {
    html += `<div class="chips">` + r.summary.map(s =>
      `<div class="chip"><span>${escapeHtml(s.label)}</span><b>${escapeHtml(String(s.value))}</b></div>`
    ).join("") + `</div>`;
  }

  if (r.plots && r.plots.length) {
    html += r.plots.map(p =>
      `<figure class="plot"><img alt="${escapeHtml(p.title)}" src="${p.src}">` +
      `<figcaption>${escapeHtml(p.title)}</figcaption></figure>`
    ).join("");
  }

  if (r.tables && r.tables.length) {
    html += r.tables.map(t => {
      const head = t.columns.map(c => `<th>${escapeHtml(c)}</th>`).join("");
      const body = t.rows.map(row =>
        `<tr>` + row.map(c => `<td>${escapeHtml(String(c))}</td>`).join("") + `</tr>`
      ).join("");
      return `<div class="table-block"><h3>${escapeHtml(t.title)}</h3>` +
             `<div class="table-wrap"><table class="data"><thead><tr>${head}</tr></thead>` +
             `<tbody>${body}</tbody></table></div></div>`;
    }).join("");
  }

  if (r.notes && r.notes.filter(Boolean).length) {
    html += `<ul class="notes">` + r.notes.filter(Boolean).map(n =>
      `<li>${escapeHtml(n)}</li>`).join("") + `</ul>`;
  }

  out.innerHTML = html;
}

function escapeHtml(value) {
  return String(value == null ? "" : value)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

/* ---------------------------------------------------------------- start */

document.addEventListener("DOMContentLoaded", () => {
  build();
  const params = new URLSearchParams(location.search);
  const tab = params.get("tab");
  const demo = params.get("demo");
  if (tab) activate(tab);
  if (demo) {
    activate(demo);
    const panel = document.getElementById("panel-" + demo);
    const spec = TOPICS.find(t => t.topic === demo);
    // a prefilled link may carry any field value: ?demo=bisection&fx=cos(x)-x&a=0
    if (panel && spec) {
      spec.fields.forEach(f => {
        const value = params.get(f.name);
        if (value === null) return;
        const input = panel.querySelector(`[name="${f.name}"]`);
        if (input) input.value = value;
      });
    }
    if (panel) setTimeout(() => run(panel), 60);
  }
});
