import { analyse, prepare } from "./backend.js";

const $ = (id) => document.getElementById(id);
const items = [];
let current = null;
let running = false;

const percent = (p) => `${(p * 100).toFixed(1)}%`;

function advice(r) {
  if (!r.usable) return "The photograph failed a basic check, so this result is not reliable.";
  if (r.prediction !== "normal" && r.needs_review) return "The model sees signs of disease, but is unsure. A person should look at this one.";
  if (r.prediction !== "normal") return "The model sees signs of disease. Only an eye examination can confirm that.";
  if (r.needs_review) return "Probably normal, but the model can't rule disease out. A person should look at this one.";
  return "The model sees no sign of the three diseases it knows.";
}

function show(item) {
  current = item;
  const r = item.result;
  $("empty").hidden = true;
  $("result").hidden = false;
  $("filename").textContent = item.file.name;
  $("prompt").hidden = Boolean(r);
  for (const id of ["photo", "heat"]) $(id).hidden = !r;
  $("fade").hidden = !r;
  $("bars").hidden = !r;
  $("print").hidden = !r;
  $("notes").replaceChildren();
  $("known").hidden = true;
  $("advice").className = "advice";
  if (!r) {
    $("label").textContent = item.error ? "Not analysed" : "Analysing";
    $("advice").textContent = item.error || "The first photograph waits for the model to load. After that it takes a second or two.";
    $("advice").classList.toggle("alert", Boolean(item.error));
  } else {
    $("photo").src = r.images.input;
    $("photo").alt = `Fundus photograph ${item.file.name}`;
    $("heat").src = r.images.heatmap;
    $("heat").alt = "Heatmap of the areas that influenced the result";
    $("heat").style.opacity = $("mix").value / 100;
    $("label").textContent = r.label;
    $("advice").textContent = advice(r);
    $("advice").classList.toggle("alert", r.prediction !== "normal" || r.needs_review);
    for (const row of $("bars").children) {
      const p = r.probabilities[row.dataset.class];
      row.classList.toggle("top", row.dataset.class === r.prediction);
      row.querySelector("i").style.setProperty("--p", percent(p));
      row.querySelector("b").textContent = percent(p);
    }
    $("known").hidden = !item.known;
    if (item.known) {
      const right = item.known === (r.prediction === "normal" ? "Healthy" : r.label);
      $("known").textContent = `The model is ${right ? "right" : "wrong"} here. Real diagnosis: ${item.known.toLowerCase()}.`;
    }
    for (const note of r.quality_notes) {
      const li = document.createElement("li");
      li.textContent = note;
      $("notes").append(li);
    }
  }
  drawList();
}

function drawList() {
  $("queue").hidden = items.length === 0;
  $("csv").hidden = !items.some((i) => i.result);
  $("list").replaceChildren(...items.map((item) => {
    const li = document.createElement("li");
    const button = document.createElement("button");
    const text = document.createElement("span");
    const name = document.createElement("small");
    button.type = "button";
    button.setAttribute("aria-current", item === current);
    button.onclick = () => show(item);
    const pic = document.createElement(item.result ? "img" : "span");
    if (item.result) { pic.src = item.result.images.input; pic.alt = ""; } else pic.className = "blank";
    text.textContent = item.result
      ? `${item.result.label}, ${percent(item.result.confidence)}`
      : item.error ? "Not analysed" : "Waiting";
    if (item.error || item.result?.needs_review) {
      const flag = document.createElement("small");
      flag.className = "alert";
      flag.textContent = item.error ? "Error" : "Needs review";
      text.append(flag);
    }
    name.textContent = item.file.name;
    text.append(name);
    button.append(pic, text);
    li.append(button);
    return li;
  }));
}

async function work() {
  if (running) return;
  running = true;
  $("lens").classList.add("busy");
  let item;
  while ((item = items.find((i) => !i.result && !i.error))) {
    if (!current || item.first) show(item);
    try {
      item.result = await analyse(item.file);
    } catch (error) {
      item.error = error.message;
    }
    if (item === current) show(item); else drawList();
  }
  $("lens").classList.remove("busy");
  running = false;
}

function add(files, known) {
  [...files].forEach((file, i) => items.push({ file, known, first: i === 0 }));
  drawList();
  work();
}

$("files").addEventListener("change", (e) => { add(e.target.files); e.target.value = ""; });
$("mix").addEventListener("input", (e) => { $("heat").style.opacity = e.target.value / 100; });
$("print").addEventListener("click", () => window.print());
for (const type of ["dragover", "dragleave", "drop"]) {
  $("lens").addEventListener(type, (e) => {
    e.preventDefault();
    $("lens").classList.toggle("over", type === "dragover");
    if (type === "drop") add(e.dataTransfer.files);
  });
}
for (const button of document.querySelectorAll("[data-sample]")) {
  button.addEventListener("click", async () => {
    const response = await fetch(button.dataset.sample);
    add([new File([await response.blob()], button.dataset.sample.split("/").pop())], button.dataset.known);
  });
}
$("csv").addEventListener("click", () => {
  // a leading quote stops spreadsheets from running a file name as a formula
  const cell = (v) => `"${String(v).replace(/^([=+\-@])/, "'$1").replaceAll('"', '""')}"`;
  const done = items.filter((i) => i.result);
  const classes = Object.keys(done[0].result.probabilities);
  const rows = [["file", "prediction", "confidence", "needs_review", ...classes, "notes"]];
  for (const { file, result: r } of done) {
    rows.push([file.name, r.label, r.confidence.toFixed(4), r.needs_review,
      ...classes.map((c) => r.probabilities[c].toFixed(4)), r.quality_notes.join(" ")]);
  }
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([rows.map((r) => r.map(cell).join(",")).join("\n")], { type: "text/csv" }));
  link.download = "fundus-results.csv";
  link.click();
  URL.revokeObjectURL(link.href);
});

prepare((text) => {
  $("status").textContent = text;
  $("status").hidden = !text;
});
