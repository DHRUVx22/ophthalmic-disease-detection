// Analyses photographs in the browser. Same interface as app/static/backend.js.
import * as ort from "./ort/ort.wasm.min.mjs";
import { SIZE, checkQuality, overlay, preprocess } from "./pipeline.js";

const MAX_PIXELS = 50_000_000;
ort.env.wasm.wasmPaths = new URL("./ort/", import.meta.url).href;
ort.env.wasm.numThreads = 1; // threads need headers that GitHub Pages cannot send

let session;
let config;

async function load(report) {
  report("Loading the model");
  // not awaited at the top of the file: that would leave the buttons dead until it arrived
  config = await (await fetch("./model.json")).json();
  const response = await fetch("./model.onnx");
  if (!response.ok) throw new Error(`model: ${response.status}`);
  const chunks = [];
  let received = 0;
  for (const reader = response.body.getReader(); ;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    report(`Loading the model, ${Math.min(99, Math.round(100 * received / config.bytes))}%`);
  }
  report("Starting the model");
  const model = new Uint8Array(await new Blob(chunks).arrayBuffer());
  const ready = await ort.InferenceSession.create(model, { executionProviders: ["wasm"] });
  report("");
  return ready;
}

export function prepare(report = () => {}) {
  session = load(report);
  session.catch(() => report("The model did not load. Check your connection and reload the page."));
}

export async function readImage(file) {
  let bitmap;
  try {
    bitmap = await createImageBitmap(file, { colorSpaceConversion: "none" });
  } catch {
    throw new Error("This file is not a readable image. Use JPG or PNG.");
  }
  const { width, height } = bitmap;
  if (width * height > MAX_PIXELS) {
    throw new Error("The image is too large. Use one under 50 megapixels.");
  }
  const canvas = Object.assign(document.createElement("canvas"), { width, height });
  const context = canvas.getContext("2d", { willReadFrequently: true });
  context.drawImage(bitmap, 0, 0);
  bitmap.close();
  const rgba = context.getImageData(0, 0, width, height).data;
  const data = new Uint8Array(width * height * 3);
  for (let p = 0, q = 0; p < rgba.length; p += 4, q += 3) {
    data[q] = rgba[p];
    data[q + 1] = rgba[p + 1];
    data[q + 2] = rgba[p + 2];
  }
  return { data, width, height };
}

function toDataUrl({ data, width, height }) {
  const canvas = Object.assign(document.createElement("canvas"), { width, height });
  const pixels = new ImageData(width, height);
  for (let p = 0, q = 0; q < data.length; p += 4, q += 3) {
    pixels.data.set([data[q], data[q + 1], data[q + 2], 255], p);
  }
  canvas.getContext("2d").putImageData(pixels, 0, 0);
  return canvas.toDataURL("image/jpeg", 0.9);
}

export async function analyse(file) {
  const photo = await readImage(file);
  let model;
  try {
    model = await session;
  } catch {
    throw new Error("The model did not load. Check your connection and reload the page.");
  }
  // let the page repaint before the heavy part
  await new Promise((done) => setTimeout(done, 20));
  const { usable, notes } = checkQuality(photo);
  const clean = preprocess(photo);
  const input = new ort.Tensor("float32", Float32Array.from(clean.data), [1, SIZE, SIZE, 3]);
  const output = await model.run({ image: input });
  const p = Array.from(output.probabilities.data);
  const top = p.indexOf(Math.max(...p));
  const normal = config.classes.indexOf("normal");
  const disease = 1 - p[normal];
  const [, , rows, cols] = output.cams.dims;
  const cam = Array.from(output.cams.data.slice(top * rows * cols, (top + 1) * rows * cols));
  return {
    prediction: config.classes[top],
    label: config.labels[config.classes[top]],
    confidence: p[top],
    probabilities: Object.fromEntries(config.classes.map((c, i) => [c, p[i]])),
    disease_probability: disease,
    refer: disease >= config.screen_threshold,
    needs_review: !usable || p[top] < config.review_below
      || (top === normal && disease >= config.screen_threshold),
    usable,
    quality_notes: notes,
    model: config.model,
    images: { input: toDataUrl(clean), heatmap: toDataUrl(overlay(clean, cam, rows)) },
  };
}
