// The Python preprocessing (retina/preprocess.py, retina/quality.py) in JavaScript.
// It follows OpenCV's arithmetic closely, because the model was trained on OpenCV's output.
// Images are { data, width, height } with three bytes per pixel, RGB.

export const SIZE = 256;
const DARK = 12;
const MIN_SIDE = 200;

const image = (width, height) => ({ data: new Uint8Array(width * height * 3), width, height });
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const byte = (v) => clamp(Math.round(v), 0, 255);
const mirror = (i, n) => (i < 0 ? -i : i >= n ? 2 * n - 2 - i : i);

export function cropToRetina(img) {
  const { data, width, height } = img;
  const rows = new Uint8Array(height);
  const cols = new Uint8Array(width);
  for (let y = 0, p = 0; y < height; y++) {
    for (let x = 0; x < width; x++, p += 3) {
      if (data[p] > DARK || data[p + 1] > DARK || data[p + 2] > DARK) rows[y] = cols[x] = 1;
    }
  }
  const count = (a) => a.reduce((s, v) => s + v, 0);
  if (count(rows) < 20 || count(cols) < 20) return img;
  const top = rows.indexOf(1), bottom = rows.lastIndexOf(1);
  const left = cols.indexOf(1), right = cols.lastIndexOf(1);
  const out = image(right - left + 1, bottom - top + 1);
  for (let y = 0; y < out.height; y++) {
    const from = ((top + y) * width + left) * 3;
    out.data.set(data.subarray(from, from + out.width * 3), y * out.width * 3);
  }
  return out;
}

function padToSquare(img) {
  const side = Math.max(img.width, img.height);
  const top = (side - img.height) >> 1, left = (side - img.width) >> 1;
  const out = image(side, side);
  for (let y = 0; y < img.height; y++) {
    out.data.set(img.data.subarray(y * img.width * 3, (y + 1) * img.width * 3),
      ((top + y) * side + left) * 3);
  }
  return out;
}

// For each output pixel, the input pixels it covers and their weights (cv2.INTER_AREA).
function areaWeights(from, to, shrinking) {
  const scale = from / to;
  return Array.from({ length: to }, (_, i) => {
    if (!shrinking) {
      const s = Math.floor(i * scale);
      const f = Math.max(0, i + 1 - (s + 1) / scale);
      const w = f - Math.floor(f);
      return s + 1 < from ? [[s, 1 - w], [s + 1, w]] : [[from - 1, 1]];
    }
    const start = i * scale, end = Math.min(start + scale, from), list = [];
    for (let s = Math.floor(start); s < end - 1e-9; s++) {
      list.push([s, (Math.min(s + 1, end) - Math.max(s, start)) / (end - start)]);
    }
    return list;
  });
}

export function resize(img, width, height) {
  const shrinking = img.width >= width && img.height >= height;
  const xs = areaWeights(img.width, width, shrinking);
  const ys = areaWeights(img.height, height, shrinking);
  const half = new Float32Array(width * img.height * 3);
  for (let y = 0; y < img.height; y++) {
    for (let x = 0; x < width; x++) {
      for (const [s, w] of xs[x]) {
        const p = (y * img.width + s) * 3, q = (y * width + x) * 3;
        for (let c = 0; c < 3; c++) half[q + c] += img.data[p + c] * w;
      }
    }
  }
  const out = image(width, height);
  const row = new Float32Array(width * 3);
  for (let y = 0; y < height; y++) {
    row.fill(0);
    for (const [s, w] of ys[y]) {
      for (let i = 0, p = s * width * 3; i < row.length; i++) row[i] += half[p + i] * w;
    }
    for (let i = 0; i < row.length; i++) out.data[y * width * 3 + i] = byte(row[i]);
  }
  return out;
}

function blur(img) {
  const { data, width, height } = img;
  const out = image(width, height);
  const kernel = [1, 2, 1];
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      for (let c = 0; c < 3; c++) {
        let sum = 0;
        for (let j = -1; j <= 1; j++) {
          for (let i = -1; i <= 1; i++) {
            sum += data[(mirror(y + j, height) * width + mirror(x + i, width)) * 3 + c]
              * kernel[i + 1] * kernel[j + 1];
          }
        }
        out.data[(y * width + x) * 3 + c] = (sum + 8) >> 4;
      }
    }
  }
  return out;
}

// sRGB <-> CIE Lab (D65), stored the way OpenCV stores 8-bit Lab
const LINEAR = Float64Array.from({ length: 256 }, (_, i) => {
  const v = i / 255;
  return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
});
const labF = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
const gamma = (v) => (v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055);

function rgbToLab(r, g, b) {
  const R = LINEAR[r], G = LINEAR[g], B = LINEAR[b];
  const y = 0.212671 * R + 0.71516 * G + 0.072169 * B;
  const fx = labF((0.412453 * R + 0.35758 * G + 0.180423 * B) / 0.950456);
  const fy = labF(y);
  const fz = labF((0.019334 * R + 0.119193 * G + 0.950227 * B) / 1.088754);
  const L = y > 0.008856 ? 116 * fy - 16 : 903.3 * y;
  return [byte(L * 2.55), byte(500 * (fx - fy) + 128), byte(200 * (fy - fz) + 128)];
}

function labToRgb(l, a, b) {
  const L = l / 2.55;
  const y = L <= 7.9996248 ? L / 903.3 : ((L + 16) / 116) ** 3;
  const fy = L <= 7.9996248 ? 7.787 * y + 16 / 116 : (L + 16) / 116;
  const back = (f) => (f <= 0.2068966 ? (f - 16 / 116) / 7.787 : f ** 3);
  const x = back(fy + (a - 128) / 500) * 0.950456, z = back(fy - (b - 128) / 200) * 1.088754;
  return [3.240479 * x - 1.53715 * y - 0.498535 * z,
    -0.969256 * x + 1.875991 * y + 0.041556 * z,
    0.055648 * x - 0.204043 * y + 1.057311 * z].map((v) => byte(255 * gamma(clamp(v, 0, 1))));
}

function equalise(plane, clipLimit = 2, grid = 8) {
  const tile = SIZE / grid, area = tile * tile;
  const limit = Math.max(1, Math.floor(clipLimit * area / 256));
  const maps = [];
  for (let ty = 0; ty < grid; ty++) {
    for (let tx = 0; tx < grid; tx++) {
      const hist = new Int32Array(256);
      for (let y = 0; y < tile; y++) {
        for (let x = 0; x < tile; x++) hist[plane[(ty * tile + y) * SIZE + tx * tile + x]]++;
      }
      let extra = 0;
      for (let i = 0; i < 256; i++) {
        if (hist[i] > limit) { extra += hist[i] - limit; hist[i] = limit; }
      }
      const share = Math.floor(extra / 256);
      let left = extra - share * 256;
      for (let i = 0; i < 256; i++) hist[i] += share;
      if (left) {
        const step = Math.max(Math.floor(256 / left), 1);
        for (let i = 0; i < 256 && left > 0; i += step, left--) hist[i]++;
      }
      const map = new Uint8Array(256);
      for (let i = 0, sum = 0; i < 256; i++) { sum += hist[i]; map[i] = byte(sum * 255 / area); }
      maps.push(map);
    }
  }
  const out = new Uint8Array(plane.length);
  for (let y = 0; y < SIZE; y++) {
    const fy = y / tile - 0.5, y0 = Math.floor(fy), wy = fy - y0;
    const top = Math.max(y0, 0) * grid, bottom = Math.min(y0 + 1, grid - 1) * grid;
    for (let x = 0; x < SIZE; x++) {
      const fx = x / tile - 0.5, x0 = Math.floor(fx), wx = fx - x0;
      const l = Math.max(x0, 0), r = Math.min(x0 + 1, grid - 1), v = plane[y * SIZE + x];
      out[y * SIZE + x] = byte(
        (maps[top + l][v] * (1 - wx) + maps[top + r][v] * wx) * (1 - wy)
        + (maps[bottom + l][v] * (1 - wx) + maps[bottom + r][v] * wx) * wy);
    }
  }
  return out;
}

export function preprocess(img) {
  const out = blur(resize(padToSquare(cropToRetina(img)), SIZE, SIZE));
  const n = SIZE * SIZE;
  const light = new Uint8Array(n), a = new Uint8Array(n), b = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    [light[i], a[i], b[i]] = rgbToLab(out.data[3 * i], out.data[3 * i + 1], out.data[3 * i + 2]);
  }
  const even = equalise(light);
  for (let i = 0; i < n; i++) out.data.set(labToRgb(even[i], a[i], b[i]), 3 * i);
  return out;
}

export function checkQuality(img) {
  const notes = [];
  let usable = true;
  if (Math.min(img.width, img.height) < MIN_SIDE) {
    notes.push(`Low resolution (${img.width}x${img.height}). Use at least ${MIN_SIDE}px per side.`);
    usable = false;
  }
  const { data } = resize(cropToRetina(img), SIZE, SIZE);
  const sum = [0, 0, 0];
  let inside = 0;
  for (let p = 0; p < data.length; p += 3) {
    if (Math.max(data[p], data[p + 1], data[p + 2]) > DARK) {
      inside++;
      for (let c = 0; c < 3; c++) sum[c] += data[p + c];
    }
  }
  if (inside / (SIZE * SIZE) < 0.2) {
    return { usable: false, notes: [...notes, "Almost the whole image is black."] };
  }
  const [red, green, blue] = sum.map((s) => s / inside);
  const brightness = (red + green + blue) / 3;
  if (red - blue < 5 && Math.abs(red - green) < 8) {
    notes.push("The colours do not look like a fundus photograph.");
    usable = false;
  }
  if (brightness < 25) notes.push("Very dark image.");
  else if (brightness > 225) notes.push("Overexposed image.");
  if (sharpness(data) < 6) notes.push("Little visible detail: out of focus, or a cloudy lens.");
  return { usable, notes };
}

// Variance of the Laplacian over the central quarter
function sharpness(data) {
  const n = SIZE / 2, grey = new Float64Array(n * n);
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      const p = ((y + n / 2) * SIZE + x + n / 2) * 3;
      grey[y * n + x] = Math.round(0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2]);
    }
  }
  let sum = 0, squares = 0;
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      const v = grey[mirror(y - 1, n) * n + x] + grey[mirror(y + 1, n) * n + x]
        + grey[y * n + mirror(x - 1, n)] + grey[y * n + mirror(x + 1, n)] - 4 * grey[y * n + x];
      sum += v;
      squares += v * v;
    }
  }
  return squares / (n * n) - (sum / (n * n)) ** 2;
}

// cv2.COLORMAP_JET is close to this ramp
const jet = (v) => [3, 2, 1].map((c) => 255 * clamp(1.5 - Math.abs(4 * v - c), 0, 1));

// Blend a small activation map over the image, leaving the black border black
export function overlay(img, cam, camSize, strength = 0.45) {
  const peak = Math.max(...cam);
  const values = cam.map((v) => (peak > 0 ? Math.max(v, 0) / peak : 0));
  const out = image(img.width, img.height);
  const at = (i, n) => {
    const f = clamp((i + 0.5) * camSize / n - 0.5, 0, camSize - 1), i0 = Math.floor(f);
    return [i0, Math.min(i0 + 1, camSize - 1), f - i0];
  };
  for (let y = 0, p = 0; y < img.height; y++) {
    const [y0, y1, wy] = at(y, img.height);
    for (let x = 0; x < img.width; x++, p += 3) {
      if (Math.max(img.data[p], img.data[p + 1], img.data[p + 2]) <= DARK) continue;
      const [x0, x1, wx] = at(x, img.width);
      const v = (values[y0 * camSize + x0] * (1 - wx) + values[y0 * camSize + x1] * wx) * (1 - wy)
        + (values[y1 * camSize + x0] * (1 - wx) + values[y1 * camSize + x1] * wx) * wy;
      const colour = jet(v);
      for (let c = 0; c < 3; c++) {
        out.data[p + c] = byte(img.data[p + c] * (1 - strength) + colour[c] * strength);
      }
    }
  }
  return out;
}
