// makefun-png-squeeze — a lossless PNG compressor for 1280x720 screenshots.
//
// Strategy (original code written for this entry, Node standard library only):
//   * decode the input PNG to RGBA;
//   * choose the smallest exact colour form: a palette (at most 256 colours,
//     tried in three orderings), grey / grey+alpha, RGB / RGBA, with a tRNS
//     key when the image has a single transparent value;
//   * choose each row's PNG filter by a Viterbi search over filter
//     sequences (None/Sub/Up, two-row steps, zlib level-4 cost against
//     the previous 32 KiB of the path's own filtered bytes); the search
//     over sequences beats a per-row greedy choice by a wide margin on
//     alpha images, where one row's filter shapes the next rows'
//     compressibility. Forms are screened first by the minimum-sum /
//     fewest-pairs heuristics weighed by zlib level 1;
//   * compress the filtered data with an optimal-parsing DEFLATE encoder
//     written for this entry (hash-chain LZ77, shortest-path parse with
//     iterated Huffman costs, length-limited Huffman codes, one dynamic
//     block), keeping zlib level 9 whenever it is smaller.
// Deterministic: fixed iteration counts, no clock, no randomness, and it
// only writes inside the output directory.
import { mkdirSync, readdirSync, readFileSync, unlinkSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { constants as zlibConstants, deflateSync, inflateSync } from 'node:zlib';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------------------------------------------------------------------------
// PNG container: CRC-32, Adler-32, chunk assembly, decoding.
// ---------------------------------------------------------------------------

const PNG_SIG = [137, 80, 78, 71, 13, 10, 26, 10];

const CRC_TABLE = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    t[n] = c;
  }
  return t;
})();

function crc32(bytes, start, end) {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

function adler32(bytes) {
  let a = 1;
  let b = 0;
  for (let i = 0; i < bytes.length;) {
    const end = Math.min(bytes.length, i + 5552);
    for (; i < end; i++) {
      a += bytes[i];
      b += a;
    }
    a %= 65521;
    b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

function pngOf(chunks) {
  let size = 8;
  for (const [, data] of chunks) size += 12 + data.length;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  for (let i = 0; i < 8; i++) out[i] = PNG_SIG[i];
  let at = 8;
  for (const [type, data] of chunks) {
    view.setUint32(at, data.length);
    for (let i = 0; i < 4; i++) out[at + 4 + i] = type.charCodeAt(i);
    out.set(data, at + 8);
    view.setUint32(at + 8 + data.length, crc32(out, at + 4, at + 8 + data.length));
    at += 12 + data.length;
  }
  return out;
}

function ihdrOf(width, height, colourType) {
  const d = new Uint8Array(13);
  const v = new DataView(d.buffer);
  v.setUint32(0, width);
  v.setUint32(4, height);
  d[8] = 8;
  d[9] = colourType;
  return d;
}

function paeth(a, b, c) {
  const p = a + b - c;
  const pa = p > a ? p - a : a - p;
  const pb = p > b ? p - b : b - p;
  const pc = p > c ? p - c : c - p;
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

const CHANNELS = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

/** Decode any 8-bit, non-interlaced PNG of colour type 0, 2, 3, 4 or 6 to RGBA. */
function decodePng(bytes) {
  if (bytes.length < 8) return { ok: false, why: 'file too short' };
  for (let i = 0; i < 8; i++) if (bytes[i] !== PNG_SIG[i]) return { ok: false, why: 'bad signature' };
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = 8;
  let header = null;
  let palette = null;
  let trns = null;
  const idat = [];
  let ended = false;
  while (at < bytes.length) {
    if (ended) return { ok: false, why: 'bytes after IEND' };
    if (at + 12 > bytes.length) return { ok: false, why: 'chunk cut short' };
    const len = view.getUint32(at);
    if (len > 0x7fffffff || at + 12 + len > bytes.length) return { ok: false, why: 'chunk overruns file' };
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    if (crc32(bytes, at + 4, at + 8 + len) !== view.getUint32(at + 8 + len)) return { ok: false, why: type + ' CRC' };
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (type === 'IHDR') {
      if (header !== null || len !== 13) return { ok: false, why: 'bad IHDR' };
      const dv = new DataView(data.buffer, data.byteOffset, 13);
      header = {
        width: dv.getUint32(0),
        height: dv.getUint32(4),
        depth: data[8],
        colourType: data[9],
        interlace: data[12],
      };
    } else if (type === 'PLTE') {
      if (palette !== null) return { ok: false, why: 'two PLTE' };
      palette = data;
    } else if (type === 'tRNS') {
      if (trns !== null) return { ok: false, why: 'two tRNS' };
      trns = data;
    } else if (type === 'IDAT') {
      idat.push(data);
    } else if (type === 'IEND') {
      if (len !== 0) return { ok: false, why: 'IEND not empty' };
      ended = true;
    } else {
      return { ok: false, why: 'chunk ' + type };
    }
  }
  if (!ended || header === null || idat.length === 0) return { ok: false, why: 'incomplete PNG' };
  if (header.depth !== 8 || header.interlace !== 0) return { ok: false, why: 'unsupported depth/interlace' };
  const bpp = CHANNELS[header.colourType];
  if (bpp === undefined) return { ok: false, why: 'unsupported colour type' };
  if (header.colourType === 3 && palette === null) return { ok: false, why: 'palette without PLTE' };
  const stride = header.width * bpp;
  const expected = header.height * (stride + 1);
  let raw;
  try {
    raw = inflateSync(idat.length === 1 ? idat[0] : Buffer.concat(idat), { maxOutputLength: expected + 1 });
  } catch (e) {
    return { ok: false, why: 'inflate failed' };
  }
  if (raw.length !== expected) return { ok: false, why: 'inflate size' };
  const samples = new Uint8Array(header.height * stride);
  for (let y = 0; y < header.height; y++) {
    const ft = raw[y * (stride + 1)];
    if (ft > 4) return { ok: false, why: 'bad filter ' + ft };
    const src = y * (stride + 1) + 1;
    const o = y * stride;
    const p = o - stride;
    if (ft === 0) {
      samples.set(raw.subarray(src, src + stride), o);
    } else if (ft === 1) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (i >= bpp ? samples[o + i - bpp] : 0);
    } else if (ft === 2) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (y > 0 ? samples[p + i] : 0);
    } else if (ft === 3) {
      for (let i = 0; i < stride; i++) {
        samples[o + i] = raw[src + i] + (((i >= bpp ? samples[o + i - bpp] : 0) + (y > 0 ? samples[p + i] : 0)) >> 1);
      }
    } else {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[o + i - bpp] : 0;
        const b = y > 0 ? samples[p + i] : 0;
        const c = y > 0 && i >= bpp ? samples[p + i - bpp] : 0;
        samples[o + i] = raw[src + i] + paeth(a, b, c);
      }
    }
  }
  const n = header.width * header.height;
  const rgba = new Uint8Array(n * 4);
  if (header.colourType === 6) {
    rgba.set(samples);
  } else if (header.colourType === 2) {
    const key = trns === null ? -1 : (trns[1] << 16) | (trns[3] << 8) | trns[5];
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      rgba[d] = samples[s];
      rgba[d + 1] = samples[s + 1];
      rgba[d + 2] = samples[s + 2];
      rgba[d + 3] = ((samples[s] << 16) | (samples[s + 1] << 8) | samples[s + 2]) === key ? 0 : 255;
    }
  } else if (header.colourType === 0) {
    const key = trns === null ? -1 : trns[1];
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const g = samples[i];
      rgba[d] = rgba[d + 1] = rgba[d + 2] = g;
      rgba[d + 3] = g === key ? 0 : 255;
    }
  } else if (header.colourType === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) {
      rgba[d] = rgba[d + 1] = rgba[d + 2] = samples[s];
      rgba[d + 3] = samples[s + 1];
    }
  } else {
    const entries = palette.length / 3;
    const lut = new Uint8Array(entries * 4);
    for (let e = 0; e < entries; e++) {
      lut[e * 4] = palette[e * 3];
      lut[e * 4 + 1] = palette[e * 3 + 1];
      lut[e * 4 + 2] = palette[e * 3 + 2];
      lut[e * 4 + 3] = trns !== null && e < trns.length ? trns[e] : 255;
    }
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const e = samples[i];
      if (e >= entries) return { ok: false, why: 'palette index out of range' };
      rgba[d] = lut[e * 4];
      rgba[d + 1] = lut[e * 4 + 1];
      rgba[d + 2] = lut[e * 4 + 2];
      rgba[d + 3] = lut[e * 4 + 3];
    }
  }
  return { ok: true, width: header.width, height: header.height, rgba };
}

// ---------------------------------------------------------------------------
// PNG filters, image analysis, colour forms.
// ---------------------------------------------------------------------------

/** Filter row `cur` (stride samples, bpp bytes a pixel, `prev` the row above or null) by `type` into out. */
function filterRow(type, cur, prev, bpp, out) {
  const n = cur.length;
  if (type === 0) {
    out.set(cur);
  } else if (type === 1) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (i >= bpp ? cur[i - bpp] : 0);
  } else if (type === 2) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (prev === null ? 0 : prev[i]);
  } else if (type === 3) {
    for (let i = 0; i < n; i++) {
      out[i] = cur[i] - (((i >= bpp ? cur[i - bpp] : 0) + (prev === null ? 0 : prev[i])) >> 1);
    }
  } else {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0;
      const b = prev === null ? 0 : prev[i];
      const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
      out[i] = cur[i] - paeth(a, b, c);
    }
  }
}

/** Sum of a filtered row's bytes read as signed values, absolute. */
function signedSum(row) {
  let s = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}

/** How many distinct neighbouring byte pairs a filtered row holds. */
function pairsOf(row, seen, stamp) {
  let n = 0;
  for (let i = 1; i < row.length; i++) {
    const pair = (row[i - 1] << 8) | row[i];
    if (seen[pair] !== stamp) {
      seen[pair] = stamp;
      n++;
    }
  }
  return n;
}

const BRUTE_CONTEXT = 32768;
const BRUTE_LEVEL = 4;

/**
 * Filter `samples` (height rows of width x bpp) by `choice`:
 * 'minsum' (per row the filter with the least signed sum), 'pairs' (per row
 * the filter with the fewest distinct byte pairs), or 'brute' (per row the
 * filter whose zlib level-4 stream against the previous 32 KiB is smallest).
 * Returns the raw scanline data (filter byte + filtered row per row).
 */
function filtered(samples, width, height, bpp, choice) {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  const trial = [];
  for (let t = 0; t < 5; t++) {
    const row = new Uint8Array(stride + 1);
    row[0] = t;
    trial.push(row);
  }
  const seen = new Uint32Array(65536);
  let stamp = 0;
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    let type = 0;
    if (choice === 'minsum' || choice === 'pairs') {
      let best = Infinity;
      for (let t = 0; t < 5; t++) {
        filterRow(t, cur, prev, bpp, trial[t].subarray(1));
        const cost = choice === 'minsum' ? signedSum(trial[t].subarray(1)) : pairsOf(trial[t].subarray(1), seen, ++stamp);
        if (cost < best) {
          best = cost;
          type = t;
        }
      }
      raw.set(trial[type], at);
    } else {
      const before = raw.subarray(Math.max(0, at - BRUTE_CONTEXT), at);
      let best = Infinity;
      for (let t = 0; t < 5; t++) {
        filterRow(t, cur, prev, bpp, trial[t].subarray(1));
        const opts = before.length === 0
          ? { level: BRUTE_LEVEL, memLevel: 9 }
          : { level: BRUTE_LEVEL, memLevel: 9, dictionary: before };
        const cost = deflateSync(trial[t], opts).length;
        if (cost < best) {
          best = cost;
          type = t;
        }
      }
      raw.set(trial[type], at);
    }
  }
  return raw;
}

// Filter states the Viterbi search considers: None, Sub, Up. Avg and Paeth
// are almost never chosen on these screenshots (0-2 rows of 720 for Avg,
// a few dozen for Paeth), and dropping them cuts the search from 25 to 9
// transitions per step.
const VITERBI_STATES = [0, 1, 2];

/**
 * Filter `samples` by a Viterbi search over the filter sequence. The state
 * is the previous row's filter, and a step covers two rows at a time, so a
 * step's cost is the zlib level-4 size of both rows together against the
 * previous 32 KiB of the path's own filtered bytes. Two-row steps share one
 * Huffman table across the pair, which is both cheaper and closer to the
 * real stream cost than costing rows singly. A per-row greedy choice (the
 * old 'brute') is far worse here: on alpha images a filter that looks
 * slightly worse for one row makes the following rows much more
 * compressible, and only the search over sequences finds that.
 * Returns the raw scanline data. Deterministic: fixed states, fixed costs,
 * ties keep the first (lowest) predecessor.
 */
function viterbiFiltered(samples, width, height, bpp) {
  const stride = width * bpp;
  const rowBytes = stride + 1;
  // The three filtered variants of every row.
  const rows = new Array(height);
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const variants = new Array(3);
    for (let s = 0; s < 3; s++) {
      const row = new Uint8Array(rowBytes);
      row[0] = VITERBI_STATES[s];
      filterRow(VITERBI_STATES[s], cur, prev, bpp, row.subarray(1));
      variants[s] = row;
    }
    rows[y] = variants;
  }
  const S = 3;
  // Append `chunk` to a path dictionary, keeping the last 32 KiB.
  const stepDict = (dict, chunk) => {
    const total = dict.length + chunk.length;
    if (total <= BRUTE_CONTEXT) {
      const out = new Uint8Array(total);
      out.set(dict);
      out.set(chunk, dict.length);
      return out;
    }
    const out = new Uint8Array(BRUTE_CONTEXT);
    const start = total - BRUTE_CONTEXT;
    if (start < dict.length) {
      out.set(dict.subarray(start));
      out.set(chunk, dict.length - start);
    } else {
      out.set(chunk.subarray(start - dict.length));
    }
    return out;
  };
  // dp[s] = { cost, dict } for the path ending in filter state s.
  // layers[k][s] = { prev, f0, f1 } (state indices) for backtracking; the
  // first entry is null (row 0 is scored alone, with no choice step).
  const layers = [null];
  let dp = [];
  for (let s = 0; s < S; s++) {
    dp.push({
      cost: deflateSync(rows[0][s], { level: BRUTE_LEVEL, memLevel: 9 }).length,
      dict: rows[0][s],
    });
  }
  let y = 1;
  while (y + 1 < height) {
    // The nine two-row chunks for this step, shared by all predecessors.
    const chunks = new Array(S * S);
    for (let s0 = 0; s0 < S; s0++) {
      for (let s1 = 0; s1 < S; s1++) {
        const chunk = new Uint8Array(2 * rowBytes);
        chunk.set(rows[y][s0], 0);
        chunk.set(rows[y + 1][s1], rowBytes);
        chunks[s0 * S + s1] = chunk;
      }
    }
    const layer = new Array(S);
    const ndp = [];
    for (let s1 = 0; s1 < S; s1++) {
      let bestCost = Infinity;
      let bestPrev = -1;
      let bestF0 = -1;
      for (let g = 0; g < S; g++) {
        const prev = dp[g];
        for (let s0 = 0; s0 < S; s0++) {
          const c = prev.cost + deflateSync(chunks[s0 * S + s1], { level: BRUTE_LEVEL, memLevel: 9, dictionary: prev.dict }).length;
          if (c < bestCost) {
            bestCost = c;
            bestPrev = g;
            bestF0 = s0;
          }
        }
      }
      layer[s1] = { prev: bestPrev, f0: bestF0, f1: s1 };
      ndp.push({ cost: bestCost, dict: stepDict(dp[bestPrev].dict, chunks[bestF0 * S + s1]) });
    }
    layers.push(layer);
    dp = ndp;
    y += 2;
  }
  if (y < height) {
    // One leftover row (odd height).
    const layer = new Array(S);
    const ndp = [];
    for (let s = 0; s < S; s++) {
      let bestCost = Infinity;
      let bestPrev = -1;
      for (let g = 0; g < S; g++) {
        const prev = dp[g];
        const c = prev.cost + deflateSync(rows[y][s], { level: BRUTE_LEVEL, memLevel: 9, dictionary: prev.dict }).length;
        if (c < bestCost) {
          bestCost = c;
          bestPrev = g;
        }
      }
      layer[s] = { prev: bestPrev, f0: -1, f1: s };
      ndp.push({ cost: bestCost, dict: stepDict(dp[bestPrev].dict, rows[y][s]) });
    }
    layers.push(layer);
    dp = ndp;
    y += 1;
  }
  // Backtrack the winning filter sequence (state indices, one per row).
  let bestState = 0;
  for (let s = 1; s < S; s++) if (dp[s].cost < dp[bestState].cost) bestState = s;
  const filters = new Uint8Array(height);
  let state = bestState;
  let yy = height;
  for (let li = layers.length - 1; li >= 1; li--) {
    const step = layers[li][state];
    if (step.f0 === -1) {
      filters[yy - 1] = step.f1;
      yy -= 1;
    } else {
      filters[yy - 1] = step.f1;
      filters[yy - 2] = step.f0;
      yy -= 2;
    }
    state = step.prev;
  }
  filters[0] = state;
  const raw = new Uint8Array(height * rowBytes);
  for (let r = 0; r < height; r++) raw.set(rows[r][filters[r]], r * rowBytes);
  return raw;
}

/**
 * What the image holds: whether every pixel is opaque, whether every pixel
 * is grey, and its colours (at most 256) with counts, or null when more.
 */
function analyse(rgba) {
  const n = rgba.length >>> 2;
  let opaque = true;
  let grey = true;
  const counts = new Map();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const key = rgba[d] * 16777216 + rgba[d + 1] * 65536 + rgba[d + 2] * 256 + rgba[d + 3];
      const k = counts.get(key);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(key, 1);
      } else {
        counts.set(key, k + 1);
      }
    }
  }
  if (many) return { opaque, grey, colours: null };
  const colours = [];
  for (const [key, count] of counts) {
    colours.push({
      r: Math.floor(key / 16777216),
      g: Math.floor(key / 65536) % 256,
      b: Math.floor(key / 256) % 256,
      a: key % 256,
      count,
    });
  }
  return { opaque, grey, colours };
}

/**
 * The one fully transparent value (grey sample or RGB triple) the image may
 * key by tRNS instead of an alpha channel, or null when there is none.
 */
function transparentKey(rgba, grey) {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}

/** Palette entries in the order a trial writes them: transparent first, then by `order`. */
function paletteOrder(colours, order) {
  const lum = (c) => 299 * c.r + 587 * c.g + 114 * c.b;
  if (order === 'nearest') {
    // Greedy nearest-neighbour walk through colour space, starting from the
    // most frequent colour: neighbours in the palette get similar colours,
    // so the Sub filter on indices stays small.
    const rest = [...colours].sort((x, y) => y.count - x.count || x.r - y.r || x.g - y.g || x.b - y.b);
    const used = new Uint8Array(rest.length);
    const out = [];
    let cur = 0;
    used[0] = 1;
    out.push(rest[0]);
    for (let k = 1; k < rest.length; k++) {
      let best = -1;
      let bestD = Infinity;
      const a = rest[cur];
      for (let j = 0; j < rest.length; j++) {
        if (used[j]) continue;
        const c = rest[j];
        const dr = a.r - c.r;
        const dg = a.g - c.g;
        const db = a.b - c.b;
        const dd = 299 * dr * dr + 587 * dg * dg + 114 * db * db + (a.a - c.a) * (a.a - c.a) * 4;
        if (dd < bestD) {
          bestD = dd;
          best = j;
        }
      }
      used[best] = 1;
      out.push(rest[best]);
      cur = best;
    }
    // Transparent entries first (tRNS is short), keeping the walk order
    // inside each alpha group.
    const tr = out.filter((c) => c.a !== 255).sort((x, y) => x.a - y.a);
    const op = out.filter((c) => c.a === 255);
    return tr.concat(op);
  }
  return [...colours].sort((x, y) => {
    const ta = x.a === 255 ? 1 : 0;
    const tb = y.a === 255 ? 1 : 0;
    if (ta !== tb) return ta - tb;
    if (ta === 0 && x.a !== y.a) return x.a - y.a;
    if (order === 'luminance') return lum(x) - lum(y) || x.r - y.r || x.g - y.g || x.b - y.b;
    return y.count - x.count || x.r - y.r || x.g - y.g || x.b - y.b;
  });
}

/** The palette form: { plte, trns, indices } for one ordering. */
function paletteForm(rgba, colours, order) {
  const entries = paletteOrder(colours, order);
  const index = new Map();
  entries.forEach((c, i) => index.set(c.r * 16777216 + c.g * 65536 + c.b * 256 + c.a, i));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.r;
    plte[i * 3 + 1] = c.g;
    plte[i * 3 + 2] = c.b;
    if (c.a !== 255) transparent = i + 1;
  });
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.a);
  const n = rgba.length >>> 2;
  const indices = new Uint8Array(n);
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    indices[i] = index.get(rgba[d] * 16777216 + rgba[d + 1] * 65536 + rgba[d + 2] * 256 + rgba[d + 3]);
  }
  return { plte, trns, indices };
}

/** The image's samples in colour type `ct` (0, 2, 4 or 6) from its RGBA. */
function samplesOf(rgba, ct) {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 3];
    } else {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 1];
      out[s + 2] = rgba[d + 2];
    }
  }
  return out;
}

/** The bytes a form's PLTE and tRNS chunks add to its file. */
function chunkBytes(form) {
  return (form.plte === null ? 0 : 12 + form.plte.length) + (form.trns === null ? 0 : 12 + form.trns.length);
}

/** The forms the image can be written in exactly. */
function formsOf(rgba) {
  const { opaque, grey, colours } = analyse(rgba);
  const forms = [];
  if (colours !== null) {
    for (const order of ['count', 'luminance', 'nearest']) {
      const p = paletteForm(rgba, colours, order);
      forms.push({ colourType: 3, bpp: 1, samples: p.indices, plte: p.plte, trns: p.trns });
    }
    if (!grey) return forms;
  }
  const key = opaque ? null : transparentKey(rgba, grey);
  let ct;
  let trns = null;
  if (grey) {
    ct = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  const bpp = { 0: 1, 2: 3, 4: 2, 6: 4 }[ct];
  forms.push({ colourType: ct, bpp, samples: samplesOf(rgba, ct), plte: null, trns });
  return forms;
}

// ---------------------------------------------------------------------------
// DEFLATE: optimal parsing (hash-chain LZ77 + shortest-path parse).
// ---------------------------------------------------------------------------

const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

// Length symbol and extra bits for a match length 0..258.
const LEN_SYM = new Uint16Array(259);
const LEN_EXT = new Uint8Array(259);
for (let s = 0; s < 29; s++) {
  const next = s === 28 ? 259 : LEN_BASE[s + 1];
  for (let l = LEN_BASE[s]; l < next; l++) {
    LEN_SYM[l] = 257 + s;
    LEN_EXT[l] = LEN_EXTRA[s];
  }
}
// Distance symbol and extra bits for a distance 1..32768.
const DIST_SYM = new Uint8Array(32769);
const DIST_EXT = new Uint8Array(32769);
for (let s = 0; s < 30; s++) {
  const next = s === 29 ? 32769 : DIST_BASE[s + 1];
  for (let d = DIST_BASE[s]; d < next; d++) {
    DIST_SYM[d] = s;
    DIST_EXT[d] = DIST_EXTRA[s];
  }
}
// Longest length per length symbol (the one candidate per symbol the parse tries).
const CAND_LEN = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];

// DEFLATE's fixed Huffman code lengths (the parse's first cost model).
const FIXED_LITLEN = new Uint8Array(288);
for (let i = 0; i < 144; i++) FIXED_LITLEN[i] = 8;
for (let i = 144; i < 256; i++) FIXED_LITLEN[i] = 9;
for (let i = 256; i < 280; i++) FIXED_LITLEN[i] = 7;
for (let i = 280; i < 288; i++) FIXED_LITLEN[i] = 8;
const FIXED_DIST = new Uint8Array(30).fill(5);

/**
 * Optimal code lengths (at most `maxBits`) for `freq` counts: a Huffman tree
 * from a binary heap, then zlib's overflow redistribution when a length runs
 * over the limit, then the lengths handed to the most frequent symbols.
 */
/**
 * Lengths forming a complete prefix code (Kraft sum exactly 1, every
 * length at most maxBits), built by splitting codes: start with one code
 * at length 0 and repeatedly split the longest code, handing the new code
 * to the next most frequent symbol. Splitting preserves the Kraft sum,
 * and always splitting a longest code keeps the tree balanced, so the
 * longest length stays at most ceil(log2(n)) <= maxBits for our alphabets.
 * Used only when the Huffman tree overflows the cap and the repair below
 * cannot reach Kraft 1 exactly; it is valid by construction, though not
 * as tight as the Huffman code.
 */
function completeLengths(freq, maxBits) {
  const n = freq.length;
  const lengths = new Uint8Array(n);
  const syms = [];
  for (let i = 0; i < n; i++) if (freq[i] > 0) syms.push(i);
  if (syms.length === 0) return lengths;
  if (syms.length === 1) {
    lengths[syms[0]] = 1;
    return lengths;
  }
  syms.sort((a, b) => freq[b] - freq[a] || a - b);
  // Active codes: { sym, len, order }. Split the shallowest code each time
  // (ties: the least frequent one), handing the new code to the next most
  // frequent symbol. Splitting preserves the Kraft sum, and always
  // splitting a shallowest code keeps the tree balanced, so the longest
  // length stays near ceil(log2(n)) <= maxBits for our alphabets.
  const orderOf = new Map(syms.map((s, i) => [s, i]));
  const codes = [{ sym: syms[0], len: 0, order: 0 }];
  for (let i = 1; i < syms.length; i++) {
    let bi = 0;
    for (let k = 1; k < codes.length; k++) {
      if (codes[k].len < codes[bi].len || (codes[k].len === codes[bi].len && codes[k].order > codes[bi].order)) bi = k;
    }
    const split = codes[bi];
    codes[bi] = { sym: split.sym, len: split.len + 1, order: split.order };
    codes.push({ sym: syms[i], len: split.len + 1, order: i });
  }
  for (const c of codes) lengths[c.sym] = Math.max(1, c.len);
  return lengths;
}

function huffmanLengths(freq, maxBits) {
  const n = freq.length;
  const lengths = new Uint8Array(n);
  const syms = [];
  for (let i = 0; i < n; i++) if (freq[i] > 0) syms.push(i);
  if (syms.length === 0) return lengths;
  if (syms.length === 1) {
    lengths[syms[0]] = 1;
    return lengths;
  }
  // Binary heap of tree nodes: leaves are symbols 0..n-1, internal nodes n...
  // Arrays are indexed by node id throughout.
  const left = new Array(n).fill(-1);
  const right = new Array(n).fill(-1);
  const weight = new Array(n);
  for (let i = 0; i < n; i++) weight[i] = freq[i];
  // Heap holds node ids ordered by weight (ties: lower id first, deterministic).
  const heap = syms.slice();
  const less = (a, b) => weight[a] < weight[b] || (weight[a] === weight[b] && a < b);
  for (let i = (heap.length >> 1) - 1; i >= 0; i--) {
    let k = i;
    for (;;) {
      const l = k * 2 + 1;
      const r = l + 1;
      let m = k;
      if (l < heap.length && less(heap[l], heap[m])) m = l;
      if (r < heap.length && less(heap[r], heap[m])) m = r;
      if (m === k) break;
      const t = heap[k];
      heap[k] = heap[m];
      heap[m] = t;
      k = m;
    }
  }
  const pop = () => {
    const top = heap[0];
    const last = heap.pop();
    if (heap.length > 0) {
      heap[0] = last;
      let k = 0;
      for (;;) {
        const l = k * 2 + 1;
        const r = l + 1;
        let m = k;
        if (l < heap.length && less(heap[l], heap[m])) m = l;
        if (r < heap.length && less(heap[r], heap[m])) m = r;
        if (m === k) break;
        const t = heap[k];
        heap[k] = heap[m];
        heap[m] = t;
        k = m;
      }
    }
    return top;
  };
  const push = (node) => {
    heap.push(node);
    let k = heap.length - 1;
    while (k > 0) {
      const p = (k - 1) >> 1;
      if (!less(heap[k], heap[p])) break;
      const t = heap[k];
      heap[k] = heap[p];
      heap[p] = t;
      k = p;
    }
  };
  let next = n;
  while (heap.length > 1) {
    const a = pop();
    const b = pop();
    left.push(a);
    right.push(b);
    weight.push(weight[a] + weight[b]);
    push(next++);
  }
  const root = heap[0];
  const depth = new Int32Array(weight.length);
  const stack = [root];
  depth[root] = 0;
  while (stack.length > 0) {
    const node = stack.pop();
    const d = depth[node] + 1;
    if (left[node] !== -1) {
      depth[left[node]] = d;
      depth[right[node]] = d;
      stack.push(left[node]);
      stack.push(right[node]);
    }
  }
  // Count lengths, clamping any depth past the cap into maxBits. Clamping
  // can leave the code over-subscribed (Kraft sum > 1), so repair it:
  // while the Kraft sum exceeds 1, lengthen one code at the deepest
  // available depth below the cap. Lengthening a code at depth d reduces
  // the Kraft sum by 2^-(d+1); doing it at the deepest depth reduces it
  // by the smallest unit, so the sum lands exactly on 1. (The old repair
  // assumed every overflowed code sat one level past the cap, which
  // under-corrects when some sat deeper and emits an invalid code.)
  const blCount = new Uint32Array(maxBits + 1);
  for (const s of syms) {
    const d = depth[s];
    blCount[d > maxBits ? maxBits : d]++;
  }
  // Kraft sum in exact integer units of 2^-maxBits.
  let kraft = 0;
  for (let d = 1; d <= maxBits; d++) kraft += blCount[d] * (1 << (maxBits - d));
  const target = 1 << maxBits;
  let guard = 0;
  while (kraft > target && guard++ < 100000) {
    const excess = kraft - target;
    // Deepest depth below the cap holding a code, whose step does not overshoot.
    let d = maxBits - 1;
    while (d > 0 && (blCount[d] === 0 || (1 << (maxBits - d - 1)) > excess)) d--;
    if (d <= 0) break;
    blCount[d]--;
    blCount[d + 1]++;
    kraft -= 1 << (maxBits - d - 1);
  }
  if (kraft !== target) {
    // The clamped lengths cannot be repaired by lengthening alone (the
    // excess is smaller than any available step); use a code that is
    // complete by construction instead of emitting an invalid one.
    return completeLengths(freq, maxBits);
  }
  // Hand the lengths to the symbols, shortest to the most frequent.
  const order = syms.slice().sort((a, b) => freq[b] - freq[a] || a - b);
  let at = 0;
  for (let bits = 1; bits <= maxBits; bits++) {
    for (let k = 0; k < blCount[bits] && at < order.length; k++) lengths[order[at++]] = bits;
  }
  return lengths;
}

/** Canonical Huffman codes for `lengths` (symbol -> code, MSB-first value). */
function canonicalCodes(lengths) {
  let maxLen = 0;
  for (const l of lengths) if (l > maxLen) maxLen = l;
  const blCount = new Uint32Array(maxLen + 1);
  for (const l of lengths) if (l) blCount[l]++;
  const nextCode = new Uint32Array(maxLen + 1);
  let code = 0;
  for (let b = 1; b <= maxLen; b++) {
    code = (code + blCount[b - 1]) << 1;
    nextCode[b] = code;
  }
  const codes = new Uint32Array(lengths.length);
  for (let s = 0; s < lengths.length; s++) {
    const l = lengths[s];
    if (l) codes[s] = nextCode[l]++;
  }
  return codes;
}

/** Reverse the low `len` bits of `code` (DEFLATE writes Huffman codes MSB-first). */
function reverseBits(code, len) {
  let r = 0;
  for (let i = 0; i < len; i++) {
    r = (r << 1) | ((code >> i) & 1);
  }
  return r;
}

/** A growable LSB-first bit writer. */
function bitWriter(capacity) {
  let buf = new Uint8Array(Math.max(64, capacity));
  let pos = 0;
  let acc = 0;
  let nbits = 0;
  return {
    write(value, len) {
      acc |= (value << nbits) >>> 0;
      nbits += len;
      while (nbits >= 8) {
        if (pos >= buf.length) {
          const grown = new Uint8Array(buf.length * 2);
          grown.set(buf);
          buf = grown;
        }
        buf[pos++] = acc & 0xff;
        acc >>>= 8;
        nbits -= 8;
      }
    },
    bytes() {
      if (nbits > 0) {
        if (pos >= buf.length) {
          const grown = new Uint8Array(buf.length + 1);
          grown.set(buf);
          buf = grown;
        }
        buf[pos++] = acc & 0xff;
        acc = 0;
        nbits = 0;
      }
      return buf.subarray(0, pos);
    },
  };
}

// ---------------------------------------------------------------------------
// LZ77 match finding (hash chains) and the shortest-path parse.
// ---------------------------------------------------------------------------

/** Length of the match between data[a..] and data[b..], at most `max`. */
function extLen(data, a, b, max) {
  let l = 0;
  const lim = max - 4;
  while (l <= lim) {
    const x = data[a + l] | (data[a + l + 1] << 8) | (data[a + l + 2] << 16) | (data[a + l + 3] << 24);
    const y = data[b + l] | (data[b + l + 1] << 8) | (data[b + l + 2] << 16) | (data[b + l + 3] << 24);
    if (x !== y) break;
    l += 4;
  }
  while (l < max && data[a + l] === data[b + l]) l++;
  return l;
}

/**
 * For every position of `data`, the longest match (length 0..258, 0 when none)
 * and its distance. Hash chains over 3-byte sequences, window 32768.
 */
function findMatches(data) {
  const n = data.length;
  const mLen = new Uint16Array(n);
  const mDist = new Uint16Array(n);
  if (n < 4) return { mLen, mDist };
  const HASH_BITS = 15;
  const HASH_SIZE = 1 << HASH_BITS;
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(n).fill(-1);
  for (let i = 0; i <= n - 3; i++) {
    const h = (((data[i] << 10) ^ (data[i + 1] << 5) ^ data[i + 2]) & (HASH_SIZE - 1)) >>> 0;
    let bestLen = 0;
    let bestDist = 0;
    let cand = head[h];
    let chain = 128;
    while (cand !== -1 && chain-- > 0) {
      const dist = i - cand;
      if (dist > 32768) break;
      if (data[cand] === data[i] && data[cand + 1] === data[i + 1] && data[cand + 2] === data[i + 2]) {
        const maxLen = Math.min(258, n - i);
        const l = 3 + extLen(data, cand + 3, i + 3, maxLen - 3);
        if (l > bestLen) {
          bestLen = l;
          bestDist = dist;
          if (l >= 258) break;
          if (l >= 32) chain = Math.min(chain, 16);
        }
      }
      cand = prev[cand];
    }
    if (bestLen >= 3) {
      mLen[i] = bestLen;
      mDist[i] = bestDist;
    }
    prev[i] = head[h];
    head[h] = i;
  }
  return { mLen, mDist };
}

/**
 * Shortest-path parse of `data` under the given symbol costs (bits): literal
 * costs by byte, length-symbol costs, and the full distance cost per distance.
 * Returns the ops as one Int32Array: an op < 256 is a literal byte, an op
 * >= (1<<25) is a match ((dist << 9) | len), starting at `opStart`.
 * Long matches (>= 32) are taken greedily and their interior positions are
 * skipped, which is where flat screenshot regions pay for the parse.
 */
function optimalParse(data, mLen, mDist, litCost, lenCost, distCostTotal) {
  const n = data.length;
  const INF = 0x3f3f3f3f;
  const cost = new Int32Array(n + 1).fill(INF);
  const choice = new Int32Array(n + 1);
  cost[0] = 0;
  for (let i = 0; i < n; i++) {
    const ci = cost[i];
    if (ci === INF) continue;
    const lc = ci + litCost[data[i]];
    if (lc < cost[i + 1]) {
      cost[i + 1] = lc;
      choice[i + 1] = 0;
    }
    const ml = mLen[i];
    if (ml >= 3) {
      const dist = mDist[i];
      const dc = distCostTotal[dist];
      if (ml >= 32) {
        const L = ml > 258 ? 258 : ml;
        const c = ci + lenCost[LEN_SYM[L]] + LEN_EXT[L] + dc;
        if (c < cost[i + L]) {
          cost[i + L] = c;
          choice[i + L] = (dist << 9) | L;
        }
        // Also relax the shorter per-symbol candidates before jumping.
        for (let s = 0; s < 29; s++) {
          if (LEN_BASE[s] > ml) break;
          const candL = ml < CAND_LEN[s] ? ml : CAND_LEN[s];
          if (candL === L) continue;
          const cc = ci + lenCost[257 + s] + LEN_EXT[candL] + dc;
          if (cc < cost[i + candL]) {
            cost[i + candL] = cc;
            choice[i + candL] = (dist << 9) | candL;
          }
        }
        i += L - 1;
      } else {
        for (let s = 0; s < 29; s++) {
          if (LEN_BASE[s] > ml) break;
          const candL = ml < CAND_LEN[s] ? ml : CAND_LEN[s];
          const c = ci + lenCost[257 + s] + LEN_EXT[candL] + dc;
          if (c < cost[i + candL]) {
            cost[i + candL] = c;
            choice[i + candL] = (dist << 9) | candL;
          }
        }
      }
    }
  }
  // Walk the backpointers from the end, filling the ops from the back.
  const ops = new Int32Array(n + 1);
  let at = n + 1;
  let j = n;
  while (j > 0) {
    const c = choice[j];
    if (c === 0) {
      ops[--at] = data[j - 1];
      j--;
    } else {
      const len = c & 511;
      const dist = c >> 9;
      ops[--at] = (1 << 25) | (dist << 9) | len;
      j -= len;
    }
  }
  return { ops, opStart: at };
}

// ---------------------------------------------------------------------------
// DEFLATE emission: one dynamic-Huffman block, zlib wrapper.
// ---------------------------------------------------------------------------

const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

/**
 * Emit the ops as one dynamic-Huffman DEFLATE block (no zlib wrapper).
 * ops: the Int32Array from optimalParse; opStart: first op index.
 */
function emitBlock(ops, opStart, litLen, distLen) {
  const litCode = canonicalCodes(litLen);
  const distCode = canonicalCodes(distLen);
  const litRev = new Uint32Array(288);
  for (let s = 0; s < 288; s++) if (litLen[s]) litRev[s] = reverseBits(litCode[s], litLen[s]);
  const distRev = new Uint32Array(30);
  for (let s = 0; s < 30; s++) if (distLen[s]) distRev[s] = reverseBits(distCode[s], distLen[s]);

  let hlit = 288;
  while (hlit > 257 && litLen[hlit - 1] === 0) hlit--;
  let hdist = 30;
  while (hdist > 1 && distLen[hdist - 1] === 0) hdist--;

  // Run-length encode the lit+dist code lengths into code-length symbols.
  const seq = [];
  for (let i = 0; i < hlit; i++) seq.push(litLen[i]);
  for (let i = 0; i < hdist; i++) seq.push(distLen[i]);
  const clSyms = [];
  const clExtra = [];
  let i = 0;
  while (i < seq.length) {
    const v = seq[i];
    let run = 1;
    while (i + run < seq.length && seq[i + run] === v) run++;
    if (v === 0) {
      let left = run;
      while (left >= 3) {
        if (left >= 11) {
          const take = left > 138 ? 138 : left;
          clSyms.push(18);
          clExtra.push(take - 11);
          left -= take;
        } else {
          const take = left > 10 ? 10 : left;
          clSyms.push(17);
          clExtra.push(take - 3);
          left -= take;
        }
      }
      for (let k = 0; k < left; k++) {
        clSyms.push(0);
        clExtra.push(0);
      }
    } else {
      clSyms.push(v);
      clExtra.push(0);
      let extra = run - 1;
      while (extra >= 3) {
        const take = extra > 6 ? 6 : extra;
        clSyms.push(16);
        clExtra.push(take - 3);
        extra -= take;
      }
      for (let k = 0; k < extra; k++) {
        clSyms.push(v);
        clExtra.push(0);
      }
    }
    i += run;
  }
  const clFreq = new Uint32Array(19);
  for (const s of clSyms) clFreq[s]++;
  const clLen = huffmanLengths(clFreq, 7);
  const clCode = canonicalCodes(clLen);
  const clRev = new Uint32Array(19);
  for (let s = 0; s < 19; s++) if (clLen[s]) clRev[s] = reverseBits(clCode[s], clLen[s]);
  let hclen = 4;
  for (let k = 0; k < 19; k++) if (clLen[CL_ORDER[k]] > 0) hclen = k + 1;
  if (hclen < 4) hclen = 4;

  const bw = bitWriter(ops.length + 1024);
  bw.write(1, 1); // BFINAL
  bw.write(2, 2); // BTYPE = 10 (dynamic Huffman)
  bw.write(hlit - 257, 5);
  bw.write(hdist - 1, 5);
  bw.write(hclen - 4, 4);
  for (let k = 0; k < hclen; k++) bw.write(clLen[CL_ORDER[k]], 3);
  for (let k = 0; k < clSyms.length; k++) {
    const s = clSyms[k];
    bw.write(clRev[s], clLen[s]);
    if (s === 16) bw.write(clExtra[k], 2);
    else if (s === 17) bw.write(clExtra[k], 3);
    else if (s === 18) bw.write(clExtra[k], 7);
  }
  for (let k = opStart; k < ops.length; k++) {
    const op = ops[k];
    if (op < 256) {
      bw.write(litRev[op], litLen[op]);
    } else {
      const len = op & 511;
      const dist = (op >> 9) & 0xffff;
      const ls = LEN_SYM[len];
      bw.write(litRev[ls], litLen[ls]);
      if (LEN_EXT[len]) bw.write(len - LEN_BASE[ls - 257], LEN_EXT[len]);
      const ds = DIST_SYM[dist];
      bw.write(distRev[ds], distLen[ds]);
      if (DIST_EXT[dist]) bw.write(dist - DIST_BASE[ds], DIST_EXT[dist]);
    }
  }
  bw.write(litRev[256], litLen[256]); // end of block
  return bw.bytes();
}

/**
 * Compress `data` (already filtered scanlines) with the optimal parser,
 * iterated over three cost models, and keep the smallest of that and zlib
 * level 9. Returns a whole zlib stream.
 */
function deflateBest(data) {
  const { mLen, mDist } = findMatches(data);
  let litCost = FIXED_LITLEN;
  let distCost = FIXED_DIST;
  let best = null;
  for (let iter = 0; iter < 2; iter++) {
    const distCostTotal = new Uint16Array(32769);
    for (let d = 1; d <= 32768; d++) distCostTotal[d] = distCost[DIST_SYM[d]] + DIST_EXT[d];
    const { ops, opStart } = optimalParse(data, mLen, mDist, litCost, litCost, distCostTotal);
    const litFreq = new Uint32Array(288);
    const distFreq = new Uint32Array(30);
    for (let k = opStart; k < ops.length; k++) {
      const op = ops[k];
      if (op < 256) litFreq[op]++;
      else {
        litFreq[LEN_SYM[op & 511]]++;
        distFreq[DIST_SYM[(op >> 9) & 0xffff]]++;
      }
    }
    litFreq[256] = 1;
    const litLen = huffmanLengths(litFreq, 15);
    const distLen = huffmanLengths(distFreq, 15);
    // With no matches at all the distance alphabet is empty; a dynamic
    // block still needs one distance code, so give the (unused) first
    // symbol a length of 1 instead of declaring zero codes.
    if (distFreq.every((f) => f === 0)) distLen[0] = 1;
    const block = emitBlock(ops, opStart, litLen, distLen);
    if (best === null || block.length < best.length) best = block;
    litCost = litLen;
    distCost = distLen;
  }
  const zlib9 = deflateSync(data, { level: 9 });
  if (zlib9.length < best.length + 6) {
    // zlib's stream already carries its header and Adler trailer.
    return new Uint8Array(zlib9.buffer, zlib9.byteOffset, zlib9.length);
  }
  const out = new Uint8Array(2 + best.length + 4);
  out[0] = 0x78;
  out[1] = 0x9c;
  out.set(best, 2);
  new DataView(out.buffer).setUint32(2 + best.length, adler32(data));
  // Safety net: the optimal encoder must round-trip exactly. If its block
  // is ever invalid (e.g. a Huffman code the strict checker rejects), fall
  // back to zlib level 9 rather than emitting a broken stream.
  try {
    const dec = inflateSync(out);
    if (dec.length === data.length && dec.every((v, i) => v === data[i])) return out;
  } catch (e) {
    // Fall through to the zlib stream below.
  }
  return new Uint8Array(zlib9.buffer, zlib9.byteOffset, zlib9.length);
}

// ---------------------------------------------------------------------------
// Screening, PNG assembly, main driver.
// ---------------------------------------------------------------------------

const SCREEN = { level: 1, memLevel: 8, strategy: zlibConstants.Z_DEFAULT_STRATEGY };

/** The PNG of an image of `form` whose IDAT holds the zlib stream `idat`. */
function pngOfForm(width, height, form, idat) {
  const chunks = [['IHDR', ihdrOf(width, height, form.colourType)]];
  if (form.plte !== null) chunks.push(['PLTE', form.plte]);
  if (form.trns !== null) chunks.push(['tRNS', form.trns]);
  chunks.push(['IDAT', idat]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}

/**
 * Compress one RGBA image to its smallest exact PNG: screen the colour forms
 * and filter choices by zlib, then encode the winner with the optimal parser.
 */
function compressImage(rgba, width, height) {
  const forms = formsOf(rgba);
  // Screen every form with its minsum filters (and pairs for channel forms),
  // weighed by zlib level 1 plus the form's chunk overhead.
  let best = null;
  for (const form of forms) {
    const choices = form.colourType === 3 ? ['minsum'] : ['minsum', 'pairs'];
    for (const choice of choices) {
      const data = filtered(form.samples, width, height, form.bpp, choice);
      const bytes = deflateSync(data, SCREEN).length + chunkBytes(form);
      if (best === null || bytes < best.bytes) best = { form, choice, data, bytes };
    }
  }
  // Filter the winning form two ways and keep the smaller by zlib level 9:
  // the Viterbi search wins big on alpha/rich images, but its level-4 cost
  // model does not always predict the final size (it loses to the per-row
  // greedy choice on some grey/rich images), so both are tried.
  const bruteData = filtered(best.form.samples, width, height, best.form.bpp, 'brute');
  const dpData = viterbiFiltered(best.form.samples, width, height, best.form.bpp);
  const bruteL9 = deflateSync(bruteData, { level: 9 }).length;
  const dpL9 = deflateSync(dpData, { level: 9 }).length;
  const data = dpL9 < bruteL9 ? dpData : bruteData;
  const idat = deflateBest(data);
  return pngOfForm(width, height, best.form, idat);
}

mkdirSync(OUTPUT_DIR, { recursive: true });
for (const id of readdirSync(INPUT_DIR).sort()) {
  const bytes = new Uint8Array(readFileSync(join(INPUT_DIR, id, 'image.png')));
  const image = decodePng(bytes);
  if (!image.ok) throw new Error(id + '/image.png: ' + image.why);
  const dir = join(OUTPUT_DIR, id);
  mkdirSync(dir, { recursive: true });
  // Clear the directory's own files (never the directory itself) first.
  for (const name of readdirSync(dir)) {
    try {
      unlinkSync(join(dir, name));
    } catch (e) {
      // A stray subdirectory or a locked file is left alone; image.png is overwritten below.
    }
  }
  writeFileSync(join(dir, 'image.png'), compressImage(image.rgba, image.width, image.height));
}
