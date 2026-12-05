/* ==========================================================================
   digitize.js — يقرا صورة ECG (سكرين شوت أو صورة بالموبايل) ويطلع منها إشارة

   الخطوات:
   1. الصورة تتقري رمادي، ولو الخلفية غامقة (شاشة) بتتعكس.
   2. منطقة الرسم بتتحدد تلقائي (أو المستخدم بيقتطعها).
   3. شبكة ورق الـ ECG بتتقرا بالـ autocorrelation ونطلع منها بيكسل/مم،
      وبالتالي 25 مم/ث و10 مم/مللي فولت. لو مش واضحة بنقول كده.
   4. لكل عمود بناخد أغمق مقطع (التراس)، بننضفه وننعّمُه.
   5. الإشارة بتتحول لـ 360 عينة/ثانية (نفس معدل النموذج).
   6. بنلاقي R peaks، وبنبني لكل نبضة نفس نافذة الـ 365 قيمة اللي النموذج بياخدها.

   الملف بيشتغل في المتصفح وفي Node (للتحقق).
   ========================================================================== */

(function (root) {
  "use strict";

  var MODEL_FS = 360;
  var WINDOW_SAMPLES = 360; // 360 عينة + 5 قيم توقيت = 365
  var PAPER_SPEED_MM_S = 25;
  var PAPER_GAIN_MM_MV = 10;

  // ---------- helpers ----------

  function mean(a) {
    var s = 0;
    for (var i = 0; i < a.length; i++) s += a[i];
    return a.length ? s / a.length : 0;
  }

  function median(a) {
    if (!a.length) return 0;
    var b = Array.prototype.slice.call(a).sort(function (x, y) { return x - y; });
    var m = b.length >> 1;
    return b.length % 2 ? b[m] : (b[m - 1] + b[m]) / 2;
  }

  function movingAverage(a, w) {
    var n = a.length;
    var out = new Float64Array(n);
    if (w < 1) { for (var q = 0; q < n; q++) out[q] = a[q]; return out; }
    var h = Math.floor(w / 2);
    var sum = 0, cnt = 0;
    for (var i = 0; i < n; i++) {
      sum = 0; cnt = 0;
      var lo = Math.max(0, i - h), hi = Math.min(n - 1, i + h);
      for (var k = lo; k <= hi; k++) { sum += a[k]; cnt++; }
      out[i] = sum / cnt;
    }
    return out;
  }

  function medianFilter(a, radius) {
    var n = a.length, out = new Float64Array(n);
    for (var i = 0; i < n; i++) {
      var lo = Math.max(0, i - radius), hi = Math.min(n - 1, i + radius);
      var buf = [];
      for (var k = lo; k <= hi; k++) buf.push(a[k]);
      out[i] = median(buf);
    }
    return out;
  }

  function sampleAt(v, fs, t) {
    var pos = t * fs;
    if (pos <= 0) return v[0];
    if (pos >= v.length - 1) return v[v.length - 1];
    var i = Math.floor(pos), f = pos - i;
    return v[i] * (1 - f) + v[i + 1] * f;
  }

  // ---------- 1. pixels ----------

  function boxBlur(src, w, h, r) {
    var tmp = new Float32Array(w * h), out = new Float32Array(w * h);
    var x, y, sum;
    for (y = 0; y < h; y++) {
      var row = y * w;
      sum = 0;
      for (x = 0; x < w; x++) {
        sum += src[row + x];
        if (x - r - 1 >= 0) sum -= src[row + x - r - 1];
        var lo = Math.max(0, x - r), hi = Math.min(w - 1, x + r);
        tmp[row + x] = sum / (hi - lo + 1);
      }
    }
    for (x = 0; x < w; x++) {
      sum = 0;
      for (y = 0; y < h; y++) {
        sum += tmp[y * w + x];
        if (y - r - 1 >= 0) sum -= tmp[(y - r - 1) * w + x];
        var lo2 = Math.max(0, y - r), hi2 = Math.min(h - 1, y + r);
        out[y * w + x] = sum / (hi2 - lo2 + 1);
      }
    }
    return out;
  }

  function readPixels(image) {
    var w = image.width, h = image.height, data = image.data;
    var gray = new Float32Array(w * h);
    var sat = new Float32Array(w * h);
    var i, p, r, g, b, a, lum, mx, mn;
    var sum = 0;
    for (i = 0, p = 0; i < gray.length; i++, p += 4) {
      r = data[p]; g = data[p + 1]; b = data[p + 2]; a = data[p + 3];
      lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
      if (a < 250) lum = lum * (a / 255) + (1 - a / 255);
      mx = Math.max(r, g, b); mn = Math.min(r, g, b);
      gray[i] = lum;
      sat[i] = (mx - mn) / 255;
      sum += lum;
    }
    // شاشة غامقة؟ نعكس الصورة عشان التراس يبقى غامق على أبيض
    var inverted = false;
    if (sum / gray.length < 0.45) {
      inverted = true;
      for (i = 0; i < gray.length; i++) gray[i] = 1 - gray[i];
    }
    // مستوى الأبيض في الصورة (95% من البكسلات أفتح منه) — عشان عتبة "الورق" تتكيّف
    var hist = new Float64Array(256);
    for (i = 0; i < gray.length; i++) hist[Math.min(255, Math.max(0, Math.round(gray[i] * 255)))]++;
    var target = gray.length * 0.95, acc = 0, white = 1;
    for (i = 0; i < 256; i++) { acc += hist[i]; if (acc >= target) { white = i / 255; break; } }
    // الفرق عن الخلفية المحلية: بيميّز الخط الرفيع عن الظل والتدرّج اللوني
    var r = Math.max(3, Math.round(Math.min(w, h) * 0.03));
    var bg = boxBlur(gray, w, h, r);
    var rel = new Float32Array(w * h);
    for (i = 0; i < rel.length; i++) rel[i] = bg[i] - gray[i];
    return { w: w, h: h, gray: gray, sat: sat, rel: rel, white: white, inverted: inverted };
  }

  // ---------- 2. plot area ----------

  function autoPlotBox(img) {
    var w = img.w, h = img.h, gray = img.gray, sat = img.sat, white = img.white;
    var rowInk = new Float64Array(h), colInk = new Float64Array(w);
    var x, y, idx;
    for (y = 0; y < h; y++) {
      for (x = 0; x < w; x++) {
        idx = y * w + x;
        if (gray[idx] < white - 0.03 || sat[idx] > 0.06) { rowInk[y]++; colInk[x]++; }
      }
    }
    var maxRow = 0, maxCol = 0;
    for (y = 0; y < h; y++) if (rowInk[y] > maxRow) maxRow = rowInk[y];
    for (x = 0; x < w; x++) if (colInk[x] > maxCol) maxCol = colInk[x];
    if (!maxRow || !maxCol) return null;

    var y0 = -1, y1 = -1, x0 = -1, x1 = -1;
    for (y = 0; y < h; y++) if (rowInk[y] > 0.30 * maxRow) { if (y0 < 0) y0 = y; y1 = y; }
    for (x = 0; x < w; x++) if (colInk[x] > 0.30 * maxCol) { if (x0 < 0) x0 = x; x1 = x; }
    if (y0 < 0 || x0 < 0) return null;

    // هامش صغير
    var pad = 2;
    y0 = Math.max(0, y0 + pad); y1 = Math.min(h - 1, y1 - pad);
    x0 = Math.max(0, x0 + pad); x1 = Math.min(w - 1, x1 - pad);

    var fill = ((x1 - x0) * (y1 - y0)) / (w * h);
    return { x0: x0, x1: x1, y0: y0, y1: y1, fill: fill };
  }

  // ميل الشريط في الصورة (لصورة متصوّرة بزاوية)
  function estimateTilt(trace) {
    var t = trace.tops, x0 = trace.x0, n = t.length;
    var xs = [], ys = [];
    for (var i = 0; i < n; i++) {
      if (!t[i]) continue;
      xs.push(x0 + i); ys.push(t[i]);
    }
    if (xs.length < 30) return 0;
    var m = Math.floor(xs.length * 0.15);
    var a = median(ys.slice(0, m)), b = median(ys.slice(ys.length - m));
    var dx = (xs[xs.length - 1 - Math.floor(m / 2)]) - (xs[Math.floor(m / 2)]);
    if (dx <= 0) return 0;
    var slope = (b - a) / dx;
    if (!isFinite(slope)) return 0;
    return Math.atan(slope);
  }

  function rotateImage(img, angle) {
    var w = img.w, h = img.h;
    var ca = Math.cos(-angle), sa = Math.sin(-angle);
    var cx = (w - 1) / 2, cy = (h - 1) / 2;
    var gray = new Float32Array(w * h), sat = new Float32Array(w * h);
    for (var y = 0; y < h; y++) {
      for (var x = 0; x < w; x++) {
        var dx = x - cx, dy = y - cy;
        var sx = ca * dx - sa * dy + cx;
        var sy = sa * dx + ca * dy + cy;
        var i0 = Math.floor(sx), j0 = Math.floor(sy);
        var fx = sx - i0, fy = sy - j0;
        var g00, g10, g01, g11, s00, s10, s01, s11;
        var ok = i0 >= 0 && j0 >= 0 && i0 + 1 < w && j0 + 1 < h;
        if (!ok) { gray[y * w + x] = 1; sat[y * w + x] = 0; continue; }
        var p00 = j0 * w + i0, p10 = j0 * w + i0 + 1, p01 = (j0 + 1) * w + i0, p11 = (j0 + 1) * w + i0 + 1;
        g00 = img.gray[p00]; g10 = img.gray[p10]; g01 = img.gray[p01]; g11 = img.gray[p11];
        s00 = img.sat[p00]; s10 = img.sat[p10]; s01 = img.sat[p01]; s11 = img.sat[p11];
        gray[y * w + x] = (g00 * (1 - fx) + g10 * fx) * (1 - fy) + (g01 * (1 - fx) + g11 * fx) * fy;
        sat[y * w + x] = (s00 * (1 - fx) + s10 * fx) * (1 - fy) + (s01 * (1 - fx) + s11 * fx) * fy;
      }
    }
    var r = Math.max(3, Math.round(Math.min(w, h) * 0.03));
    var bg = boxBlur(gray, w, h, r);
    var rel = new Float32Array(w * h);
    for (var k = 0; k < rel.length; k++) rel[k] = bg[k] - gray[k];
    return { w: w, h: h, gray: gray, sat: sat, rel: rel, white: img.white, inverted: img.inverted };
  }

  // ---------- 3. grid ----------

  function columnProfile(img, box) {
    var w = img.w, gray = img.gray, sat = img.sat, white = img.white;
    var n = box.x1 - box.x0 + 1;
    var prof = new Float64Array(n);
    var height = box.y1 - box.y0 + 1;
    for (var x = box.x0; x <= box.x1; x++) {
      var c = 0;
      for (var y = box.y0; y <= box.y1; y++) {
        var idx = y * w + x;
        if (gray[idx] < white - 0.03 || sat[idx] > 0.06) c++;
      }
      prof[x - box.x0] = c / height;
    }
    return prof;
  }

  // بروفايل أعمدة على شريط ضيق حوالين الخط — أدق مع الصور المايلة/المصوّرة
  function columnProfileNarrow(img, trace, half) {
    var w = img.w, gray = img.gray, sat = img.sat, white = img.white;
    var x0 = trace.x0, x1 = trace.x1, n = x1 - x0 + 1;
    var prof = new Float64Array(n);
    var mids = trace.mids;
    for (var x = x0; x <= x1; x++) {
      var my = mids[x - x0];
      var lo = Math.max(0, Math.round(my - half)), hi = Math.min(img.h - 1, Math.round(my + half));
      var c = 0, tot = 0;
      for (var y = lo; y <= hi; y++) {
        var idx = y * w + x;
        tot++;
        if (gray[idx] < white - 0.03 || sat[idx] > 0.06) c++;
      }
      prof[x - x0] = tot ? c / tot : 0;
    }
    return prof;
  }

  function rowProfile(img, box) {
    var w = img.w, gray = img.gray, sat = img.sat, white = img.white;
    var n = box.y1 - box.y0 + 1;
    var prof = new Float64Array(n);
    var width = box.x1 - box.x0 + 1;
    for (var y = box.y0; y <= box.y1; y++) {
      var c = 0;
      for (var x = box.x0; x <= box.x1; x++) {
        var idx = y * w + x;
        if (gray[idx] < white - 0.03 || sat[idx] > 0.06) c++;
      }
      prof[y - box.y0] = c / width;
    }
    return prof;
  }

  function profileAt(prof, pos) {
    var i = Math.floor(pos), f = pos - i;
    if (i < 0) return prof[0];
    if (i >= prof.length - 1) return prof[prof.length - 1];
    return prof[i] * (1 - f) + prof[i + 1] * f;
  }

  function autocorr(prof, lag) {
    var n = prof.length, m = mean(prof);
    var num = 0, da = 0, db = 0;
    for (var i = 0; i + lag <= n - 1; i++) {
      var a = prof[i] - m;
      var b = profileAt(prof, i + lag) - m;
      num += a * b; da += a * a; db += b * b;
    }
    if (da <= 0 || db <= 0) return 0;
    return num / Math.sqrt(da * db);
  }

  // الدورية بتتقاس بالـ autocorrelation على خطوات صغيرة، وبنختار أصغر دورة
  // تكون توافقياتها (2..5) كلها قوية — كده بنفصل 1 مم عن 5 مم بأمان.
  function periodOf(prof, minLag, maxLag) {
    var n = prof.length;
    maxLag = Math.min(maxLag, Math.floor(n / 2.2));
    if (n < 60 || maxLag <= minLag + 1) return null;
    var step = 0.05;
    var lags = [], rs = [], L;
    for (L = minLag; L <= maxLag + 1e-9; L += step) {
      lags.push(L);
      rs.push(autocorr(prof, L));
    }
    var at = function (lag) {
      var k = Math.round((lag - minLag) / step);
      if (k < 0 || k >= rs.length) return null;
      return rs[k];
    };
    var cands = [];
    for (var i = 1; i < rs.length - 1; i++) {
      if (rs[i] > rs[i - 1] && rs[i] >= rs[i + 1] && rs[i] > 0.12) {
        cands.push({ lag: lags[i], r: rs[i] });
      }
    }
    if (!cands.length) return null;
    var best = null;
    for (var c = 0; c < cands.length; c++) {
      var sum = 0, cnt = 0;
      for (var m = 1; m <= 5; m++) {
        var v = at(cands[c].lag * m);
        if (v === null) break;
        sum += v; cnt++;
      }
      if (cnt < 3) continue;
      var score = sum / cnt;
      if (!best || score > best.score + 1e-4 || (Math.abs(score - best.score) <= 1e-4 && cands[c].lag < best.lag)) {
        best = { lag: cands[c].lag, r: cands[c].r, score: score };
      }
    }
    if (!best) return null;
    var scored = [];
    for (var q = 0; q < cands.length; q++) {
      var sum2 = 0, cnt2 = 0;
      for (var m2 = 1; m2 <= 5; m2++) {
        var v2 = at(cands[q].lag * m2);
        if (v2 === null) break;
        sum2 += v2; cnt2++;
      }
      if (cnt2 < 3) continue;
      scored.push({ period: cands[q].lag, r: cands[q].r, score: sum2 / cnt2 });
    }
    scored.sort(function (a, b) { return b.score - a.score; });
    return { period: best.lag, r: best.r, score: best.score, candidates: scored.slice(0, 4) };
  }

  // تحسين دقة الدورة: بنلاقي مكان كل خط شبكة وبنعمل fit خطي على كل الخطوط
  function refinePeriod(prof, p) {
    var n = prof.length, m = mean(prof);
    if (!p || p < 1) return p;
    var K = Math.floor(n / p) - 1;
    if (K < 4) return p;
    var pos = [], idx = [];
    var strengths = [];
    for (var k = 1; k <= K; k++) {
      var c = Math.round(k * p);
      var lo = Math.max(1, c - Math.round(p * 0.35));
      var hi = Math.min(n - 2, c + Math.round(p * 0.35));
      var bestI = -1, bestV = -1e9, i, v;
      for (i = lo; i <= hi; i++) { v = prof[i] - m; if (v > bestV) { bestV = v; bestI = i; } }
      if (bestI < 0 || bestV <= 0) continue;
      var y0 = prof[bestI - 1] - m, y1 = prof[bestI] - m, y2 = prof[bestI + 1] - m;
      var den2 = y0 - 2 * y1 + y2;
      var off = den2 !== 0 ? 0.5 * (y0 - y2) / den2 : 0;
      if (!isFinite(off) || Math.abs(off) > 0.5) off = 0;
      pos.push(bestI + off); idx.push(k); strengths.push(bestV);
    }
    if (pos.length < 4) return p;
    var cut = median(strengths) * 0.35;
    var sx = 0, sy = 0, sxx = 0, sxy = 0, cnt = 0;
    for (var j = 0; j < pos.length; j++) {
      if (strengths[j] < cut) continue;
      sx += idx[j]; sy += pos[j]; sxx += idx[j] * idx[j]; sxy += idx[j] * pos[j]; cnt++;
    }
    if (cnt < 4) return p;
    var den = cnt * sxx - sx * sx;
    if (!den) return p;
    var b = (cnt * sxy - sx * sy) / den;
    return b > 0 && isFinite(b) ? b : p;
  }

  function gridScore(g, boxWidthPx) {
    if (!g || !g.detected || !g.pxPerMm) return -1;
    var dur = boxWidthPx / ((g.pxPerMmX || g.pxPerMm) * PAPER_SPEED_MM_S);
    var plausible = dur >= 2 && dur <= 40 ? 1 : 0.4;
    var both = g.pxPerMmX && g.pxPerMmY ? 1.15 : 1;
    return g.strength * both * plausible;
  }

  function bestGrid(img, box, trace) {
    var w = box.x1 - box.x0 + 1;
    var profiles = [
      { name: "wide", prof: columnProfile(img, box) },
      { name: "n22", prof: columnProfileNarrow(img, trace, 22) },
      { name: "n40", prof: columnProfileNarrow(img, trace, 40) }
    ];
    var profY = rowProfile(img, box);
    var py0 = periodOf(profY, 1.5, 45);
    if (py0) py0.period = refinePeriod(profY, py0.period);
    var cy = py0 && py0.candidates ? py0.candidates.filter(function (c) {
      return c.score >= 0.30 && c.period >= 1.5 && c.period <= 14;
    }) : [];

    var best = null;
    for (var i = 0; i < profiles.length; i++) {
      var pr = profiles[i].prof;
      var p = periodOf(pr, 1.5, 45);
      if (!p) continue;
      var cands = (p.candidates || []).filter(function (c) {
        return c.score >= 0.30 && c.period >= 1.5 && c.period <= 14;
      });
      for (var a = 0; a < cands.length; a++) {
        var pX = refinePeriod(pr, cands[a].period);
        var g = { detected: true, pxPerMmX: pX, pxPerMmY: null, pxPerMm: pX, strength: cands[a].score, note: "" };
        for (var b = 0; b < cy.length; b++) {
          var ratio = pX / cy[b].period;
          if (ratio > 0.85 && ratio < 1.18) {
            g.pxPerMmY = refinePeriod(profY, cy[b].period);
            g.pxPerMm = (pX + g.pxPerMmY) / 2;
            g.strength = Math.min(cands[a].score, cy[b].score);
            g.note = "";
            break;
          }
        }
        // بنثق في المقياس بس لو الاتجاهين متوافقين — اتجاه واحد مش كفاية
        if (!g.pxPerMmY) continue;
        var sc = gridScore(g, w) + (profiles[i].name === "wide" ? 0.05 : 0);
        if (!best || sc > best.sc) best = { g: g, sc: sc };
      }
    }
    if (best) return best.g;
    return { detected: false, pxPerMm: null, pxPerMmX: null, pxPerMmY: null, strength: 0, note: "الشبكة مش واضحة" };
  }

  function detectGrid(img, box, trace) { return bestGrid(img, box, trace); }

  // ---------- 4. trace ----------

  // لكل عمود بناخد مقطع الخط (من فوق لتحت). في الأجزاء الحادة المقطع بيطول،
  // فبنمثّل الخط كـ polyline بنقطتين للعمود عشان قمة الـ R متتقطعش.

  function extractTrace(img, box, opts) {
    opts = opts || {};
    var mode = opts.traceMode || "polyline";
    var w = img.w, gray = img.gray, sat = img.sat, rel = img.rel, white = img.white;
    var n = box.x1 - box.x0 + 1;
    var bandH = box.y1 - box.y0 + 1;
    var lo = new Float64Array(n), hi = new Float64Array(n), mid = new Float64Array(n);
    var have = new Uint8Array(n);
    var strength = new Float64Array(n);
    var tops = new Float64Array(n);
    var c, y, x;

    for (c = 0; c < n; c++) {
      x = box.x0 + c;
      // حدود الورق في العمود (الشريط ممكن يكون مايل)
      var top = -1, bottom = -1, bestLen = 0;
      var curStart = -1, curEnd = -1, gapRun = 0;
      for (y = box.y0; y <= box.y1; y++) {
        var ink = gray[y * w + x] < white - 0.03 || sat[y * w + x] > 0.06;
        if (ink) { if (curStart < 0) curStart = y; curEnd = y; gapRun = 0; }
        else if (curStart >= 0) {
          gapRun++;
          if (gapRun > 3) {
            if (curEnd - curStart > bestLen) { bestLen = curEnd - curStart; top = curStart; bottom = curEnd; }
            curStart = -1; gapRun = 0;
          }
        }
      }
      if (curStart >= 0 && curEnd - curStart > bestLen) { top = curStart; bottom = curEnd; }
      if (top < 0 || bottom - top < 0.25 * bandH) continue;
      tops[c] = top;
      var pad = Math.max(1, Math.round(0.03 * (bottom - top)));
      var yTop = top + pad, yBot = bottom - pad;
      if (yBot - yTop < 4) { yTop = top; yBot = bottom; }
      var bestY = -1, bestLum = 1;
      for (y = yTop; y <= yBot; y++) {
        var lv = gray[y * w + x];
        if (lv < bestLum) { bestLum = lv; bestY = y; }
      }
      if (bestY < 0 || bestLum > white - 0.06) continue;
      var lim = Math.min(white - 0.05, bestLum + 0.12);
      var a = bestY, b = bestY;
      while (a - 1 >= yTop && gray[(a - 1) * w + x] < lim) a--;
      while (b + 1 <= yBot && gray[(b + 1) * w + x] < lim) b++;
      strength[c] = white - bestLum;
      lo[c] = a;
      hi[c] = b;
      mid[c] = (a + b) / 2;
      have[c] = 1;
    }

    var first = -1, last = -1, i;
    for (i = 0; i < n; i++) if (have[i]) { if (first < 0) first = i; last = i; }
    if (first < 0) return null;

    // عتبة تكيّفية: الخط لازم يكون أغمق من الخلفية بفارق معقول
    var st = [];
    for (i = first; i <= last; i++) if (have[i]) st.push(strength[i]);
    var medSt = median(st);
    var thrSt = Math.max(0.03, 0.35 * medSt);
    var filled = 0;
    for (i = first; i <= last; i++) {
      if (have[i] && strength[i] < thrSt) have[i] = 0;
    }

    // نكمّل الفراغات بين الأعمدة اللي فيها خط
    var f2 = -1, l2 = -1;
    for (i = 0; i < n; i++) if (have[i]) { if (f2 < 0) f2 = i; l2 = i; }
    if (f2 < 0) return null;
    for (i = f2 + 1; i < l2; i++) {
      if (have[i]) continue;
      var pa = i - 1;
      while (pa >= f2 && !have[pa]) pa--;
      var pb = i + 1;
      while (pb <= l2 && !have[pb]) pb++;
      var fr = (i - pa) / (pb - pa);
      mid[i] = mid[pa] * (1 - fr) + mid[pb] * fr;
      lo[i] = mid[i]; hi[i] = mid[i];
      have[i] = 2;
      filled++;
    }

    // طول المقطع في كل عمود (لازم نعرف سمك الخط في الصورة دي)
    var sm = movingAverage(mid.subarray(f2, l2 + 1), 5);
    var xs = [], ys = [];
    for (i = f2; i <= l2; i++) {
      var k = i - f2;
      if (mode === "polyline" && have[i] === 1) {
        var dir = sm[Math.min(k + 1, sm.length - 1)] - sm[Math.max(k - 1, 0)];
        var enter = dir >= 0 ? lo[i] : hi[i];
        var exit = dir >= 0 ? hi[i] : lo[i];
        if (exit !== enter) {
          xs.push(i - 0.45); ys.push(enter);
          xs.push(i + 0.45); ys.push(exit);
          continue;
        }
      }
      xs.push(i); ys.push(sm[k]);
    }
    var span = l2 - f2 + 1;
    var midsOut = new Float64Array(span);
    for (i = f2; i <= l2; i++) midsOut[i - f2] = mid[i];
    var topsOut = new Float64Array(span);
    for (i = f2; i <= l2; i++) topsOut[i - f2] = tops[i];
    return { xs: xs, ys: ys, mids: midsOut, tops: topsOut, coverage: 1 - filled / span, x0: box.x0 + f2, x1: box.x0 + l2,
      };
  }

  // ---------- 5. signal ----------

  function traceValue(trace, x) {
    var xs = trace.xs, ys = trace.ys, n = xs.length;
    if (x <= xs[0]) return ys[0];
    if (x >= xs[n - 1]) return ys[n - 1];
    var a = 0, b = n - 1;
    while (b - a > 1) {
      var m = (a + b) >> 1;
      if (xs[m] <= x) a = m; else b = m;
    }
    var f = (x - xs[a]) / (xs[b] - xs[a] || 1);
    return ys[a] * (1 - f) + ys[b] * f;
  }

  function buildSignal(trace, grid) {
    var nCols = trace.x1 - trace.x0 + 1;
    var calibrated = !!(grid && grid.detected && grid.pxPerMm);
    // الوقت أفقي (25 مم/ث) والسعة رأسية (10 مم/مللي فولت) — مش بالضرورة نفس المقياس
    var pxMmX = (grid && (grid.pxPerMmX || grid.pxPerMm)) || null;
    var pxMmY = (grid && (grid.pxPerMmY || grid.pxPerMm)) || null;
    var pxPerSec = calibrated && pxMmX ? pxMmX * PAPER_SPEED_MM_S : nCols / 10; // fallback: الشريط = 10 ثواني
    var pxPerMv = calibrated && pxMmY ? pxMmY * PAPER_GAIN_MM_MV : null;
    // خط الأساس والميل: بنقيسهم على منتصف كل عمود
    var n = nCols, sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (var c = 0; c < n; c++) {
      var mv = traceValue(trace, c);
      sx += c; sy += mv; sxx += c * c; sxy += c * mv;
    }
    var den = n * sxx - sx * sx;
    var slope = den ? (n * sxy - sx * sy) / den : 0;
    var a0 = (sy - slope * sx) / n;
    var duration = nCols / pxPerSec;
    var N = Math.max(2, Math.round(duration * MODEL_FS));
    var res = new Float64Array(N);
    for (var k = 0; k < N; k++) {
      var x = (k / MODEL_FS) * pxPerSec;
      var v = -(traceValue(trace, x) - (a0 + slope * x));
      res[k] = calibrated ? v / pxPerMv : v;
    }
    return { fs: MODEL_FS, values: res, duration: duration, calibrated: calibrated, pxPerSec: pxPerSec };
  }

  // ---------- 6. R peaks ----------

  function runningMax(a, win) {
    var n = a.length, out = new Float64Array(n);
    var deque = [];
    var h = Math.floor(win / 2);
    for (var i = 0; i < n; i++) {
      while (deque.length && a[deque[deque.length - 1]] <= a[i]) deque.pop();
      deque.push(i);
      while (deque[0] < i - h) deque.shift();
      out[i] = a[deque[0]];
    }
    // النصف التاني من النافذة
    deque = [];
    for (var j = n - 1; j >= 0; j--) {
      while (deque.length && a[deque[deque.length - 1]] <= a[j]) deque.pop();
      deque.push(j);
      while (deque[0] > j + h) deque.shift();
      if (a[deque[0]] > out[j]) out[j] = a[deque[0]];
    }
    return out;
  }

  function findPeaks(v, fs) {
    var n = v.length;
    if (n < fs) return [];
    var hp = new Float64Array(n);
    var base = movingAverage(v, Math.round(0.30 * fs));
    for (var i = 0; i < n; i++) hp[i] = v[i] - base[i];
    var bp = movingAverage(hp, Math.max(1, Math.round(0.035 * fs)));
    var sq = new Float64Array(n);
    for (var k = 1; k < n; k++) { var d = bp[k] - bp[k - 1]; sq[k] = d * d; }
    var integ = movingAverage(sq, Math.max(2, Math.round(0.10 * fs)));
    var localMax = runningMax(integ, Math.round(2.0 * fs));
    var floor = Math.max(1e-12, Math.max.apply(null, Array.from(integ)) * 0.02);
    var cands = [];
    for (var c = 1; c < n - 1; c++) {
      var thr = Math.max(0.35 * localMax[c], floor);
      if (integ[c] > thr && integ[c] >= integ[c - 1] && integ[c] > integ[c + 1]) cands.push(c);
    }
    // نمسك الأقوى ونشيل اللي قريب منه
    cands.sort(function (a, b) { return integ[b] - integ[a]; });
    var refractory = Math.round(0.20 * fs);
    var kept = [];
    for (var q = 0; q < cands.length; q++) {
      var ok = true;
      for (var r = 0; r < kept.length; r++) if (Math.abs(kept[r] - cands[q]) < refractory) { ok = false; break; }
      if (ok) kept.push(cands[q]);
    }
    kept.sort(function (a, b) { return a - b; });
    // نضبط مكان القمة على أكبر |bp| حواليها
    var span = Math.round(0.07 * fs);
    var peaks = [];
    for (var m = 0; m < kept.length; m++) {
      var lo = Math.max(0, kept[m] - span), hi = Math.min(n - 1, kept[m] + span);
      var bestI = kept[m], bestV = -1;
      for (var t = lo; t <= hi; t++) { var av = Math.abs(bp[t]); if (av > bestV) { bestV = av; bestI = t; } }
      peaks.push(bestI);
    }
    return peaks;
  }

  // ---------- 7. model windows ----------

  function buildWindows(v, fs, peaks) {
    if (!peaks || peaks.length < 3) return { beats: [], meanRR: null, rr: [] };
    var rr = [];
    for (var i = 1; i < peaks.length; i++) rr.push((peaks[i] - peaks[i - 1]) / fs);
    var meanRR = mean(rr);
    var beats = [];
    for (var b = 1; b < peaks.length - 1; b++) {
      var rrPrev = (peaks[b] - peaks[b - 1]) / fs;
      var rrNext = (peaks[b + 1] - peaks[b]) / fs;
      var t = peaks[b] / fs;
      var start = t - 0.5 * rrPrev;
      var span = 0.5 * rrPrev + 1.5 * rrNext;
      var win = new Array(WINDOW_SAMPLES);
      var sum = 0, sum2 = 0, k;
      for (k = 0; k < WINDOW_SAMPLES; k++) {
        var tt = start + (span * k) / (WINDOW_SAMPLES - 1);
        win[k] = sampleAt(v, fs, tt);
        sum += win[k]; sum2 += win[k] * win[k];
      }
      var m = sum / WINDOW_SAMPLES;
      var sd = Math.sqrt(Math.max(1e-9, sum2 / WINDOW_SAMPLES - m * m));
      for (k = 0; k < WINDOW_SAMPLES; k++) win[k] = (win[k] - m) / sd;

      var A = (2 * rrPrev) / meanRR;
      var B = (2 * rrNext) / meanRR;
      var rrPrev2 = b >= 2 ? (peaks[b - 1] - peaks[b - 2]) / fs : rrPrev;
      var D = (2 * ((rrPrev2 + rrPrev + rrNext) / 3)) / meanRR;
      var E = (2 * ((rrPrev + rrNext) / 2)) / meanRR;
      beats.push({ t: t, rrPrev: rrPrev, rrNext: rrNext, x: win.concat([A, B, A - B, D, E]) });
    }
    return { beats: beats, meanRR: meanRR, rr: rr };
  }

  // ---------- 8. the whole thing ----------

  function run(image, opts) {
    opts = opts || {};
    var img = readPixels(image);
    var box = opts.crop ? {
      x0: Math.max(0, Math.round(opts.crop.x0)),
      x1: Math.min(img.w - 1, Math.round(opts.crop.x1)),
      y0: Math.max(0, Math.round(opts.crop.y0)),
      y1: Math.min(img.h - 1, Math.round(opts.crop.y1))
    } : autoPlotBox(img);

    var out = {
      ok: false, reason: null, width: img.w, height: img.h,
      inverted: img.inverted, plot: box, grid: null, calibrated: false,
      trace: null, signal: null, peaks: [], beats: [], meanRR: null, bpm: null,
      notes: []
    };

    if (!box || box.x1 - box.x0 < 40 || box.y1 - box.y0 < 20) {
      out.reason = "مش قادر أحدد منطقة الرسم في الصورة";
      return out;
    }

    var trace0 = extractTrace(img, box, opts);
    if (!trace0) { out.reason = "مش لاقي خط الـ ECG في المنطقة المحددة"; return out; }
    var grid = bestGrid(img, box, trace0);
    var bestScore = gridScore(grid, box.x1 - box.x0 + 1);
    // لو الصورة مايلة (تصوير بالموبايل) بنجرّب تصحيح الميل ونشوف أي نسخة أدق
    var tilt = estimateTilt(trace0);
    if (Math.abs(tilt) > 0.01) {
      var rot = rotateImage(img, tilt);
      var traceR = extractTrace(rot, box, opts);
      if (traceR && traceR.coverage > 0.5) {
        var gridR = bestGrid(rot, box, traceR);
        var scoreR = gridScore(gridR, box.x1 - box.x0 + 1);
        if (scoreR > bestScore) {
          img = rot;
          trace0 = traceR;
          grid = gridR;
          bestScore = scoreR;
          out.deskewed = tilt * 180 / Math.PI;
        }
      }
    }
    // فحص معقولية: لو المقياس يطلع مدة شريط مستحيلة، بنعتبر الشبكة مش مقروءة
    if (grid.detected && grid.pxPerMm) {
      var durGuess = (box.x1 - box.x0 + 1) / ((grid.pxPerMmX || grid.pxPerMm) * PAPER_SPEED_MM_S);
      if (durGuess < 1.5 || durGuess > 60) {
        grid = { detected: false, pxPerMm: null, pxPerMmX: null, pxPerMmY: null, strength: grid.strength, note: "مقياس الشبكة مش منطقي (المدة طلعت " + durGuess.toFixed(1) + " ثانية)" };
      }
    }
    out.grid = grid;
    var trace = trace0;
    out.trace = trace;

    var sig = buildSignal(trace, grid);
    out.signal = sig;
    out.calibrated = sig.calibrated;

    var peaks = findPeaks(sig.values, sig.fs);
    var built = buildWindows(sig.values, sig.fs, peaks);
    var bpm = built.meanRR ? Math.round(60 / built.meanRR) : null;

    // فحص توافقي: الـ autocorrelation ساعات بيمسك 2 أو 3 مم بدل 1 مم، فمقياس الزمن
    // بيطلع أكبر من الحقيقة والنبض بيطلع أسرع بكتير من الحقيقة. لو النبض طلع أسرع
    // من أي إيقاع معقول، بنجرّب نقسم المقياس على 2 أو 3 أو 4.
    if (sig.calibrated && bpm && bpm > 150) {
      var bpmFirst = bpm;
      var divs = [2, 3, 4];
      for (var mi = 0; mi < divs.length; mi++) {
        var k = 1 / divs[mi];
        var g2 = {
          detected: true,
          pxPerMmX: (grid.pxPerMmX || grid.pxPerMm) * k,
          pxPerMmY: (grid.pxPerMmY || grid.pxPerMm) * k,
          pxPerMm: grid.pxPerMm * k,
          strength: grid.strength,
          note: grid.note
        };
        var s2 = buildSignal(trace, g2);
        var p2 = findPeaks(s2.values, s2.fs);
        var b2 = buildWindows(s2.values, s2.fs, p2);
        var bpm2 = b2.meanRR ? Math.round(60 / b2.meanRR) : null;
        if (bpm2 && bpm2 >= 40 && bpm2 <= 150) {
          grid = g2; sig = s2; peaks = p2; built = b2; bpm = bpm2;
          out.grid = g2;
          out.notes.push("مقياس الشبكة طلع النبض " + bpmFirst + " في الدقيقة وده مش معقول، فقسمناه على " + divs[mi] + " وطلع " + bpm2 + ".");
          break;
        }
      }
    }

    out.peaks = peaks;
    out.beats = built.beats;
    out.meanRR = built.meanRR;
    out.bpm = bpm;
    out.ok = true;

    if (!sig.calibrated) {
      out.notes.push("الشبكة مش واضحة، فاتعاملنا مع عرض الصورة كأنه 10 ثواني والمقاييس نسبية.");
    }
    if (trace.coverage < 0.9) {
      out.notes.push("الخط مش واضح في جزء من الصورة، فاتكمّل الفراغات.");
    }
    if (peaks.length < 3) {
      out.notes.push("عدد النبضات اللي اتلقت أقل من 3، فمفيش قراءة.");
    }
    return out;
  }

  var api = {
    run: run,
    findPeaks: findPeaks,
    buildWindows: buildWindows,
    detectGrid: detectGrid,
    autoPlotBox: autoPlotBox,
    readPixels: readPixels,
    MODEL_FS: MODEL_FS
  };

  root.ECG_DIGITIZE = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);
