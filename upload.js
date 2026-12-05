/* ==========================================================================
   اقرا ECG من صورة — page logic for the image upload section
   Plain JavaScript, no build step and no libraries.

   The image is turned back into a signal in the browser (digitize.js):
   grayscale -> paper grid calibration -> trace per column -> R peaks ->
   the same 365-sample windows the model was trained on -> the same model.
   Nothing is uploaded anywhere: the file never leaves the page.
   ========================================================================== */

(function () {
  "use strict";

  var D = window.ECG_DIGITIZE;
  var model = window.ECG_MODEL;
  if (!D || !model) return;

  var classes = model.classes; // ["F", "N", "Q", "S", "V"]

  var CLASS_NAMES = {
    N: "طبيعية",
    S: "فوق بطينية (S)",
    V: "بطينية مبكرة PVC",
    F: "اندماج",
    Q: "غير معروفة أو منظّمة",
  };

  // Plot geometry, same as the demo section.
  var PLOT_W = 500;
  var PLOT_H = 200;
  var PLOT_PAD_TOP = 50;

  // The image is scaled down to this width before the pipeline runs, so a
  // 12-megapixel phone photo does not freeze the tab.
  var MAX_W = 1600;

  // ---- the model (same forward pass as app.js) ----------------------------

  function forward(x) {
    var W = model.W;
    var B = model.b;
    var a = x;
    for (var l = 0; l < W.length; l++) {
      var w = W[l];
      var out = B[l].slice();
      for (var i = 0; i < a.length; i++) {
        var v = a[i];
        if (v === 0) continue;
        var row = w[i];
        for (var j = 0; j < out.length; j++) out[j] += v * row[j];
      }
      a = l < W.length - 1 ? out.map(function (t) { return t > 0 ? t : 0; }) : out;
    }
    var m = Math.max.apply(null, a);
    var e = a.map(function (t) { return Math.exp(t - m); });
    var s = e.reduce(function (p, c) { return p + c; }, 0);
    return e.map(function (t) { return t / s; });
  }

  // ---- elements -----------------------------------------------------------

  var fileInput = document.getElementById("up-file");
  var pickButton = document.getElementById("up-pick");
  var dropZone = document.getElementById("up-drop");
  var emptyEl = document.getElementById("up-empty");
  var stageEl = document.getElementById("up-stage");
  var previewEl = document.getElementById("up-preview");
  var cropLayer = document.getElementById("up-crop");
  var cropHint = document.getElementById("up-crop-hint");
  var cropApply = document.getElementById("up-crop-apply");
  var cropReset = document.getElementById("up-crop-reset");
  var statusEl = document.getElementById("up-status");
  var resultEl = document.getElementById("up-result");
  var sampleButton = document.getElementById("up-sample");
  var cropManual = document.getElementById("up-crop-manual");

  if (!fileInput || !stageEl) return;

  var ctx = previewEl.getContext("2d");

  // ---- state --------------------------------------------------------------

  var imageData = null; // the scaled-down pixels the pipeline reads
  var fileName = "";
  var crop = null; // {x0, y0, x1, y1} in image pixels, or null for automatic
  var cropDragging = null;
  var lastRes = null; // last successful pipeline result

  // ---- helpers ------------------------------------------------------------

  function factsHTML(items) {
    return items
      .map(function (it) {
        return "<div><dt>" + it.label + "</dt><dd><bdi>" + it.value + "</bdi></dd></div>";
      })
      .join("");
  }

  function setStatus(text, tone) {
    statusEl.textContent = text || "";
    statusEl.hidden = !text;
    if (tone) statusEl.dataset.tone = tone;
    else statusEl.removeAttribute("data-tone");
  }

  function labelBeats(res) {
    return res.beats.map(function (b) {
      var p = forward(b.x);
      var k = 0;
      for (var i = 1; i < p.length; i++) if (p[i] > p[k]) k = i;
      return { t: b.t, cls: classes[k], prob: p };
    });
  }

  // ---- loading an image ---------------------------------------------------

  function loadFile(file) {
    if (!file) return;
    if (!/^image\//.test(file.type)) {
      setStatus("الملف ده مش صورة. اختار صورة PNG أو JPG.", "warning");
      return;
    }
    setStatus("بنقرا الصورة…");
    fileName = file.name || "";
    var url = URL.createObjectURL(file);
    var img = new Image();
    img.onload = function () {
      URL.revokeObjectURL(url);
      prepare(img);
    };
    img.onerror = function () {
      URL.revokeObjectURL(url);
      setStatus("مش قادر أفتح الصورة دي. جرّب صورة تانية.", "warning");
    };
    img.src = url;
  }

  function prepare(img) {
    var scale = Math.min(1, MAX_W / img.width);
    var w = Math.max(1, Math.round(img.width * scale));
    var h = Math.max(1, Math.round(img.height * scale));
    previewEl.width = w;
    previewEl.height = h;
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(img, 0, 0, w, h);
    try {
      imageData = ctx.getImageData(0, 0, w, h);
    } catch (err) {
      setStatus("مش قادر أقرا بكسلات الصورة دي في المتصفح.", "warning");
      return;
    }
    emptyEl.hidden = true;
    stageEl.hidden = false;
    crop = null;
    analyse(null);
  }

  // ---- running the pipeline ----------------------------------------------

  function analyse(forcedCrop) {
    if (!imageData) return;
    resultEl.innerHTML = "";
    resultEl.hidden = true;
    cropLayer.hidden = true;
    cropHint.hidden = true;
    cropApply.hidden = true;
    cropReset.hidden = true;
    if (cropManual) cropManual.hidden = true;
    setStatus("بنفصل الخط عن الشبكة ونقرا النبضات…");

    // let the browser paint the status before the heavy work
    window.setTimeout(function () {
      var res;
      try {
        res = D.run(imageData, forcedCrop ? { crop: forcedCrop } : {});
      } catch (err) {
        setStatus("حصلت مشكلة وإحنا بنقرا الصورة: " + err.message, "warning");
        return;
      }
      if (!res.ok) {
        lastRes = null;
        setStatus(res.reason || "مش قادر أقرا الصورة دي.", "warning");
        offerCrop(res);
        return;
      }
      lastRes = res;
      setStatus("");
      drawBoxes(res);
      showResults(res);
      // لو الشبكة مش مقروءة، بنطلب من المستخدم يحدد المنطقة بنفسه على طول.
      // لو القراية تمام، بنسيب الخيار موجود بس من غير ما نزن عليه.
      if (!res.calibrated) offerCrop(res);
      else if (cropManual) cropManual.hidden = false;
    }, 30);
  }

  function drawBoxes(res) {
    var w = previewEl.width;
    var h = previewEl.height;
    cropLayer.innerHTML = "";
    if (!res.plot) return;
    var box = document.createElement("div");
    box.className = "up-box";
    box.style.left = (res.plot.x0 / w) * 100 + "%";
    box.style.top = (res.plot.y0 / h) * 100 + "%";
    box.style.width = ((res.plot.x1 - res.plot.x0) / w) * 100 + "%";
    box.style.height = ((res.plot.y1 - res.plot.y0) / h) * 100 + "%";
    cropLayer.appendChild(box);
    cropLayer.hidden = false;
  }

  // ---- results ------------------------------------------------------------

  function showResults(res) {
    var beats = labelBeats(res);
    var counts = {};
    beats.forEach(function (b) { counts[b.cls] = (counts[b.cls] || 0) + 1; });

    var items = [
      { label: "عدد النبضات", value: String(beats.length) },
      { label: "النبض في الدقيقة", value: res.bpm ? String(res.bpm) : "—" },
      {
        label: "مقياس الشبكة",
        value: res.calibrated
          ? "اتقرا (" + res.grid.pxPerMm.toFixed(1) + " بكسل لكل مم)"
          : "مش واضح — افترضنا الشريط 10 ثواني",
      },
    ];
    if (res.signal && res.signal.duration) {
      items.push({ label: "طول الشريط", value: res.signal.duration.toFixed(1) + " ثانية" });
    }
    classes.forEach(function (c) {
      if (!counts[c]) return;
      items.push({ label: CLASS_NAMES[c], value: String(counts[c]) });
    });

    var notes = (res.notes || [])
      .map(function (n) { return "<li>" + n + "</li>"; })
      .join("");

    var html =
      '<div class="ecg-box" dir="ltr">' + traceSVG(res, beats) + "</div>" +
      '<p class="file-caption">الحرف فوق كل نبضة هو قرار النموذج على النبضة اللي في الصورة.</p>' +
      '<dl class="file-facts">' + factsHTML(items) + "</dl>" +
      (notes ? '<ul class="file-bullets up-notes">' + notes + "</ul>" : "") +
      '<p class="file-caption">الصورة اتحللت هنا في المتصفح، ومفيش حاجة اترفعت على أي سيرفر.</p>';

    resultEl.innerHTML = html;
    resultEl.hidden = false;
  }

  function traceSVG(res, beats) {
    var sig = res.signal;
    var vals = sig.values;
    var n = vals.length;
    var lo = Infinity;
    var hi = -Infinity;
    for (var i = 0; i < n; i++) {
      if (vals[i] < lo) lo = vals[i];
      if (vals[i] > hi) hi = vals[i];
    }
    var span = hi - lo || 1;
    var dur = sig.duration || 1;
    var stride = Math.max(1, Math.ceil(n / 1800));

    var path = "";
    for (var k = 0; k < n; k += stride) {
      var x = (k / sig.fs / dur) * PLOT_W;
      var y = PLOT_H - 14 - ((vals[k] - lo) / span) * (PLOT_H - PLOT_PAD_TOP - 14);
      path += (k ? "L" : "M") + x.toFixed(1) + "," + y.toFixed(1);
    }

    // حجم الدايرة بيتظبط على أقرب نبضة تانية، عشان الحروف ما تتراكبش في الإيقاع السريع
    var xs = beats.map(function (b) { return (b.t / dur) * PLOT_W; });
    var marks = beats
      .map(function (b, i) {
        var x = xs[i];
        if (x < 2 || x > PLOT_W - 2) return "";
        var gap = PLOT_W;
        if (i > 0) gap = Math.min(gap, Math.abs(x - xs[i - 1]));
        if (i < xs.length - 1) gap = Math.min(gap, Math.abs(xs[i + 1] - x));
        var r = Math.max(6, Math.min(13, gap * 0.42));
        var fs = Math.max(10, Math.min(16, r * 1.25));
        return (
          '<g class="ecg-beat">' +
          '<circle cx="' + x.toFixed(1) + '" cy="20" r="' + r.toFixed(1) + '" fill="none" stroke="var(--ds-teal)" stroke-width="1.5"></circle>' +
          '<text x="' + x.toFixed(1) + '" y="' + (20 + fs * 0.36).toFixed(1) + '" text-anchor="middle" font-size="' + fs.toFixed(1) + '" font-weight="600" fill="var(--ds-teal)">' +
          b.cls +
          "</text></g>"
        );
      })
      .join("");

    return (
      '<svg viewBox="0 0 ' + PLOT_W + " " + PLOT_H +
      '" role="img" aria-label="إشارة ECG اللي اتقريت من الصورة مع حرف الفئة فوق كل نبضة">' +
      '<path d="' + path + '" fill="none" stroke="var(--ds-ink)" stroke-width="1.2"></path>' +
      marks +
      "</svg>"
    );
  }

  // ---- the crop box (when the automatic detection is unsure) --------------

  function offerCrop(res) {
    var box = (res && res.plot) || { x0: 0, y0: 0, x1: previewEl.width - 1, y1: previewEl.height - 1 };
    crop = { x0: box.x0, y0: box.y0, x1: box.x1, y1: box.y1 };
    cropHint.hidden = false;
    cropApply.hidden = false;
    cropReset.hidden = false;
    if (cropManual) cropManual.hidden = true;
    cropLayer.hidden = false;
    drawCrop();
  }

  function drawCrop() {
    if (!crop) return;
    var w = previewEl.width;
    var h = previewEl.height;
    cropLayer.innerHTML = "";
    var box = document.createElement("div");
    box.className = "up-box up-box-crop";
    box.style.left = (crop.x0 / w) * 100 + "%";
    box.style.top = (crop.y0 / h) * 100 + "%";
    box.style.width = ((crop.x1 - crop.x0) / w) * 100 + "%";
    box.style.height = ((crop.y1 - crop.y0) / h) * 100 + "%";
    box.dataset.grab = "move";

    ["nw", "se"].forEach(function (corner) {
      var handle = document.createElement("span");
      handle.className = "up-handle";
      handle.dataset.grab = corner;
      handle.style[corner === "nw" ? "left" : "right"] = "-7px";
      handle.style[corner === "nw" ? "top" : "bottom"] = "-7px";
      box.appendChild(handle);
    });

    cropLayer.appendChild(box);
    cropLayer.hidden = false;
  }

  function pointerPos(event) {
    var rect = previewEl.getBoundingClientRect();
    return {
      x: ((event.clientX - rect.left) / rect.width) * previewEl.width,
      y: ((event.clientY - rect.top) / rect.height) * previewEl.height,
    };
  }

  cropLayer.addEventListener("pointerdown", function (event) {
    if (!crop) return;
    var grab = event.target.dataset && event.target.dataset.grab;
    if (!grab) return;
    event.preventDefault();
    cropLayer.setPointerCapture(event.pointerId);
    var p = pointerPos(event);
    cropDragging = { mode: grab, start: p, origin: { x0: crop.x0, y0: crop.y0, x1: crop.x1, y1: crop.y1 } };
  });

  cropLayer.addEventListener("pointermove", function (event) {
    if (!cropDragging) return;
    var p = pointerPos(event);
    var dx = p.x - cropDragging.start.x;
    var dy = p.y - cropDragging.start.y;
    var o = cropDragging.origin;
    var w = previewEl.width;
    var h = previewEl.height;
    var next = { x0: o.x0, y0: o.y0, x1: o.x1, y1: o.y1 };

    if (cropDragging.mode === "move") {
      dx = Math.max(-o.x0, Math.min(w - 1 - o.x1, dx));
      dy = Math.max(-o.y0, Math.min(h - 1 - o.y1, dy));
      next.x0 = o.x0 + dx;
      next.x1 = o.x1 + dx;
      next.y0 = o.y0 + dy;
      next.y1 = o.y1 + dy;
    } else if (cropDragging.mode === "nw") {
      next.x0 = Math.max(0, Math.min(o.x1 - 40, o.x0 + dx));
      next.y0 = Math.max(0, Math.min(o.y1 - 20, o.y0 + dy));
    } else {
      next.x1 = Math.min(w - 1, Math.max(o.x0 + 40, o.x1 + dx));
      next.y1 = Math.min(h - 1, Math.max(o.y0 + 20, o.y1 + dy));
    }
    crop = next;
    drawCrop();
  });

  function endDrag() { cropDragging = null; }
  cropLayer.addEventListener("pointerup", endDrag);
  cropLayer.addEventListener("pointercancel", endDrag);

  if (cropManual) {
    cropManual.addEventListener("click", function () {
      if (!lastRes) return;
      offerCrop(lastRes);
    });
  }

  cropApply.addEventListener("click", function () {
    if (!crop) return;
    analyse(crop);
  });

  cropReset.addEventListener("click", function () {
    crop = null;
    analyse(null);
  });

  // ---- wiring -------------------------------------------------------------

  pickButton.addEventListener("click", function () { fileInput.click(); });
  sampleButton.addEventListener("click", function () {
    setStatus("بنحمّل الصورة التجريبية…");
    fetch("sample_strip.png")
      .then(function (r) {
        if (!r.ok) throw new Error("HTTP " + r.status);
        return r.blob();
      })
      .then(function (blob) {
        loadFile(new File([blob], "sample_strip.png", { type: blob.type || "image/png" }));
      })
      .catch(function () {
        setStatus("مش قادر أحمّل الصورة التجريبية. جرّب تختار صورة من جهازك.", "warning");
      });
  });

  fileInput.addEventListener("change", function () {
    if (fileInput.files && fileInput.files[0]) loadFile(fileInput.files[0]);
  });

  ["dragenter", "dragover"].forEach(function (name) {
    dropZone.addEventListener(name, function (event) {
      event.preventDefault();
      dropZone.dataset.drag = "on";
    });
  });

  ["dragleave", "drop"].forEach(function (name) {
    dropZone.addEventListener(name, function (event) {
      event.preventDefault();
      if (name === "dragleave" && dropZone.contains(event.relatedTarget)) return;
      dropZone.removeAttribute("data-drag");
    });
  });

  dropZone.addEventListener("drop", function (event) {
    var files = event.dataTransfer && event.dataTransfer.files;
    if (files && files[0]) loadFile(files[0]);
  });

  // paste a screenshot straight from the clipboard
  document.addEventListener("paste", function (event) {
    var items = event.clipboardData && event.clipboardData.items;
    if (!items) return;
    for (var i = 0; i < items.length; i++) {
      if (items[i].type && /^image\//.test(items[i].type)) {
        var file = items[i].getAsFile();
        if (file) {
          loadFile(file);
          event.preventDefault();
        }
        return;
      }
    }
  });
})();
