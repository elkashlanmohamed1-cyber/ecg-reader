/* ==========================================================================
   نموذج بيقرا الـ ECG — page logic
   Plain JavaScript, no build step and no libraries.

   The model (data/model.js) is a tiny 365 -> 256 -> 128 -> 5 dense network.
   The demo records (data/demo.js) come from the MIT-BIH arrhythmia database.
   Everything runs in the browser; nothing is sent anywhere.
   ========================================================================== */

(function () {
  "use strict";

  var model = window.ECG_MODEL;
  var records = window.ECG_DEMO;

  var classes = model.classes; // ["F", "N", "Q", "S", "V"]

  var CLASS_NAMES = {
    N: "طبيعية",
    S: "فوق بطينية (S)",
    V: "بطينية مبكرة PVC",
    F: "اندماج",
    Q: "غير معروفة أو منظّمة",
  };

  // One-line description shown under the record buttons.
  var RECORD_NOTES = {
    233: "نبضات PVC كتيرة",
    100: "نبضات مبكرة من الأذين",
    221: "نبضات PVC وإيقاع متغير",
    228: "نبضات PVC ونبضات من الأذين",
    210: "نبضات مبكرة مختلطة",
    232: "نبضات أذين مبكرة وتوقفات",
    214: "نبضات PVC واندماج",
  };

  var WINDOW_SECONDS = 5; // each button shows five seconds of the record

  // Plot geometry (the SVG is stretched to the container width).
  var PLOT_W = 500;
  var PLOT_H = 200;
  var PLOT_PAD_TOP = 50;

  // ---- the model ----------------------------------------------------------

  // Dense layers with ReLU between them and softmax at the end.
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
      a = l < W.length - 1 ? out.map(function (v) { return v > 0 ? v : 0; }) : out;
    }
    var m = Math.max.apply(null, a);
    var e = a.map(function (v) { return Math.exp(v - m); });
    var s = e.reduce(function (p, c) { return p + c; }, 0);
    return e.map(function (v) { return v / s; });
  }

  // ---- state --------------------------------------------------------------

  var recordId = records[0].id;
  var windowIndex = 0;
  var selectedBeat = null;

  var record = null;
  var predictions = []; // probability vector per beat
  var predictedLabels = []; // winning class per beat

  // ---- elements -----------------------------------------------------------

  var recordRow = document.getElementById("record-choice");
  var windowRow = document.getElementById("window-choice");
  var noteEl = document.getElementById("record-note");
  var plotEl = document.getElementById("ecg-box");
  var summaryEl = document.getElementById("summary-facts");
  var beatGroup = document.getElementById("beat-group");
  var beatBody = document.getElementById("beat-body");

  // ---- helpers ------------------------------------------------------------

  function predict() {
    record = records.filter(function (r) { return r.id === recordId; })[0];
    predictions = record.beats.map(function (b) { return forward(b.x); });
    predictedLabels = predictions.map(function (p) {
      return classes[p.indexOf(Math.max.apply(null, p))];
    });
  }

  function factsHTML(items) {
    return items
      .map(function (it) {
        return "<div><dt>" + it.label + "</dt><dd><bdi>" + it.value + "</bdi></dd></div>";
      })
      .join("");
  }

  // ---- renderers ----------------------------------------------------------

  function renderNote() {
    var note = RECORD_NOTES[record.id] || record.name;
    noteEl.textContent = "تسجيل " + record.id + ": " + note + ".";
  }

  function renderSummary() {
    var agree = 0;
    var countTrue = {};
    var countPred = {};

    record.beats.forEach(function (b, i) {
      if (b.y === predictedLabels[i]) agree++;
      countTrue[b.y] = (countTrue[b.y] || 0) + 1;
      countPred[predictedLabels[i]] = (countPred[predictedLabels[i]] || 0) + 1;
    });

    var total = record.beats.length;
    var items = [
      { label: "عدد النبضات", value: String(total) },
      {
        label: "متطابق مع الدكتور",
        value: agree + " من " + total + " (" + Math.round((agree / total) * 100) + "%)",
      },
    ];

    classes.forEach(function (c) {
      if (!countTrue[c] && !countPred[c]) return;
      items.push({
        label: CLASS_NAMES[c],
        value: "الدكتور " + (countTrue[c] || 0) + "، النموذج " + (countPred[c] || 0),
      });
    });

    summaryEl.innerHTML = factsHTML(items);
  }

  function renderPlot() {
    var from = windowIndex * WINDOW_SECONDS;
    var seg = record.sig.slice(from * record.fs, (from + WINDOW_SECONDS) * record.fs);

    var lo = Math.min.apply(null, seg);
    var hi = Math.max.apply(null, seg);

    function px(i) { return (i / (seg.length - 1)) * PLOT_W; }
    function py(v) {
      return PLOT_H - 14 - ((v - lo) / (hi - lo || 1)) * (PLOT_H - PLOT_PAD_TOP - 14);
    }

    var path = seg
      .map(function (v, i) {
        return (i ? "L" : "M") + px(i).toFixed(1) + "," + py(v).toFixed(1);
      })
      .join("");

    var marks = "";
    record.beats.forEach(function (b, i) {
      if (b.t < from || b.t >= from + WINDOW_SECONDS) return;
      var x = ((b.t - from) / WINDOW_SECONDS) * PLOT_W;
      var ok = b.y === predictedLabels[i];
      var active = selectedBeat === i;
      marks +=
        '<g class="ecg-beat" data-index="' + i + '" role="button" tabindex="0">' +
        '<rect x="' + (x - 16) + '" y="0" width="32" height="' + PLOT_H + '" fill="transparent"></rect>' +
        (active
          ? '<rect x="' + (x - 16) + '" y="4" width="32" height="' + (PLOT_H - 8) + '" fill="var(--ds-raised)"></rect>'
          : "") +
        '<circle cx="' + x + '" cy="20" r="14" fill="none" stroke="' +
        (ok ? "var(--ds-teal)" : "var(--ds-ink)") +
        '" stroke-width="1.5"' + (ok ? "" : ' stroke-dasharray="3 2"') + "></circle>" +
        '<text x="' + x + '" y="26" text-anchor="middle" font-size="17" font-weight="600" fill="' +
        (ok ? "var(--ds-teal)" : "var(--ds-ink)") +
        '">' + predictedLabels[i] + "</text>" +
        "</g>";
    });

    plotEl.innerHTML =
      '<svg viewBox="0 0 ' + PLOT_W + " " + PLOT_H +
      '" role="img" aria-label="رسم إشارة ECG مع حرف الفئة المتوقعة فوق كل نبضة">' +
      '<path d="' + path + '" fill="none" stroke="var(--ds-ink)" stroke-width="1.2"></path>' +
      marks +
      "</svg>";
  }

  function renderBeat() {
    if (selectedBeat === null) {
      beatGroup.hidden = true;
      beatBody.innerHTML = "";
      return;
    }

    var beat = record.beats[selectedBeat];
    var probs = predictions[selectedBeat];

    var miniPath = beat.x
      .slice(0, 180)
      .map(function (v, i) {
        return (i ? "L" : "M") + ((i / 179) * 300).toFixed(1) + "," + (60 - v * 18).toFixed(1);
      })
      .join("");

    var items = [
      { label: "الوقت", value: beat.t.toFixed(1) + " ثانية" },
      { label: "تشخيص الدكتور", value: CLASS_NAMES[beat.y] },
      { label: "قرار النموذج", value: CLASS_NAMES[predictedLabels[selectedBeat]] },
    ];

    classes.forEach(function (c, k) {
      items.push({ label: "احتمال " + c, value: (probs[k] * 100).toFixed(1) + "%" });
    });

    beatBody.innerHTML =
      '<div class="ecg-mini" dir="ltr">' +
      '<svg viewBox="0 0 300 120" role="img" aria-label="شكل النبضة المختارة">' +
      '<path d="' + miniPath + '" fill="none" stroke="var(--ds-ink)" stroke-width="1.5"></path>' +
      "</svg></div>" +
      '<dl class="file-facts">' + factsHTML(items) + "</dl>";

    beatGroup.hidden = false;
  }

  function render() {
    predict();
    renderNote();
    renderSummary();
    renderPlot();
    renderBeat();
  }

  // ---- interactions -------------------------------------------------------

  function press(row, value) {
    Array.prototype.forEach.call(row.children, function (btn) {
      btn.setAttribute("aria-pressed", btn.dataset.value === value ? "true" : "false");
    });
  }

  recordRow.addEventListener("click", function (event) {
    var btn = event.target.closest("button");
    if (!btn) return;
    recordId = btn.dataset.value;
    windowIndex = 0;
    selectedBeat = null;
    press(recordRow, recordId);
    press(windowRow, "0");
    render();
  });

  windowRow.addEventListener("click", function (event) {
    var btn = event.target.closest("button");
    if (!btn) return;
    windowIndex = Number(btn.dataset.value);
    selectedBeat = null;
    press(windowRow, btn.dataset.value);
    renderPlot();
    renderBeat();
  });

  function pickBeat(node) {
    var index = Number(node.dataset.index);
    selectedBeat = selectedBeat === index ? null : index;
    renderPlot();
    renderBeat();
  }

  plotEl.addEventListener("click", function (event) {
    var node = event.target.closest(".ecg-beat");
    if (node) pickBeat(node);
  });

  plotEl.addEventListener("keydown", function (event) {
    if (event.key !== "Enter" && event.key !== " ") return;
    var node = event.target.closest(".ecg-beat");
    if (!node) return;
    event.preventDefault();
    pickBeat(node);
  });

  // ---- go -----------------------------------------------------------------

  render();
})();
