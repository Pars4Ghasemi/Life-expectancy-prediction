import { predict } from "./predict.js";
import { fromPosition, toPosition } from "./scale.js";

const $ = (id) => document.getElementById(id);
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
const GROUPS = { health: "Health", economy: "Economy", social: "Social" };
// Direction guesses used only to make presets and random countries look plausible.
const HARMFUL = /mortal|death|hiv|aids|thin|measles|malnutr/i;
const NEUTRAL = /alcohol|bmi|population|^year /i;
// Related indicators share one random draw so that random countries stay coherent.
const LINKED = [/infant|under.five/i, /thinness/i, /diphtheria|polio|hepatitis/i];
const PRESETS = [
  ["Utopia (allegedly)", { health: 0.93, economy: 0.9, social: 0.93 }],
  ["Perfectly average", { health: 0.5, economy: 0.5, social: 0.5 }],
  ["Bookworms on a budget", { health: 0.6, economy: 0.2, social: 0.92 }],
  ["Gold-plated, no doctors", { health: 0.2, economy: 0.95, social: 0.45 }],
  ["A very rough decade", { health: 0.08, economy: 0.1, social: 0.1 }],
];
const MOODS = [
  [55, "grim", "Dr. Bones has put down his tea. This country needs clinics, clean water and a plan."],
  [65, "worried", "Hmm. The doctor prescribes vaccines, teachers and fewer meetings about meetings."],
  [75, "content", "Respectable! Dr. Bones is having a quiet cup of tea. It goes straight through."],
  [Infinity, "party", "Magnificent! The doctor is dancing. Business is terrible for skeletons here."],
];

let meta, localModel, useApi = false, request = 0, shown = 0, frame = 0, timer = 0;
const fields = new Map();

async function getJson(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return response.json();
}

const loadLocal = async () => (localModel ??= await getJson("model.json"));

async function loadMeta() {
  try {
    const data = await getJson("api/meta", { signal: AbortSignal.timeout(4000) });
    useApi = true;
    return data;
  } catch {
    return loadLocal();
  }
}

async function infer(values) {
  if (useApi) {
    try {
      const features = Object.fromEntries(meta.features.map((f, i) => [f.key, values[i]]));
      const data = await getJson("api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ features }),
        signal: AbortSignal.timeout(6000),
      });
      return data.prediction;
    } catch (error) {
      await loadLocal().catch(() => { throw error; });
      useApi = false;
      showMode();
    }
  }
  return predict(await loadLocal(), values);
}

const showMode = () => {
  $("mode").textContent = useApi ? "Diagnosis by API server." : "Diagnosis in your browser.";
};

const clamp = (value, lo, hi) => Math.min(hi, Math.max(lo, value));

const tidy = (feature, value) =>
  feature.integer ? Math.round(value) : Number(value.toPrecision(4));

function moveSlider({ feature, range }, value) {
  range.value = Math.round(toPosition(feature.quantiles, value) * range.max);
  range.setAttribute("aria-valuetext", String(value));
}

function element(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

function buildForm() {
  const names = [...new Set([...Object.keys(GROUPS), ...meta.features.map((f) => f.group)])];
  for (const group of names) {
    const members = meta.features.filter((f) => f.group === group);
    if (!members.length) continue;
    const box = element("fieldset", {}, element("legend", { textContent: GROUPS[group] ?? group }));
    for (const f of members) {
      const id = `f${fields.size}`;
      const unit = f.unit ? ` (${f.unit})` : "";
      // The slider holds a quantile position; the number box holds the real value.
      const range = element("input", { type: "range", min: 0, max: 1000, step: 1 });
      range.setAttribute("aria-label", `${f.label}${unit} slider`);
      const number = element("input", {
        type: "number", id, min: f.min, max: f.max, step: "any", placeholder: "unknown",
      });
      range.addEventListener("input", () => {
        number.value = tidy(f, fromPosition(f.quantiles, range.value / range.max));
        range.setAttribute("aria-valuetext", number.value);
        range.classList.remove("unknown");
        schedule();
      });
      number.addEventListener("input", () => {
        range.classList.toggle("unknown", number.value === "");
        if (number.value !== "") moveSlider({ feature: f, range }, Number(number.value));
        schedule();
      });
      number.addEventListener("change", () => {
        if (number.value === "") return;
        number.value = clamp(Number(number.value), f.min, f.max);
        moveSlider({ feature: f, range }, Number(number.value));
        schedule();
      });
      fields.set(f.key, { feature: f, range, number });
      box.append(element("div", { className: "field" },
        element("label", { htmlFor: id, textContent: f.label + unit }), number, range));
    }
    $("form").append(box);
  }
}

function setValues(valueFor) {
  for (const field of fields.values()) {
    field.number.value = tidy(field.feature, valueFor(field.feature));
    moveSlider(field, Number(field.number.value));
    field.range.classList.remove("unknown");
  }
}

function applyLevels(levels, jitter = 0) {
  const draws = new Map();
  setValues((f) => {
    const text = `${f.key} ${f.source} ${f.label}`;
    const group = LINKED.find((pattern) => pattern.test(text)) ?? f.key;
    if (!draws.has(group)) draws.set(group, Math.random() - 0.5);
    let q = clamp((levels[f.group] ?? 0.5) + draws.get(group) * jitter, 0.02, 0.98);
    if (NEUTRAL.test(text)) q = jitter ? 0.5 + draws.get(group) * 0.6 : 0.5;
    else if (HARMFUL.test(text)) q = 1 - q;
    return fromPosition(f.quantiles, q);
  });
  // Infant deaths are a subset of under-five deaths.
  const infant = fields.get("infant_deaths"), underFive = fields.get("under_five_deaths");
  if (infant && underFive && Number(infant.number.value) > Number(underFive.number.value)) {
    infant.number.value = underFive.number.value;
    moveSlider(infant, Number(infant.number.value));
  }
  update(true);
}

function schedule() {
  clearTimeout(timer);
  timer = setTimeout(() => update(false), 150);
}

async function update(dramatic) {
  clearTimeout(timer);
  const mine = ++request;
  const values = meta.features.map((f) => {
    const raw = fields.get(f.key).number.value;
    return raw === "" || !Number.isFinite(Number(raw)) ? null : Number(raw);
  });
  $("result").setAttribute("aria-busy", "true");
  try {
    // A short theatrical pause on button presses so the doctor can "consult the chart".
    const pause = new Promise((done) => setTimeout(done, dramatic && !calm ? 450 : 0));
    const [years] = await Promise.all([infer(values), pause]);
    if (mine !== request) return;
    if (!Number.isFinite(years)) throw new Error("non-finite prediction");
    show(years);
  } catch (error) {
    if (mine !== request) return;
    fail(error);
  }
  $("result").setAttribute("aria-busy", "false");
}

function show(years) {
  const [, mood, verdict] = MOODS.find(([limit]) => years < limit);
  $("bones").dataset.mood = mood;
  $("verdict").textContent = verdict;
  $("announce").textContent = `Predicted life expectancy ${years.toFixed(1)} years. ${verdict}`;
  cancelAnimationFrame(frame);
  const from = shown || years - 12;
  const start = performance.now();
  const tick = (now) => {
    const t = calm ? 1 : clamp((now - start) / 700, 0, 1);
    shown = from + (years - from) * (1 - (1 - t) ** 3);
    $("years").textContent = shown.toFixed(1);
    if (t < 1) frame = requestAnimationFrame(tick);
  };
  tick(start);
}

function fail(error) {
  console.error(error);
  cancelAnimationFrame(frame);
  shown = 0;
  $("years").textContent = "--";
  $("bones").dataset.mood = "worried";
  $("verdict").textContent = "Dr. Bones lost the chart: no model could be reached. Try reloading.";
  $("announce").textContent = $("verdict").textContent;
}

function showAccuracy() {
  const holdout = meta.metrics?.holdout;
  const model = holdout?.hgb?.mae, mean = holdout?.mean?.mae;
  if (!Number.isFinite(model) || !Number.isFinite(mean)) {
    $("accuracy").textContent = "Accuracy figures are not available for this model.";
    return;
  }
  const countries = meta.n_holdout_countries ? `${meta.n_holdout_countries} ` : "";
  $("accuracy").textContent =
    `On ${countries}countries held out from training, this model is off by ${model.toFixed(2)} ` +
    `years on average (MAE). Always guessing the mean is off by ${mean.toFixed(2)} years.`;
}

async function start() {
  try {
    meta = await loadMeta();
    buildForm();
  } catch (error) {
    $("form-skeleton").hidden = true;
    $("accuracy").textContent = "Accuracy figures are not available.";
    fail(error);
    $("result").setAttribute("aria-busy", "false");
    return;
  }
  showMode();
  showAccuracy();
  setValues((f) => f.median);
  for (const [name, levels] of PRESETS) {
    const button = element("button", { type: "button", textContent: name });
    button.addEventListener("click", () => applyLevels(levels));
    $("presets").append(button);
  }
  $("random").addEventListener("click", () => {
    const wealth = Math.random();
    const near = () => wealth * 0.7 + Math.random() * 0.3;
    applyLevels({ health: near(), economy: near(), social: near() }, 0.35);
  });
  $("random").disabled = false;
  $("form").addEventListener("submit", (event) => event.preventDefault());
  $("form-skeleton").hidden = true;
  $("form").hidden = false;
  update(true);
}

start();
