const get = id => document.getElementById(id);
const names = {
  severe_toxicity: "Severe toxicity",
  insult_harassment: "Insult or harassment",
  threat_violence: "Threat or violence",
  spam_scam: "Spam or scam",
  self_harm: "Self-harm",
  sensitive_topic: "Sensitive topic",
  calibrated_image_head: "Calibrated image model",
};
const label = name => names[name] ?? name.charAt(0).toUpperCase() + name.slice(1);
let mode = "text";
let pending = false;
let previewUrl;

function element(tag, value, className) {
  const node = document.createElement(tag);
  node.textContent = value;
  if (className) node.className = className;
  return node;
}

for (const button of document.querySelectorAll(".mode")) {
  button.addEventListener("click", () => {
    if (pending) return;
    mode = button.dataset.mode;
    for (const other of document.querySelectorAll(".mode")) {
      const active = other === button;
      other.classList.toggle("selected", active);
      other.setAttribute("aria-pressed", active);
    }
    get("text-fields").hidden = mode !== "text";
    get("image-fields").hidden = mode !== "image";
    get("submit").textContent = "Moderate " + mode;
    get("error").textContent = "";
  });
}

function updateCount() {
  get("count").textContent = get("text").value.length + " / 4096";
}
get("text").addEventListener("input", updateCount);
get("example").addEventListener("click", () => {
  get("text").value = "Congratulations! You won a free prize. Claim your reward today at https://example.com.";
  updateCount();
  get("text").focus();
});
get("file").addEventListener("change", () => {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  const file = get("file").files[0];
  get("preview").hidden = !file;
  if (file) {
    previewUrl = URL.createObjectURL(file);
    get("preview").src = previewUrl;
  } else {
    get("preview").removeAttribute("src");
  }
});

function details(title, value) {
  const node = document.createElement("details");
  node.append(element("summary", title), element("pre", value));
  return node;
}

function render(result) {
  get("empty").hidden = true;
  get("latency").textContent = result.latency_ms.toFixed(1) + " ms";
  const container = get("result");
  container.replaceChildren(element("div", label(result.action), "status " + result.action));
  if (result.triggered_categories.length) {
    container.append(element("p", "Triggered: " + result.triggered_categories.map(label).join(", "), "reason"));
  }
  if (result.provisional_categories.length) {
    container.append(element("p", "Zero-shot signals: " + result.provisional_categories.map(label).join(", "), "reason"));
  }
  if (result.unavailable_checks.length) {
    container.append(element("p", "Unavailable: " + result.unavailable_checks.map(label).join(", "), "reason"));
  }
  const scores = element("div", "", "score-list");
  for (const [category, evidence] of Object.entries(result.scores).sort((a, b) => b[1].score - a[1].score)) {
    const row = element("div", "", "score-row" + (evidence.enabled ? "" : " disabled"));
    const meter = document.createElement("meter");
    meter.min = 0;
    meter.max = 1;
    meter.value = evidence.score;
    const title = label(category) + (evidence.enabled ? "" : " (off)");
    meter.setAttribute("aria-label", title);
    row.append(element("span", title), meter, element("span", evidence.score.toFixed(2)));
    scores.append(row);
  }
  container.append(scores);
  if (result.ocr?.text) container.append(details("Extracted text", result.ocr.text));
  if (Object.keys(result.explanations).length) {
    const explanations = Object.entries(result.explanations);
    const flagged = explanations.filter(([category]) => result.triggered_categories.includes(category));
    const visible = flagged.length ? flagged : explanations.slice(0, 2);
    const lines = visible.map(([category, explanation]) =>
      label(category) + "\n" + explanation.features.map(item =>
        item.feature.replace(/^(text__|handmade__|word__|char__)+/g, "") + "  " + item.contribution.toFixed(3)
      ).join("\n"));
    container.append(details("Text contributions", lines.join("\n\n")));
  }
  container.append(details("JSON response", JSON.stringify(result, null, 2)));
}

get("form").addEventListener("submit", async event => {
  event.preventDefault();
  const error = get("error");
  error.textContent = "";
  const headers = {};
  if (get("key").value) headers["X-API-Key"] = get("key").value;
  if (!get("policy-field").hidden) headers["X-Demo-Policy"] = get("policy").value;
  let body;
  if (mode === "text") {
    const text = get("text").value;
    if (!text.trim()) { error.textContent = "Enter a message."; return; }
    headers["Content-Type"] = "application/json";
    body = JSON.stringify({text, explain: get("explain").checked});
  } else {
    const file = get("file").files[0];
    if (!file) { error.textContent = "Choose an image."; return; }
    if (file.size > 10 * 1024 * 1024) { error.textContent = "Choose an image up to 10 MiB."; return; }
    body = new FormData();
    body.append("file", file);
    body.append("explain", String(get("explain").checked));
  }
  pending = true;
  const submit = get("submit");
  submit.disabled = true;
  submit.textContent = "Checking…";
  try {
    const response = await fetch("/v1/moderate/" + mode, {method: "POST", headers, body});
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || "Moderation failed.");
    render(result);
  } catch (issue) {
    error.textContent = issue.message;
  } finally {
    pending = false;
    submit.disabled = false;
    submit.textContent = "Moderate " + mode;
  }
});

fetch("/health").then(response => response.json()).then(health => {
  get("key-field").hidden = !health.auth_required;
  get("policy-field").hidden = health.auth_required;
  if (health.demo_policies.length) {
    get("policy").replaceChildren(...health.demo_policies.map(name => new Option(label(name), name)));
    get("policy").value = "default";
  }
  const components = health.components;
  get("health").textContent = "Toxicity: " + components.toxicity + " · Image: " +
    components.image.replace("_", " ") + " · OCR: " + components.ocr;
}).catch(() => { get("health").textContent = "Service status unavailable."; });
