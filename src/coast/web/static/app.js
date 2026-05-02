function getUiText(path, fallback) {
  const root = window.COAST_WEB_UI || {};
  return path.reduce((value, key) => (value && value[key] !== undefined ? value[key] : undefined), root) || fallback;
}

function normalizeLocale(value) {
  const locale = String(value || "").toLowerCase();
  if (locale.startsWith("en")) {
    return "en";
  }
  if (locale.startsWith("zh")) {
    return "zh";
  }
  return "";
}

function getPreferredLocale() {
  try {
    return window.localStorage ? normalizeLocale(window.localStorage.getItem("coast-web-locale")) : "";
  } catch {
    return "";
  }
}

function setPreferredLocale(locale) {
  try {
    if (window.localStorage) {
      window.localStorage.setItem("coast-web-locale", normalizeLocale(locale));
    }
  } catch {
    return;
  }
}

function attachLanguagePreference() {
  const currentLocale = normalizeLocale(document.documentElement.dataset.locale || window.COAST_WEB_LOCALE);
  const url = new URL(window.location.href);
  const explicitLocale = normalizeLocale(url.searchParams.get("lang"));
  const preferredLocale = getPreferredLocale();

  if (!explicitLocale && preferredLocale && preferredLocale !== currentLocale) {
    url.searchParams.set("lang", preferredLocale);
    window.location.replace(url.toString());
    return;
  }

  if (explicitLocale) {
    setPreferredLocale(explicitLocale);
  }

  document.querySelectorAll("[data-language-option]").forEach((link) => {
    link.addEventListener("click", () => {
      const locale = link.dataset.language;
      if (locale) {
        setPreferredLocale(locale);
      }
    });
  });
}

function attachRunSelection() {
  const rows = Array.from(document.querySelectorAll("[data-run-row]"));
  const panel = document.querySelector("[data-selected-panel]");
  if (!rows.length || !panel) {
    return;
  }

  const fields = {
    title: panel.querySelector("[data-selected-title]"),
    status: panel.querySelector("[data-selected-status]"),
    statusText: panel.querySelector("[data-selected-status-text]"),
    progress: panel.querySelector("[data-selected-progress]"),
    cache: panel.querySelector("[data-selected-cache]"),
    failures: panel.querySelector("[data-selected-failures]"),
    metrics: panel.querySelector("[data-selected-metrics]"),
    health: panel.querySelector("[data-selected-health]"),
    issues: panel.querySelector("[data-selected-issues]"),
  };

  function updatePanel(row) {
    rows.forEach((item) => item.classList.toggle("is-selected", item === row));
    fields.title.textContent = `${row.dataset.experiment} / ${row.dataset.runId}`;
    fields.status.textContent = row.dataset.statusLabel;
    fields.status.className = `status-badge ${row.dataset.statusClass}`;
    fields.statusText.textContent = row.dataset.statusLabel;
    fields.progress.textContent = row.dataset.progress;
    fields.cache.textContent = row.dataset.cache;
    fields.failures.textContent = row.dataset.failures;
    fields.metrics.textContent = row.dataset.metrics;
    fields.health.textContent = row.dataset.health;
    fields.issues.innerHTML = "";

    const issues = JSON.parse(row.dataset.issues || "[]");
    if (!issues.length) {
      const item = document.createElement("li");
      item.textContent = getUiText(["summary", "no_validation_issues"], "No validation issues recorded.");
      fields.issues.appendChild(item);
      return;
    }
    issues.forEach((issue) => {
      const item = document.createElement("li");
      item.textContent = issue;
      fields.issues.appendChild(item);
    });
  }

  rows.forEach((row) => {
    row.addEventListener("click", () => updatePanel(row));
    row.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        updatePanel(row);
      }
    });
  });

  updatePanel(rows.find((row) => row.classList.contains("is-selected")) || rows[0]);
}

function attachFilterToggle() {
  const trigger = document.querySelector("[data-filter-toggle]");
  const body = document.querySelector("[data-filter-body]");
  if (!trigger || !body) {
    return;
  }
  trigger.addEventListener("click", () => {
    const expanded = trigger.getAttribute("aria-expanded") === "true";
    trigger.setAttribute("aria-expanded", String(!expanded));
    body.toggleAttribute("hidden", expanded);
  });
}

document.addEventListener("DOMContentLoaded", () => {
  attachLanguagePreference();
  attachRunSelection();
  attachFilterToggle();
});
