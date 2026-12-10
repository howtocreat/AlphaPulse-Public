"use strict";

const $ = (id) => document.getElementById(id);
const color = {up: "#58e4b5", flat: "#ebc474", down: "#f5949f", basket: "#7eaafe", grid: "#2c3847", muted: "#a0aebe"};
const horizonLabels = {"1h": "1 Hour", "1d": "1 Trading Day", "5d": "5 Trading Days"};
const roleLabels = {bull_researcher: "Bull Researcher", bear_risk_officer: "Bear Risk Officer", quant_technician: "Quant Analyst"};
const actionLabels = {PAPER_LONG: "Paper Long", HOLD_CASH: "Hold Cash", PAPER_TRIM: "Trim to Cash", PAPER_EXIT: "Exit to Cash"};
const bucketLabels = {open_hour: "Open Hour", midday: "Midday", last_bar: "Last Bar", post_close_overnight: "Post-close / Overnight"};
const usd = new Intl.NumberFormat("en-US", {style: "currency", currency: "USD"});
const whole = new Intl.NumberFormat("en-US");
const percent = new Intl.NumberFormat("en-US", {style: "percent", minimumFractionDigits: 1, maximumFractionDigits: 1});
const signedPercent = new Intl.NumberFormat("en-US", {style: "percent", signDisplay: "exceptZero",
  minimumFractionDigits: 2, maximumFractionDigits: 2});
const shares = new Intl.NumberFormat("en-US", {maximumFractionDigits: 8});
const clockStyle = {hour: "2-digit", minute: "2-digit", hourCycle: "h23"};
const dateStyle = {month: "short", day: "numeric", year: "numeric"};
const etZone = "America/New_York";
const etTime = new Intl.DateTimeFormat("en-US", {...clockStyle, timeZone: etZone});
const etDateTime = new Intl.DateTimeFormat("en-US", {...dateStyle, ...clockStyle, timeZone: etZone});
const etDateTimeSeconds = new Intl.DateTimeFormat("en-US", {...dateStyle, ...clockStyle, second: "2-digit", timeZone: etZone});
const axisDateTime = new Intl.DateTimeFormat("en-US", {month: "short", day: "numeric", ...clockStyle, timeZone: etZone});
const localTime = new Intl.DateTimeFormat("en-US", clockStyle);
const localDateTime = new Intl.DateTimeFormat("en-US", {...dateStyle, ...clockStyle});
const calendarDate = new Intl.DateTimeFormat("en-US", {...dateStyle, timeZone: "UTC"});
const localZone = localTime.resolvedOptions().timeZone ?? "UTC";
const localZoneLabel = localZone === "Asia/Shanghai" ? "Beijing" : localZone.split("/").at(-1).replaceAll("_", " ");
const transitionLabels = {OPEN: "opens", AFTER_HOURS: "closes", CLOSED: "after-hours ends", PRE_MARKET: "pre-market starts"};
let model = "rules", horizon = "1h", active = "", selectedAt = "", timeline = [];
let overview, score, equityFocus = null, calibrationFocus = null, epoch = 0, lastPhase = "", viewError = "";
let marketClock, clockReceivedAt = 0, clockRequestedAt = -Infinity, clockPending = false;
let loadedCycle = null, resetEpoch = null, traceRequest = 0, startupState;

function element(tag, name, text) {
  const node = document.createElement(tag);
  if (name) node.className = name;
  if (text !== undefined) node.textContent = text;
  return node;
}

function time(value) { return value ? etDateTime.format(new Date(value)) + " ET" : "—"; }
function localTooltip(value) { return localDateTime.format(new Date(value)) + " " + localZoneLabel; }
function timestamp(value, cls = "", seconds = false) {
  const date = new Date(value ?? "");
  if (!value || !Number.isFinite(date.getTime())) return element("span", cls, "—");
  const node = element("time", cls, seconds ? etDateTimeSeconds.format(date) + " ET" : time(value));
  node.dateTime = value;
  node.title = localTooltip(value);
  return node;
}
function pct(value) { return value == null ? "—" : percent.format(value); }
function fixed(value, places = 3) { return value == null ? "—" : value.toFixed(places); }
function intervalText(interval, format) { return interval ? `95% CI ${format(interval[0])} to ${format(interval[1])}` : ""; }
function delta(value) { return value == null ? "—" : (value >= 0 ? "+" : "") + (value * 100).toFixed(1) + " pp"; }
function modelName(name) { return ({rules: "Built-in Rules", climatology: "Climatology", persistence: "Persistence"})[name] ?? name; }

function dualTime(value) {
  const at = new Date(value);
  return etTime.format(at) + " ET (" + localTime.format(at) + " " + localZoneLabel + ")";
}

function countdown(seconds) {
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor(seconds / 60) % 60;
  if (hours >= 24) return Math.floor(hours / 24) + "d " + hours % 24 + "h";
  if (hours) return hours + "h " + minutes + "m";
  return minutes ? minutes + "m" : seconds + "s";
}

function tickMarketClock() {
  if (!marketClock) return;
  const elapsed = performance.now() - clockReceivedAt;
  const remaining = Math.max(0, marketClock.seconds_to_next_transition - Math.floor(elapsed / 1000));
  const {phase, next_transition: next} = marketClock;
  $("market-phase").textContent = phase.replaceAll("_", "-");
  $("market-phase").dataset.phase = phase;
  $("market-transition").textContent = remaining
    ? transitionLabels[next.phase] + " in " + countdown(remaining) + " · " + dualTime(next.at.utc)
    : "Updating session status…";
  $("market-transition").title = time(next.at.utc) + " (" + localTooltip(next.at.utc) + ")";
  $("market-now").textContent = dualTime(Date.parse(marketClock.as_of_utc) + elapsed);
  if (!remaining && performance.now() - clockRequestedAt >= 5000) loadMarketClock();
}

function renderTradingHours() {
  const {bars, is_early_close, is_holiday, holiday_name, session_close, upcoming_exceptions, next_run} = marketClock;
  const banner = $("market-exception");
  banner.hidden = !is_early_close && !is_holiday;
  if (is_holiday) banner.textContent = holiday_name + " · The U.S. equity market is closed today.";
  else if (is_early_close) banner.textContent = "Early close today · The regular session ends at " + dualTime(session_close.utc) + ".";
  const run = $("next-run");
  run.textContent = "Next run: " + (next_run ? time(next_run) : "Manual refresh only");
  run.title = next_run ? localTooltip(next_run) : "";
  $("session-bars").replaceChildren(...(bars.length ? bars.map((bar) => {
    const range = etTime.format(new Date(bar.open.utc)) + "–" + etTime.format(new Date(bar.close.utc)) + " ET";
    const duration = bar.duration_minutes !== 60 ? " · " + bar.duration_minutes + " min" : "";
    const node = element("li", "mono", range + duration);
    node.title = localTooltip(bar.open.utc) + " – " + localTooltip(bar.close.utc);
    return node;
  }) : [element("li", "", "No regular session today")]));
  $("market-upcoming").replaceChildren(...upcoming_exceptions.map((occasion) => {
    const day = calendarDate.format(new Date(occasion.date + "T00:00:00Z"));
    const name = occasion.close ? occasion.name + " at " + etTime.format(new Date(occasion.close.utc)) + " ET" : occasion.name;
    const node = element("li");
    node.append(element("span", "mono", day), element("span", "muted", name));
    if (occasion.close) node.title = localTooltip(occasion.close.utc);
    return node;
  }));
}

async function loadMarketClock() {
  if (clockPending) return;
  clockPending = true;
  clockRequestedAt = performance.now();
  try {
    marketClock = await api("/api/market-clock");
    clockReceivedAt = performance.now();
    renderTradingHours();
    tickMarketClock();
  } catch {
    if (!marketClock) $("market-transition").textContent = "Market clock unavailable";
  } finally {
    clockPending = false;
  }
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  if (!response.ok) {
    let payload;
    try { payload = await response.json(); } catch { payload = {}; }
    throw new Error(typeof payload.detail === "string" ? payload.detail : "Request failed (HTTP " + response.status + ").");
  }
  return response.json();
}

function write(path, method, body) {
  return api(path, {method, headers: {"X-AlphaPulse-Local": "1", "Content-Type": "application/json"},
    body: body === undefined ? undefined : JSON.stringify(body)});
}

function renderStartup(state) {
  startupState = state;
  const toggle = $("startup-toggle");
  toggle.checked = state.enabled;
  toggle.disabled = !state.available || state.conflict;
  $("service-state").textContent = [state.background ? "Background service active" : "Local dashboard active",
    state.scheduler_running ? "Scheduler running" : "Manual refresh"].join(" · ");
  $("service-state").dataset.active = "true";
  $("startup-status").textContent = state.conflict ? "Another installation owns the startup entry" :
    state.available ? (state.enabled ? "Enabled at sign-in" : "Off") : "Available in the default live dashboard";
}

async function loadStartup() {
  try {
    renderStartup(await write("/api/startup", "GET"));
  } catch (error) {
    $("startup-status").textContent = error.message;
  }
}

function sourceLink(item, cls) {
  try {
    const url = new URL(item.url);
    if (url.protocol !== "http:" && url.protocol !== "https:") throw new Error();
    const link = element("a", cls, item.headline);
    link.href = url.href;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    return link;
  } catch {
    return element("span", cls, item.headline);
  }
}

function renderStatus(state) {
  lastPhase = state.phase;
  $("refresh").disabled = state.phase === "running";
  $("cached-refresh").disabled = state.phase === "running";
  const next = overview?.next_run ? `Next run: ${time(overview.next_run)}` : overview?.sample ? "Offline sample data" : "Manual refresh available";
  const result = state.result;
  const warnings = result?.warnings || [];
  $("warnings").hidden = warnings.length === 0;
  $("warning-list").replaceChildren(...warnings.map((warning) => element("li", "", warning)));
  if (viewError) $("status").textContent = viewError;
  else if (state.phase === "running") $("status").textContent = state.mode === "cached" ? "Grading and forecasting from cached data…" : "Refreshing prices, news, and forecasts…";
  else if (state.phase === "failed") $("status").textContent = `${state.error} · ${next}`;
  else if (result) {
    const forecasts = whole.format(result.forecasts) + " new forecasts";
    const graded = whole.format(result.graded) + " graded";
    if (overview?.sample) $("status").textContent = ["Offline sample refreshed", forecasts].join(" · ");
    else if (state.mode === "cached") $("status").textContent = ["Cached only", forecasts, graded, next].join(" · ");
    else if (state.quality === "unavailable") $("status").textContent = ["Data sources unavailable", "Local cache retained", forecasts, graded, next].join(" · ");
    else {
      const summary = state.quality === "partial" ? "Some sources available" : "Refreshed";
      const quotes = whole.format(Object.keys(result.market).length) + " symbols with prices";
      const news = whole.format(result.added_news) + " new articles";
      $("status").textContent = [time(state.at), summary, quotes, news, forecasts, graded, next].join(" · ");
    }
  }
  else $("status").textContent = next;
}

function renderWatch() {
  const rows = overview.symbols.map((item) => {
    const row = element("tr", item.symbol === active ? "active" : "");
    row.dataset.symbol = item.symbol;
    const nameCell = element("td");
    const open = element("button", "ticker-link mono", item.symbol);
    open.type = "button";
    open.setAttribute("aria-pressed", String(item.symbol === active));
    open.addEventListener("click", async () => {
      selectedAt = "";
      active = item.symbol;
      await load();
      $("timeline").scrollIntoView({block: "start"});
    });
    nameCell.append(open);
    if (item.name !== item.symbol) nameCell.append(element("span", "ticker-name", item.name));
    const priceCell = element("td", "mono", item.market ? usd.format(item.market.price) : "—");
    if (item.price_at) priceCell.append(timestamp(item.price_at, "price-time"));
    if (item.market?.gap_pct != null) {
      const gap = item.market.gap_pct;
      priceCell.append(element("span", "price-time", `Overnight gap ${gap >= 0 ? "+" : ""}${gap.toFixed(2)}%`));
    }
    const probabilities = element("td");
    const forecast = item.forecast;
    if (forecast) {
      const bar = element("div", "probbar");
      for (const key of ["up", "flat", "down"]) {
        const part = element("span");
        part.style.width = `${forecast[`prob_${key}`] * 100}%`;
        part.style.backgroundColor = color[key];
        bar.append(part);
      }
      probabilities.append(bar, element("span", "prob-label mono", [forecast.prob_up, forecast.prob_flat, forecast.prob_down].map(pct).join(" / ")));
    } else probabilities.textContent = "—";
    const change = element("td", "mono");
    change.append(element("span", "up", delta(item.delta_up)), document.createTextNode(" / "), element("span", "down", delta(item.delta_down)));
    const news = element("td", "headline");
    news.append(item.headline ? sourceLink(item.headline, "headline") : element("span", "muted", "—"));
    const removeCell = element("td");
    const remove = element("button", "remove", "×");
    remove.type = "button";
    remove.setAttribute("aria-label", `Remove ${item.symbol}`);
    remove.addEventListener("click", async () => {
      remove.disabled = true;
      try {
        await write(`/api/watchlist/${encodeURIComponent(item.symbol)}`, "DELETE");
        $("watch-message").textContent = `Removed ${item.symbol}. Historical records are retained.`;
        await load();
      } catch (error) {
        $("watch-message").textContent = error.message;
        remove.disabled = false;
      }
    });
    removeCell.append(remove);
    row.append(nameCell, priceCell, probabilities, change, news, removeCell);
    return row;
  });
  if (!rows.length) {
    const row = element("tr");
    const cell = element("td", "muted", "Add a U.S. stock symbol to start.");
    cell.colSpan = 6;
    row.append(cell);
    rows.push(row);
  }
  $("watch-rows").replaceChildren(...rows);
}

function renderTimeline() {
  $("timeline-caption").textContent = active ? `${active} · ${modelName(model)} · ${horizonLabels[horizon]}` : "Choose a watchlist symbol and forecast.";
  const filter = $("timeline-filter").value;
  const visible = timeline.filter((item) => filter === "all" ||
    (filter === "settled" ? item.realized_outcome != null : item.inside_range_80 === false));
  const selected = visible.find((item) => item.forecast_at_utc === selectedAt) || visible.at(-1);
  selectedAt = selected?.forecast_at_utc || "";
  $("timeline-points").replaceChildren(...visible.slice().reverse().map((item) => {
    const button = element("button", "tick");
    button.type = "button";
    button.setAttribute("aria-pressed", String(item === selected));
    button.append(timestamp(item.forecast_at_utc, "mono"), element("small", "", "Up " + pct(item.prob_up)));
    button.addEventListener("click", () => {
      selectedAt = item.forecast_at_utc;
      renderTimeline();
      $("timeline-points").querySelector('[aria-pressed="true"]')?.focus({preventScroll: true});
    });
    return button;
  }));
  if (!selected) {
    const message = filter === "all" ? "No forecasts for this symbol. Forecasts require a completed regular-session price bar." :
      filter === "settled" ? "No settled forecasts in this view." : "No settled forecasts outside the 80% range in this view.";
    $("evidence").replaceChildren(element("p", "muted", message));
    return;
  }
  renderForecast($("evidence"), selected, timeline[timeline.indexOf(selected) - 1]);
}

function renderForecast(container, selected, previous) {
  const detail = selected.details;
  const heading = element("h3");
  heading.append(timestamp(selected.forecast_at_utc), " · ", actionLabels[selected.paper_action]);
  const probabilities = element("p", "", `Up ${pct(selected.prob_up)} · Flat ${pct(selected.prob_flat)} · Down ${pct(selected.prob_down)}`);
  const change = previous ? [element("p", "muted", `Change from previous · Up ${pct(previous.prob_up)} → ${pct(selected.prob_up)} (${delta(selected.prob_up - previous.prob_up)}) · Down ${pct(previous.prob_down)} → ${pct(selected.prob_down)} (${delta(selected.prob_down - previous.prob_down)})`)] : [];
  const result = selected.realized_price == null ? "Pending" : `Observed price ${usd.format(selected.realized_price)} · Brier ${fixed(selected.brier_score)}`;
  const baseline = detail.model === "climatology" || detail.model === "persistence";
  const interval = detail.interval_coverage == null ? "Projected range" :
    `${Math.round(detail.interval_coverage * 100)}% ${baseline ? "reference" : "prediction"} interval`;
  const range = element("p", "muted", `${interval} ${detail.return_low_pct.toFixed(2)}% to ${detail.return_high_pct.toFixed(2)}% · Flat band ±${detail.flat_band_pct.toFixed(2)}% · Due `);
  range.append(timestamp(detail.due_at_utc), " · ", result);
  const settlement = [];
  if (selected.settled_return_pct != null) {
    const observed = element("p", "", `Actual return ${signedPercent.format(selected.settled_return_pct / 100)}`);
    if (selected.inside_range_80 != null) {
      const inside = selected.inside_range_80;
      observed.append(" ", element("span", `result-badge ${inside ? "up" : "down"}`,
        inside ? "Inside 80% range" : "Outside 80% range"));
    }
    settlement.push(observed);
  }
  const roles = element("div", "roles");
  for (const role of selected.opinions) {
    const block = element("div", "role");
    const citations = role.cited_ids.map((id) => id + 1).join(", ");
    const poolWeight = detail.role_weights?.[role.role];
    const weightText = poolWeight == null ? "" : ` · Pool weight ${pct(poolWeight)}`;
    block.append(element("strong", "", roleLabels[role.role]), element("p", "", role.thesis),
      element("p", "muted", `Up ${pct(role.prob_up)} · Flat ${pct(role.prob_flat)} · Down ${pct(role.prob_down)}${weightText} · Evidence ${citations}`));
    roles.append(block);
  }
  const citationsFor = (forecast) => forecast.opinions.length ? forecast.opinions.flatMap((role) => role.cited_ids) : [0];
  const cited = [...new Set(citationsFor(selected))].sort((a, b) => a - b);
  const evidenceKey = (item) => item?.category === "price_volume" ? item.headline : item?.url || item?.headline;
  const priorKeys = new Set(previous ? citationsFor(previous)
    .map((id) => evidenceKey(previous.details.evidence[id])) : []);
  const links = element("ol");
  for (const index of cited) {
    const item = detail.evidence[index];
    if (!item) continue;
    const li = element("li");
    li.value = index + 1;
    const citation = element("span", "muted", " · " + item.source);
    if (item.freshness_tag) {
      citation.append(" · Published ");
      if (!item.published_at_utc || item.published_precision === "observed") {
        citation.append("—");
      } else if (item.published_precision === "date") {
        citation.append(new Intl.DateTimeFormat("en-US", {...dateStyle, timeZone: etZone})
          .format(new Date(item.published_at_utc)) + " ET (filing date only)");
      } else {
        citation.append(timestamp(item.published_at_utc, "", true));
      }
    }
    citation.append(" · Captured ");
    citation.append(timestamp(item.captured_at_utc, "", Boolean(item.freshness_tag)));
    if (item.freshness_tag) {
      const lag = item.ingest_delay_minutes;
      if (lag != null) citation.append(` (${fixed(lag, 1)} min delay)`);
      const move = item.move_since_publish_pct;
      const quality = {fresh_pre_move: "Limited price move", partially_priced_in: "Price already moved",
        post_cutoff_next_cycle: "After reference close"}[item.freshness_tag];
      citation.append(` · Move since publish ${move == null ? "—" : (move >= 0 ? "+" : "") + move.toFixed(2) + "%"}`);
      if (quality) citation.append(` · ${quality}`);
    }
    li.append(sourceLink(item, ""), citation);
    if (previous && !priorKeys.has(evidenceKey(item))) li.append(element("span", "up", " · New citation"));
    links.append(li);
  }
  const explanation = baseline ? element("p", "muted", selected.summary_rationale) : roles;
  const fit = [];
  if (detail.temperature_fitted_at_utc) {
    const note = element("p", "muted", `Temperature ${fixed(detail.temperature, 2)} · Fitted through `);
    note.append(timestamp(detail.temperature_fitted_at_utc));
    fit.push(note);
  }
  container.replaceChildren(heading, probabilities, ...change, range, ...settlement, ...fit, explanation, links);
}

function prepare(canvas) {
  const width = canvas.clientWidth, height = canvas.clientHeight;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = width * dpr;
  canvas.height = height * dpr;
  const context = canvas.getContext("2d");
  context.scale(dpr, dpr);
  context.font = "11px system-ui, sans-serif";
  return {context, width, height};
}

function message(context, width, height, value) {
  context.fillStyle = color.muted;
  context.textAlign = "center";
  context.fillText(value, width / 2, height / 2);
}

function line(context, x1, y1, x2, y2, stroke) {
  context.strokeStyle = stroke;
  context.beginPath();
  context.moveTo(x1, y1);
  context.lineTo(x2, y2);
  context.stroke();
}

function drawEquity() {
  const {context, width, height} = prepare($("equity-chart"));
  const equity = score?.equity;
  const points = equity?.points || [];
  if (points.length < 2) {
    message(context, width, height, "Waiting for a complete price interval");
    $("equity-readout").textContent = "";
    return;
  }
  const series = [["paper", color.up], ["basket", color.basket], ["benchmark", color.flat]];
  const normalized = (value) => (value / equity.initial_cash - 1) * 100;
  const values = points.flatMap((point) => series.map(([key]) => normalized(point[key])));
  const min = Math.min(...values) - .25, max = Math.max(...values) + .25;
  const start = 46, end = width - 12, top = 13, bottom = height - 24;
  const x = (index) => start + (end - start) * index / (points.length - 1);
  const y = (value) => bottom - (bottom - top) * (value - min) / (max - min);
  for (let step = 0; step <= 4; step++) {
    const value = min + (max - min) * step / 4;
    line(context, start, y(value), end, y(value), color.grid);
    context.fillStyle = color.muted;
    context.textAlign = "right";
    context.fillText(`${value.toFixed(1)}%`, start - 7, y(value) + 4);
  }
  for (const [key, stroke] of series) {
    context.beginPath();
    context.strokeStyle = stroke;
    context.lineWidth = key === "paper" ? 2.4 : 1.5;
    points.forEach((point, index) => context.lineTo(x(index), y(normalized(point[key]))));
    context.stroke();
  }
  context.lineWidth = 1;
  context.fillStyle = color.muted;
  context.textAlign = "left";
  context.fillText(axisDateTime.format(new Date(points[0].at)) + " ET", start, bottom + 17);
  context.textAlign = "right";
  context.fillText(axisDateTime.format(new Date(points.at(-1).at)) + " ET", end, bottom + 17);
  const index = equityFocus === null ? points.length - 1 : Math.max(0, Math.min(points.length - 1, equityFocus));
  if (equityFocus !== null) line(context, x(index), top, x(index), bottom, color.muted);
  const point = points[index];
  $("equity-readout").replaceChildren(timestamp(point.at),
    ` · Paper ${pct(normalized(point.paper) / 100)} · Equal-weight ${pct(normalized(point.basket) / 100)} · ${equity.benchmark} ${pct(normalized(point.benchmark) / 100)}`);
}

function selectedEvaluation() {
  return score?.calibration.find((row) => row.horizon === horizon);
}

function calibrationAxes(width, height) {
  return {x: (value) => 36 + (width - 52) * value, y: (value) => height - 25 - (height - 37) * value};
}

function drawCalibration() {
  const {context, width, height} = prepare($("calibration-chart"));
  const current = selectedEvaluation();
  const bins = current?.bins || [];
  if (!bins.length) {
    message(context, width, height, "Waiting for graded forecasts");
    $("calibration-readout").textContent = "";
    return;
  }
  const {x, y} = calibrationAxes(width, height);
  for (const step of [0, 0.25, 0.5, 0.75, 1]) {
    line(context, x(0), y(step), x(1), y(step), color.grid);
    line(context, x(step), y(0), x(step), y(1), color.grid);
    context.fillStyle = color.muted;
    context.textAlign = "right";
    context.fillText(`${step * 100}%`, x(0) - 6, y(step) + 3);
    context.textAlign = "center";
    context.fillText(`${step * 100}%`, x(step), y(0) + 17);
  }
  context.setLineDash([4, 4]);
  line(context, x(0), y(0), x(1), y(1), color.muted);
  context.setLineDash([]);
  bins.forEach((bin, index) => {
    context.fillStyle = color[bin.outcome.toLowerCase()];
    context.beginPath();
    context.arc(x(bin.mean_probability), y(bin.observed_rate), Math.min(8, 3 + Math.sqrt(bin.samples) / 2), 0, 2 * Math.PI);
    context.fill();
    if (index === calibrationFocus) {
      context.strokeStyle = "#e7edf4";
      context.lineWidth = 2;
      context.stroke();
    }
  });
  const focused = bins[calibrationFocus];
  $("calibration-readout").textContent = focused
    ? `${focused.outcome} · Predicted ${pct(focused.mean_probability)} · Observed ${pct(focused.observed_rate)} · n = ${whole.format(focused.samples)}`
    : `${whole.format(current.settled)} graded · Predicted probability (x) and observed rate (y) · Diagonal marks perfect calibration`;
}

function gradedCell(row) {
  const cell = element("td", "", whole.format(row.settled));
  if (row.status === "insufficient_sample") cell.append(element("small", "score-note sample-note", "Insufficient sample"));
  return cell;
}

function skillCell(skill, metric) {
  const cell = element("td", "", pct(skill[metric]));
  const note = element("small", "score-note", `n = ${whole.format(skill.samples)}`);
  if (skill.status === "insufficient_sample") {
    note.classList.add("sample-note");
    note.textContent += " · Insufficient sample";
  }
  cell.append(note);
  return cell;
}

function scoreCells(row) {
  return [gradedCell(row), element("td", "", fixed(row.mean_brier)), element("td", "", fixed(row.mean_rps)),
    element("td", "", fixed(row.mean_log_loss)), element("td", "", pct(row.interval.coverage))];
}

function renderComparison(current) {
  $("comparison-horizon").textContent = horizonLabels[horizon];
  $("comparison-rows").replaceChildren(...score.comparison.filter((row) => row.horizon === horizon).map((row) => {
    const tr = element("tr", row.model === model ? "active" : "");
    tr.append(element("td", "", modelName(row.model)), ...scoreCells(row),
      skillCell(row.vs_climatology, "bss"), skillCell(row.vs_climatology, "rps_skill"), skillCell(row.vs_persistence, "rps_skill"));
    return tr;
  }));
  const groups = current?.breakdowns;
  $("breakdown-rows").replaceChildren(...[...(groups?.symbol || []), ...(groups?.time_bucket || [])].map((row) => {
    const tr = element("tr");
    tr.append(element("td", "", row.symbol ?? bucketLabels[row.time_bucket]), ...scoreCells(row));
    return tr;
  }));
  $("reliability-rows").replaceChildren(...(current?.bins || []).map((bin) => {
    const tr = element("tr");
    tr.append(element("td", bin.outcome.toLowerCase(), bin.outcome),
      element("td", "", pct(bin.mean_probability)), element("td", "", pct(bin.observed_rate)),
      element("td", "", whole.format(bin.samples)));
    return tr;
  }));
}

function monetary(value) { return value == null ? "—" : usd.format(value); }
function pnlColor(value) { return value > 0 ? "up" : value < 0 ? "down" : ""; }

function showPnl(id, value, format) {
  const field = $(id);
  field.textContent = format(value);
  field.classList.toggle("up", value > 0);
  field.classList.toggle("down", value < 0);
}

function tableRows(id, rows, columns, empty) {
  if (!rows.length) {
    const row = element("tr");
    const cell = element("td", "muted", empty);
    cell.colSpan = columns;
    row.append(cell);
    rows.push(row);
  }
  $(id).replaceChildren(...rows);
}

async function openTradeTrace(fill) {
  const request = ++traceRequest;
  const dialog = $("trade-trace-dialog");
  const evidence = $("trade-trace-evidence");
  $("trade-trace-title").textContent = `${fill.symbol} · Trade Forecast Trace`;
  evidence.replaceChildren(element("p", "muted", "Loading forecast evidence…"));
  dialog.showModal();
  try {
    const forecast = await api(`/api/portfolio/trades/${fill.forecast_id}/trace`);
    if (request === traceRequest && dialog.open) {
      $("trade-trace-title").textContent = `${fill.symbol} · ${modelName(forecast.details.model)} Forecast Trace`;
      renderForecast(evidence, forecast);
    }
  } catch (error) {
    if (request === traceRequest && dialog.open) evidence.replaceChildren(element("p", "muted", error.message));
  }
}

function renderAttribution(id, rows, empty) {
  $(id).replaceChildren(...(rows.length ? rows.slice(0, 4).map((row) => {
    const item = element("li");
    item.title = `Realized ${monetary(row.realized_pnl)} · Unrealized ${monetary(row.unrealized_pnl)}`;
    item.append(element("span", "", row.symbol), element("strong", pnlColor(row.total_pnl), monetary(row.total_pnl)));
    return item;
  }) : [element("li", "muted", empty)]));
}

function renderDesk(equity) {
  const summary = equity.summary, perf = summary.performance;
  $("desk-account").replaceChildren(`${modelName(equity.model)} · Started `, timestamp(equity.started_at_utc));
  $("new-paper-account").disabled = false;
  $("stat-equity").textContent = monetary(summary.equity);
  $("stat-return").textContent = `Initial cash ${monetary(equity.initial_cash)}`;
  $("desk-cash").textContent = monetary(summary.cash);
  $("desk-invested").textContent = monetary(summary.invested);
  showPnl("desk-pnl", summary.pnl, monetary);
  $("desk-pnl-percent").textContent = pct(summary.return_pct);
  $("desk-alpha-label").textContent = `Alpha vs ${equity.benchmark}`;
  showPnl("desk-alpha", summary.alpha, delta);
  $("paper-sharpe").textContent = fixed(perf.sharpe, 2);
  $("paper-drawdown").textContent = pct(perf.max_drawdown);
  $("paper-hit-rate").textContent = pct(perf.hit_rate);
  $("desk-closed-count").textContent = perf.closed_trades ? `${whole.format(perf.closed_trades)} closing fills` : "No closing fills";

  tableRows("arena-rows", equity.arena.map((account) => {
    const row = element("tr", account.model === equity.model ? "active" : "");
    const select = element("button", "ticker-link", modelName(account.model));
    select.type = "button";
    select.addEventListener("click", () => {
      $("model").value = account.model;
      $("model").dispatchEvent(new Event("change"));
    });
    const name = element("td");
    name.append(select);
    row.append(name, element("td", "", monetary(account.equity)), element("td", pnlColor(account.pnl), monetary(account.pnl)),
      element("td", pnlColor(account.return_pct), pct(account.return_pct)), element("td", pnlColor(account.alpha), delta(account.alpha)),
      element("td", "", whole.format(account.performance.trades)), element("td", "", "—"),
      element("td", "", pct(account.performance.max_drawdown)));
    return row;
  }), 8, "Waiting for model accounts");
  window.dispatchEvent(new Event("alphapulse:arena"));

  tableRows("holding-rows", equity.holdings.map((holding) => {
    const row = element("tr");
    const price = element("td", "", monetary(holding.price));
    price.title = time(holding.price_at) + " · " + localTooltip(holding.price_at);
    row.append(element("td", "", holding.symbol), element("td", "", shares.format(holding.shares)),
      element("td", "", monetary(holding.avg_cost)), price, element("td", "", monetary(holding.market_value)),
      element("td", "", pct(holding.weight)), element("td", pnlColor(holding.unrealized_pnl), monetary(holding.unrealized_pnl)));
    return row;
  }), 7, "No open positions");
  renderAttribution("desk-contributors", equity.attribution.filter((row) => row.total_pnl > 0), "No positive contributions");
  renderAttribution("desk-detractors", equity.attribution.filter((row) => row.total_pnl < 0).reverse(), "No negative contributions");

  const stats = [`${whole.format(perf.trades)} fills`];
  if (perf.bars) stats.push(`Turnover ${pct(perf.turnover)}`);
  if (equity.missed_signals) stats.push(`${whole.format(equity.missed_signals)} signals without an execution quote`);
  $("blotter-context").textContent = stats.join(" · ");
  $("blotter-slippage").textContent = `${equity.slippage_bps} bps per side`;
  tableRows("blotter-rows", equity.trades.map((fill) => {
    const row = element("tr");
    const executed = element("td");
    executed.append(timestamp(fill.at, "mono"));
    const trace = element("td");
    const button = element("button", "secondary trace-button", "View Forecast");
    button.type = "button";
    button.addEventListener("click", () => openTradeTrace(fill));
    trace.append(button);
    row.append(executed, element("td", "", fill.symbol), element("td", fill.side === "BUY" ? "up" : "down", fill.action),
      element("td", "", fill.side), element("td", "", shares.format(fill.shares)), element("td", "", monetary(fill.price)),
      element("td", "", monetary(fill.amount)), element("td", "", monetary(fill.slippage_cost)),
      element("td", pnlColor(fill.realized_pnl), monetary(fill.realized_pnl)), trace);
    return row;
  }), 10, "Waiting for an eligible paper signal and its next opening price");

  $("benchmark").textContent = equity.benchmark;
  $("chart-date").replaceChildren(...(summary.as_of ? [timestamp(summary.as_of)] : []));
  $("equity-info").textContent = equity.gaps ? "Last available marks carry through missing prices" :
    "Cumulative price returns from the same starting point";
  drawEquity();
}

function renderScore() {
  const current = selectedEvaluation();
  const skill = current?.vs_climatology;
  const interval = current?.interval;
  $("stat-brier").textContent = fixed(current?.mean_brier);
  $("stat-brier-ci").textContent = intervalText(current?.brier_ci, fixed) || "Range 0–2 · Lower is better";
  $("stat-rps").textContent = fixed(current?.mean_rps);
  $("stat-rps-ci").textContent = intervalText(current?.rps_ci, fixed) || "Range 0–1 · Lower is better";
  $("stat-bss").textContent = pct(skill?.bss);
  $("stat-bss-ci").textContent = skill?.samples
    ? [intervalText(skill.bss_ci, pct) || "CI unavailable", `n = ${whole.format(skill.samples)}`,
      ...(skill.status === "insufficient_sample" ? ["Insufficient sample"] : [])].join(" · ")
    : "Waiting for matched forecasts";
  $("stat-bss-ci").classList.toggle("sample-note", skill?.status === "insufficient_sample");
  $("stat-coverage").textContent = pct(interval?.coverage);
  $("stat-coverage-n").textContent = interval?.samples
    ? `n = ${whole.format(interval.samples)}${interval.status === "insufficient_sample" ? " · Insufficient sample" : ""}`
    : "Waiting for graded intervals";
  $("stat-scored").textContent = current ? whole.format(current.settled) + " / " + whole.format(current.settled + current.pending) : "—";
  const smallSample = current?.status === "insufficient_sample";
  $("stat-scope").textContent = `${modelName(model)} · ${horizonLabels[horizon]}${smallSample ? " · Insufficient sample" : ""}`;
  $("stat-scope").classList.toggle("sample-note", smallSample);
  $("accuracy").textContent = current?.accuracy != null ? `Accuracy ${pct(current.accuracy)}` : "";
  renderComparison(current);
  renderDesk(score.equity);
  drawCalibration();
}

async function load() {
  const request = ++epoch;
  const query = new URLSearchParams({model, horizon});
  try {
    const [nextOverview, nextScore] = await Promise.all([api(`/api/overview?${query}`), api(`/api/scoreboard?${query}`)]);
    if (request !== epoch) return;
    overview = nextOverview;
    score = nextScore;
    if (overview.refresh.phase === "finished") loadedCycle = overview.refresh.at;
    viewError = "";
    if (!overview.symbols.some((item) => item.symbol === active)) {
      active = overview.symbols[0]?.symbol || "";
      selectedAt = "";
    }
    $("model").replaceChildren(...overview.models.map((value) => {
      const option = element("option", "", modelName(value));
      option.value = value;
      return option;
    }));
    $("model").value = model;
    $("model").disabled = overview.models.length <= 1;
    $("model").title = overview.models.length <= 1 ? "Only the built-in rules model has forecasts" : "";
    $("mode").textContent = overview.sample ? "Offline Sample · Paper Trading Only" : "Paper Trading Only";
    $("mode").parentElement.classList.toggle("sample", overview.sample);
    $("cached-refresh").hidden = overview.sample;
    $("version").textContent = `v${overview.version}`;
    $("stat-symbols").textContent = whole.format(overview.symbols.length);
    $("stat-quotes").textContent = whole.format(overview.symbols.filter((item) => item.market).length) + " symbols have prices";
    renderStatus(overview.refresh);
    renderWatch();
    renderScore();
    window.dispatchEvent(new CustomEvent("alphapulse:trading-context", {detail: {
      symbols: [...overview.symbols.map((row) => row.symbol), overview.benchmark], model, horizon
    }}));
    const records = active ? await api(`/api/timeline/${encodeURIComponent(active)}?${query}`) : [];
    if (request !== epoch) return;
    timeline = records;
    renderTimeline();
  } catch (error) {
    if (request === epoch) {
      viewError = error.message;
      $("status").textContent = viewError;
    }
  }
}

$("watch-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const ticker = $("ticker");
  const button = event.submitter;
  if (button) button.disabled = true;
  try {
    const result = await write("/api/watchlist", "POST", {symbol: ticker.value});
    $("watch-message").textContent = `Added ${result.symbol}.`;
    ticker.value = "";
    await load();
  } catch (error) {
    $("watch-message").textContent = error.message;
  } finally {
    if (button) button.disabled = false;
  }
});

$("startup-toggle").addEventListener("change", async (event) => {
  const toggle = event.currentTarget;
  toggle.disabled = true;
  try {
    renderStartup(await write("/api/startup", "PUT", {enabled: toggle.checked}));
  } catch (error) {
    if (startupState) renderStartup(startupState);
    $("startup-status").textContent = error.message;
  }
});

$("new-paper-account").addEventListener("click", () => {
  resetEpoch = score.equity.epoch_id;
  $("paper-initial-cash").value = score.equity.initial_cash;
  $("paper-reset-status").textContent = "";
  $("paper-account-dialog").showModal();
});

$("paper-account-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = event.submitter;
  if (button) button.disabled = true;
  try {
    await write("/api/portfolio/reset", "POST", {epoch_id: resetEpoch, initial_cash_usd: $("paper-initial-cash").valueAsNumber});
    $("paper-account-dialog").close();
    equityFocus = null;
    await load();
  } catch (error) {
    $("paper-reset-status").textContent = error.message;
  } finally {
    if (button) button.disabled = false;
  }
});

$("model").addEventListener("change", (event) => {
  model = event.target.value; selectedAt = ""; equityFocus = null; calibrationFocus = null; load();
});
$("horizon").addEventListener("change", (event) => {
  horizon = event.target.value; selectedAt = ""; calibrationFocus = null; load();
});
$("timeline-filter").addEventListener("change", renderTimeline);
async function requestRefresh(mode) {
  $("refresh").disabled = true;
  $("cached-refresh").disabled = true;
  try {
    const state = await write(mode === "cached" ? "/api/refresh?mode=cached" : "/api/refresh", "POST");
    renderStatus(state);
    if (state.phase === "finished") await load();
  } catch (error) {
    $("status").textContent = error.message;
    $("refresh").disabled = false;
    $("cached-refresh").disabled = false;
  }
}
$("refresh").addEventListener("click", () => requestRefresh("full"));
$("cached-refresh").addEventListener("click", () => requestRefresh("cached"));
const equityChart = $("equity-chart");
equityChart.addEventListener("pointermove", (event) => {
  const points = score?.equity.points || [];
  if (points.length < 2) return;
  equityFocus = Math.round((event.offsetX - 46) / (equityChart.clientWidth - 58) * (points.length - 1));
  drawEquity();
});
equityChart.addEventListener("pointerleave", () => { equityFocus = null; drawEquity(); });
equityChart.addEventListener("keydown", (event) => {
  const points = score?.equity.points || [];
  if (points.length < 2 || !["ArrowLeft", "ArrowRight"].includes(event.key)) return;
  event.preventDefault();
  equityFocus = Math.max(0, Math.min(points.length - 1, (equityFocus ?? points.length - 1) + (event.key === "ArrowLeft" ? -1 : 1)));
  drawEquity();
});
const calibrationChart = $("calibration-chart");
calibrationChart.addEventListener("pointermove", (event) => {
  const {x, y} = calibrationAxes(calibrationChart.clientWidth, calibrationChart.clientHeight);
  const bins = selectedEvaluation()?.bins || [];
  let closest = null, distance = 13;
  bins.forEach((bin, index) => {
    const gap = Math.hypot(event.offsetX - x(bin.mean_probability), event.offsetY - y(bin.observed_rate));
    if (gap < distance) { closest = index; distance = gap; }
  });
  if (closest !== calibrationFocus) { calibrationFocus = closest; drawCalibration(); }
});
calibrationChart.addEventListener("pointerleave", () => { calibrationFocus = null; drawCalibration(); });
calibrationChart.addEventListener("keydown", (event) => {
  const bins = selectedEvaluation()?.bins || [];
  if (!bins.length || !["ArrowLeft", "ArrowRight"].includes(event.key)) return;
  event.preventDefault();
  const step = event.key === "ArrowLeft" ? -1 : 1;
  calibrationFocus = calibrationFocus === null ? 0 : (calibrationFocus + step + bins.length) % bins.length;
  drawCalibration();
});
const charts = new ResizeObserver(() => { drawEquity(); drawCalibration(); });
charts.observe(equityChart.parentElement);
charts.observe(calibrationChart.parentElement);
setInterval(async () => {
  try {
    const state = await api("/api/status");
    const changed = lastPhase !== state.phase;
    renderStatus(state);
    if (changed && state.phase === "running") loadMarketClock();
    if (viewError || (state.phase === "finished" && state.at !== loadedCycle)) await load();
  } catch (error) { $("status").textContent = error.message; }
}, 3000);
setInterval(async () => {
  if (!score) return;
  const request = epoch;
  try {
    const paper = await api(`/api/portfolio?${new URLSearchParams({model})}`);
    if (request === epoch && (paper.epoch_id !== score.equity.epoch_id || paper.summary.as_of !== score.equity.summary.as_of ||
      paper.arena.length !== score.equity.arena.length)) {
      score.equity = paper;
      renderDesk(paper);
    }
  } catch (error) { $("status").textContent = error.message; }
}, 30000);
setInterval(tickMarketClock, 1000);
setInterval(loadMarketClock, 30000);
loadMarketClock();
loadStartup();
load();
