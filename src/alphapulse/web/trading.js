"use strict";

const manualCanvas = $("market-chart");
const beijingFormat = new Intl.DateTimeFormat("en-US", {...dateStyle, ...clockStyle, timeZone: "Asia/Shanghai"});
const candleDate = new Intl.DateTimeFormat("en-US", {month: "short", day: "numeric", timeZone: etZone});
const simPrice = new Intl.NumberFormat("en-US", {style: "currency", currency: "USD", maximumFractionDigits: 4});
const simOrderNames = {MARKET: "Market", MOO: "Market on Open", LIMIT: "Limit"};
let manualContext, simAccount, activeSimAccount, simChart, simChartKey, simClockAt = 0;
let accountRequest = 0, chartRequest = 0, previewRequest = 0, previewTimer, submitting = false;
let simStart = 0, simCount = 0, simFocus = null, simPlot = null, pendingOrderKey;

function simTime(value) {
  if (!value) return "—";
  const local = localTooltip(value);
  return time(value) + " · " + local + (localZone === "Asia/Shanghai" ? "" : " · " + beijingFormat.format(new Date(value)) + " Beijing");
}

function simSessionTick() {
  if (!activeSimAccount) return;
  const m = activeSimAccount.market;
  const labels = {OPEN: "Regular session open", PRE_MARKET: "Pre-market", AFTER_HOURS: "After-hours", CLOSED: "Market closed"};
  let text = m.holiday_name || (m.closed_reason === "closed for the weekend" ? "Market closed for the weekend" : labels[m.phase]);
  if (m.is_early_close) text += " · Early close " + etTime.format(new Date(m.session_close.utc)) + " ET";
  $("sim-clock").textContent = text;
  $("sim-clock").dataset.phase = m.phase;
  const target = m.phase === "OPEN" ? m.session_close.utc : m.next_session_open.utc;
  const wait = Math.max(0, Math.ceil((Date.parse(target) - Date.parse(m.as_of_utc) - performance.now() + simClockAt) / 1000));
  $("sim-next-open").textContent = (m.phase === "OPEN" ? "Regular close" : "Next regular open")
    + " in " + countdown(wait) + " · " + simTime(target);
}

function simCells(values) {
  const row = element("tr");
  row.append(...values.map((value) => {
    const cell = element("td");
    if (value instanceof Node) cell.append(value);
    else cell.textContent = value;
    return cell;
  }));
  return row;
}

function simOrderLabel(order) {
  return `#${order.id} · ${order.side === "BUY" ? "Buy" : "Sell"} ${order.symbol} · ${simOrderNames[order.kind]}`;
}

function simOrderSize(order) {
  return order.unit === "usd" ? monetary(order.size) : shares.format(order.size) + " shares";
}

function renderManualArena() {
  $("sim-arena-row")?.remove();
  const a = activeSimAccount;
  if (!a) return;
  const link = element("a", "ticker-link", "You (Manual Sim)");
  link.href = "#my-desk";
  const row = simCells([link, monetary(a.equity), monetary(a.equity - a.initial_cash), pct(a.return_pct), "—",
    whole.format(a.fills.length), monetary(a.fees), pct(a.max_drawdown)]);
  row.id = "sim-arena-row";
  row.title = "Manual season started " + time(a.started_at_utc);
  $("arena-rows").append(row);
}

function renderSimAccount(a) {
  $("sim-mode").textContent = a.sample ? "Offline sample · Synthetic prices and paper orders" : "Personal paper account · USD";
  $("sim-equity").textContent = monetary(a.equity);
  $("sim-return").textContent = pct(a.return_pct) + " since season start";
  for (const field of ["settled", "unsettled", "reserved"]) $("sim-" + field).textContent = monetary(a[field + "_cash"]);
  showPnl("sim-realized", a.realized_pnl, monetary);
  showPnl("sim-unrealized", a.unrealized_pnl, monetary);
  $("sim-costs").textContent = monetary(a.fees) + " / " + monetary(a.slippage);
  $("sim-dd").textContent = pct(a.max_drawdown);
  $("sim-buying-power").textContent = monetary(activeSimAccount.buying_power) + " buying power";
  const season = $("sim-season");
  season.replaceChildren(...a.seasons.map((item) => {
    const option = element("option", "", `Season ${item.id} · ${item.ended_at_utc ? "Archived" : "Active"}`);
    option.value = item.id;
    return option;
  }));
  season.disabled = false;
  season.value = a.id;
  const t = a.terms;
  $("sim-terms").textContent = "Season " + a.id + " · "
    + (t.fee_plan === "us_zero_commission" ? "$0 commission" : "$0.005/share commission, $1 minimum, 1% cap")
    + " · " + t.slippage_bps + " bps per side · Sell fees: $0.000166/share TAF ($8.30 cap) and $"
    + t.sec_per_million + " SEC per $1 million.";
  $("sim-reset-submit").disabled = Boolean(a.ended_at_utc);
  const open = a.orders.filter((order) => order.status === "OPEN");
  $("sim-open-count").textContent = open.length ? "(" + open.length + ")" : "";
  tableRows("sim-open-rows", open.map((order) => {
    const cancel = element("button", "secondary", "Cancel");
    cancel.type = "button";
    cancel.setAttribute("aria-label", `Cancel order ${order.id}`);
    cancel.addEventListener("click", () => cancelManualOrder(order, cancel));
    const hold = order.side === "BUY" ? monetary(order.reserved_cash) : shares.format(order.reserved_shares) + " shares";
    const note = order.kind === "LIMIT" ? " · " + simPrice.format(order.limit_price) + " · " + order.tif : "";
    return simCells([simOrderLabel(order) + note, simOrderSize(order), timestamp(order.eligible_at_utc), hold, cancel]);
  }), 5, "No open orders");
  tableRows("sim-position-rows", a.positions.map((position) => {
    const price = element("span", "", simPrice.format(position.mark));
    price.title = simTime(position.mark_at_utc);
    const available = shares.format(position.available_shares)
      + (position.release_date ? " · Locked through " + position.release_date + " ET settlement" : "");
    return simCells([position.symbol, shares.format(position.shares), simPrice.format(position.avg_cost), price,
      monetary(position.value), monetary(position.unrealized_pnl), monetary(position.realized_pnl),
      monetary(position.fees) + " / " + monetary(position.slippage), available]);
  }), 9, "No open positions");
  $("sim-settlement-rows").replaceChildren(...a.settlements.map((row) => element("li", "",
    `Order #${row.order_id} · ${monetary(row.remaining_cash)} of ${monetary(row.original_cash)} remains · Settles ${row.settle_date} ET`)));
  tableRows("sim-history-rows", a.orders.map((order) => simCells([timestamp(order.created_at_utc),
    simOrderLabel(order), simOrderSize(order), order.limit_price ? simPrice.format(order.limit_price) : "—",
    order.status, order.reason ?? "—"])), 6, "No orders yet");
  tableRows("sim-fill-rows", a.fills.map((fill) => {
    const execution = timestamp(fill.executed_at_utc);
    execution.title = simTime(fill.executed_at_utc) + " · " + fill.source + " · Received " + simTime(fill.captured_at_utc);
    return simCells([execution, `#${fill.order_id} · ${fill.side} ${fill.symbol}`, shares.format(fill.shares), simPrice.format(fill.price),
      monetary(fill.gross), monetary(fill.slippage), monetary(fill.commission), monetary(fill.taf), monetary(fill.sec),
      monetary(fill.cash), fill.side === "SELL" ? monetary(fill.realized_pnl) : "—", fill.settle_date || fill.release_date || "—"]);
  }), 12, "No fills yet");
  renderManualArena();
  simSessionTick();
}

function updateSimSymbols() {
  if (!manualContext) return;
  const menu = $("sim-symbol");
  const selected = menu.value;
  const symbols = [...new Set([...manualContext.symbols, ...(activeSimAccount?.positions ?? []).map((row) => row.symbol),
    ...(activeSimAccount?.orders ?? []).map((row) => row.symbol)])];
  menu.replaceChildren(...symbols.map((symbol) => {
    const option = element("option", "", symbol);
    option.value = symbol;
    return option;
  }));
  if (symbols.includes(selected)) menu.value = selected;
  menu.disabled = !symbols.length;
}

async function loadManualAccount(season = null, quiet = false) {
  const request = ++accountRequest;
  try {
    const active = await api("/api/sim/account");
    const selected = season && Number(season) !== active.id ? await api("/api/sim/account?season=" + season) : active;
    if (request !== accountRequest) return;
    const refetch = !activeSimAccount || activeSimAccount.id !== active.id
      || activeSimAccount.fills.length !== active.fills.length;
    if (!activeSimAccount && active.market.phase !== "OPEN") $("sim-kind").value = "MOO";
    activeSimAccount = active;
    simAccount = selected;
    simClockAt = performance.now();
    renderSimAccount(selected);
    updateSimSymbols();
    if (refetch && manualContext) loadManualChart();
    if (!quiet || refetch) queuePreview();
  } catch (error) {
    if (request === accountRequest) $("sim-order-status").textContent = error.message;
  }
}

function syncSimTicket() {
  const limit = $("sim-kind").value === "LIMIT";
  $("sim-limit-fields").hidden = !limit;
  $("sim-limit").required = limit;
  $("sim-limit").disabled = !limit;
  const dollars = $("sim-unit").value === "usd";
  $("sim-size").step = $("sim-size").min = dollars ? "0.01" : "0.00000001";
}

function simTicket() {
  if (!activeSimAccount || simAccount?.ended_at_utc || !$("sim-symbol").value || !$("sim-order").checkValidity()) return null;
  const kind = $("sim-kind").value;
  return {account_id: activeSimAccount.id, symbol: $("sim-symbol").value, side: $("sim-side").value, kind,
    tif: kind === "LIMIT" ? $("sim-tif").value : "DAY", unit: $("sim-unit").value, size: $("sim-size").value,
    limit_price: kind === "LIMIT" ? $("sim-limit").value : null};
}

function queuePreview() {
  syncSimTicket();
  clearTimeout(previewTimer);
  const request = ++previewRequest;
  const ticket = simTicket();
  $("sim-submit").disabled = true;
  $("sim-preview-values").replaceChildren();
  if (!ticket) {
    $("sim-preview-message").textContent = simAccount?.ended_at_utc ? "Select the active season to trade."
      : "Enter an order size and any required limit price.";
    return;
  }
  $("sim-preview-message").textContent = "Checking the estimate…";
  previewTimer = setTimeout(async () => {
    try {
      const result = await write("/api/sim/preview", "POST", ticket);
      if (request !== previewRequest) return;
      const t = result.trade;
      const values = t ? [
        ["Reference price", simPrice.format(t.reference_price)],
        ["Estimated fill", shares.format(t.shares) + " × " + simPrice.format(t.price)],
        ["Slippage", monetary(t.slippage)], ["Commission", monetary(t.commission)],
        ["FINRA TAF", monetary(t.taf)], ["SEC fee", monetary(t.sec)],
        [ticket.side === "BUY" ? "Estimated total" : "Estimated proceeds", monetary(t.cash)]
      ] : [];
      if (result.reserved_cash) values.push(["Reserved on submission", monetary(result.reserved_cash)]);
      $("sim-preview-values").replaceChildren(...values.flatMap(([label, value]) => [element("dt", "", label), element("dd", "", value)]));
      const source = result.source
        ? result.source + (ticket.kind !== "LIMIT" ? " · " + simTime(result.price_at_utc) : "")
        : "Size and fees will be calculated when the opening bar arrives.";
      $("sim-preview-message").textContent = source + (result.warning ? " · " + result.warning : "");
      $("sim-submit").disabled = submitting;
    } catch (error) {
      if (request === previewRequest) $("sim-preview-message").textContent = error.message;
    }
  }, 220);
}

async function cancelManualOrder(order, button) {
  button.disabled = true;
  try {
    await write(`/api/sim/orders/${order.id}?account_id=${order.account_id}`, "DELETE");
    $("sim-order-status").textContent = `Order #${order.id} canceled. Its hold was released.`;
  } catch (error) {
    $("sim-order-status").textContent = error.message;
  } finally {
    await loadManualAccount(null, true);
    button.disabled = false;
  }
}

function currentCandles() {
  return simChart?.candles.slice(simStart, simStart + simCount) ?? [];
}

function moveSimWindow(count, start) {
  const length = simChart?.candles.length ?? 0;
  simCount = Math.min(length, Math.max(12, count));
  simStart = Math.min(Math.max(0, length - simCount), Math.max(0, start));
  simFocus = null;
  const pan = $("sim-pan");
  pan.max = length - simCount;
  pan.value = simStart;
  pan.disabled = length <= simCount;
  $("sim-zoom-in").disabled = simCount <= 12;
  $("sim-zoom-out").disabled = simCount >= length;
  drawManualChart();
}

function chartReadout(bar) {
  return simTime(bar.closed_at_utc) + ` · O ${simPrice.format(bar.open)} · H ${simPrice.format(bar.high)} · L ${simPrice.format(bar.low)} · C ${simPrice.format(bar.close)} · ${pct(bar.change_pct)} · Vol ${whole.format(bar.volume)}`
    + (bar.complete ? "" : " · Partial session");
}

function drawManualChart() {
  const {context: ctx, width, height} = prepare(manualCanvas);
  const data = currentCandles();
  const report = $("sim-candle-readout");
  if (!data.length) {
    simPlot = null;
    report.textContent = simChart ? "No candles for this range." : "Waiting for candles…";
    message(ctx, width, height, simChart ? "No chart data" : "Loading chart…");
    return;
  }
  const {avg_cost: basis, forecast_band: forecast} = simChart;
  const first = data[0].opened_at_utc, last = data.at(-1).closed_at_utc;
  const band = $("sim-band").checked && forecast && forecast.reference_at_utc <= last && forecast.due_at_utc >= first ? forecast : null;
  const indicators = [["ma5", "#7eaafe"], ["ma20", "#ebc474"], ["vwap", "#c992ff"]]
    .filter(([key]) => $("sim-" + key).checked && (key !== "vwap" || simChart.interval === "1h"));
  const values = data.flatMap((b) => [b.low, b.high, ...indicators.map(([key]) => b[key]).filter(Number.isFinite)]);
  if (basis != null) values.push(basis);
  if (band) values.push(band.low, band.high);
  const low = Math.min(...values), high = Math.max(...values);
  const padding = Math.max(0.01, (high - low) * 0.07);
  const left = 8, right = Math.max(left + 1, width - 65), top = 12, bottom = height - 77, volBase = height - 24;
  const dx = (right - left) / data.length;
  const x = (index) => left + (index + 0.5) * dx;
  const y = (price) => top + ((high + padding - price) / (high - low + 2 * padding)) * (bottom - top);
  simPlot = {left, right, dx, top, volBase};
  ctx.font = "11px system-ui";
  ctx.fillStyle = color.muted;
  for (let i = 0; i <= 4; i++) {
    const price = low - padding + (high - low + 2 * padding) * i / 4;
    line(ctx, left, y(price), right, y(price), color.grid);
    ctx.fillText(monetary(price), right + 5, y(price) + 4);
  }
  if (band) {
    const starts = data.findIndex((bar) => bar.closed_at_utc >= band.reference_at_utc);
    const ends = data.findLastIndex((bar) => bar.opened_at_utc <= band.due_at_utc);
    ctx.fillStyle = "#7eaafe35";
    ctx.fillRect(left + starts * dx, y(band.high), Math.max(1, (ends - starts + 1) * dx), y(band.low) - y(band.high));
  }
  const isAsia = $("sim-palette").value === "asia";
  const maxVolume = Math.max(1, ...data.map((bar) => bar.volume));
  const candleWidth = Math.min(12, Math.max(1, dx * 0.64));
  const markerMap = new Map();
  for (const marker of simChart.markers) {
    const key = marker.candle_at_utc;
    if (key) markerMap.set(key, [...(markerMap.get(key) ?? []), marker]);
  }
  const eventMap = new Map();
  if ($("sim-events").checked) {
    for (const event of simChart.events) {
      const key = event.candle_at_utc;
      if (key) eventMap.set(key, [...(eventMap.get(key) ?? []), event]);
    }
  }
  const compactVolume = new Intl.NumberFormat("en-US", {notation: "compact", maximumFractionDigits: 1});
  ctx.fillStyle = color.muted;
  ctx.fillText(compactVolume.format(maxVolume), right + 5, bottom + 18);
  line(ctx, left, volBase, right, volBase, color.grid);
  data.forEach((bar, index) => {
    const rising = bar.close >= bar.open;
    const tone = rising !== isAsia ? color.up : color.down;
    const center = x(index);
    line(ctx, center, y(bar.high), center, y(bar.low), tone);
    ctx.fillStyle = tone;
    ctx.fillRect(center - candleWidth / 2, Math.min(y(bar.open), y(bar.close)),
      candleWidth, Math.max(1, Math.abs(y(bar.close) - y(bar.open))));
    ctx.globalAlpha = 0.42;
    const volumeHeight = (volBase - bottom - 12) * bar.volume / maxVolume;
    ctx.fillRect(center - candleWidth / 2, volBase - volumeHeight, candleWidth, volumeHeight);
    ctx.globalAlpha = 1;
  });
  for (const [key, stroke] of indicators) {
    for (let i = 1; i < data.length; i++) {
      const before = data[i - 1], after = data[i];
      if (before[key] != null && after[key] != null && (key !== "vwap" || before.session_date === after.session_date)) {
        line(ctx, x(i - 1), y(before[key]), x(i), y(after[key]), stroke);
      }
    }
  }
  if (basis != null) {
    ctx.setLineDash([5, 4]);
    line(ctx, left, y(basis), right, y(basis), "#c992ff");
    ctx.setLineDash([]);
    ctx.fillStyle = "#d6aaff";
    ctx.fillText("Avg " + monetary(basis), left + 6, Math.max(11, y(basis) - 4));
  }
  const dateStep = Math.max(1, Math.ceil(data.length / Math.max(1, Math.floor((right - left) / 75))));
  let lastEventEdge = 0;
  data.forEach((bar, index) => {
    if (index % dateStep === 0) {
      const label = data.length <= 30 && simChart.interval === "1h" ? etTime.format(new Date(bar.opened_at_utc))
        : candleDate.format(new Date(bar.opened_at_utc));
      ctx.fillStyle = color.muted;
      ctx.fillText(label, Math.max(left, Math.min(right - 36, x(index) - 16)), height - 6);
    }
    const filings = eventMap.get(bar.opened_at_utc);
    if (filings?.length) {
      const label = filings.length === 1 ? filings[0].marker : "SEC";
      const eventX = Math.max(left, Math.min(right - 25, x(index) - 11));
      if (eventX >= lastEventEdge) {
        ctx.fillStyle = "#26364b";
        ctx.fillRect(eventX, bottom + 4, 25, 13);
        ctx.fillStyle = "#b7d5f7";
        ctx.fillText(label, eventX + 2, bottom + 14);
        lastEventEdge = eventX + 27;
      }
    }
    const marks = markerMap.get(bar.opened_at_utc);
    if (!marks?.length) return;
    const buy = marks.some((marker) => marker.side === "BUY");
    const sell = marks.some((marker) => marker.side === "SELL");
    const label = buy && sell ? "B/S" : buy ? "B" : "S";
    const markY = Math.max(top + 5, Math.min(bottom - 9, y(marks.at(-1).price)));
    ctx.fillStyle = "#121b25";
    ctx.fillRect(x(index) - 11, markY - 9, 23, 13);
    ctx.fillStyle = buy ? color.up : color.down;
    ctx.fillText(label, x(index) - 8, markY + 1);
  });
  const focused = simFocus == null ? null : data[simFocus.index];
  if (focused) {
    ctx.setLineDash([3, 3]);
    line(ctx, x(simFocus.index), top, x(simFocus.index), volBase, color.muted);
    const focusY = simFocus.y ?? y(focused.close);
    line(ctx, left, focusY, right, focusY, color.muted);
    ctx.setLineDash([]);
  }
  const lastRead = focused || data.at(-1);
  const marks = markerMap.get(lastRead.opened_at_utc) ?? [];
  const descriptions = (eventMap.get(lastRead.opened_at_utc) ?? []).map((event) =>
    event.title.includes(event.form_type) ? event.title : `${event.form_type} · ${event.title}`);
  report.textContent = chartReadout(lastRead) + marks.map((marker) =>
    ` · ${marker.side === "BUY" ? "B" : "S"} #${marker.order_id} ${simPrice.format(marker.price)}`).join("")
    + descriptions.map((item) => ` · ${item}`).join("");
}

const riskMove = new Intl.NumberFormat("en-US", {style: "percent", signDisplay: "exceptZero",
  minimumFractionDigits: 1, maximumFractionDigits: 1});
const secTimeBeijing = new Intl.DateTimeFormat("en-US", {
  ...dateStyle, ...clockStyle, second: "2-digit", timeZone: "Asia/Shanghai"
});

function renderRiskCard(card) {
  const details = card.interval_80;
  const target = new Date(card.target_close.utc);
  const due = `${time(target)} · ${beijingFormat.format(target)} Beijing`;
  const lines = [element("p", "muted", `${card.symbol} · ${modelName(card.model)} · ` +
    `${details?.expired ? "Past target close" : "Target close"} ${due}`)];
  if (details) {
    const move = `${riskMove.format(details.low_pct / 100)} to ${riskMove.format(details.high_pct / 100)}`;
    const prices = `${usd.format(details.low_usd)} to ${usd.format(details.high_usd)}`;
    lines.push(element("p", "risk-range", `Typical 1-day move range (80% interval): ${move} (${prices})`));
    if (details.expired) lines.push(element("p", "muted", "This range is from the latest saved forecast, whose target has passed."));
  } else {
    lines.push(element("p", "risk-range", "No 1-day move range is available yet."));
  }

  const {live_forward: live, historical_replay: replay, direction} = card;
  let record = `Live forward record: ${whole.format(live.samples)} graded so far.`;
  if (live.samples) record += ` Actual moves landed in their published ranges ${live.hits} out of ${live.samples} times (${pct(live.coverage_80)}).`;
  if (live.status === "insufficient_sample") record += ` Too few grades to assess coverage (minimum ${live.min_samples}).`;
  if (card.sample) record = "Live forward record is unavailable in this synthetic sample.";
  lines.push(element("p", "muted", record));
  const progress = card.forward_post_close;
  lines.push(element("p", "muted forward-progress",
    `Forward 1d post-close progress: ${progress.settled_days} / ${progress.checkpoint_days} trading days`));
  if (replay) {
    const first = calendarDate.format(new Date(replay.first_et_date));
    const last = calendarDate.format(new Date(replay.last_et_date));
    lines.push(element("p", "muted", `${replay.label} (${first} – ${last} ET): ${replay.model_name} ` +
      `ranges contained the actual move ${replay.hits} out of ${replay.samples} times (${pct(replay.coverage_80)}).`));
  } else {
    lines.push(element("p", "muted", "Historical replay benchmark is unavailable for this symbol."));
  }
  const signal = element("p", "muted");
  signal.append(element("span", "risk-signal", direction.status === "weak" ? "Weak directional signal" : "Direction unavailable"),
    document.createTextNode(` ${direction.message}`));
  lines.push(signal);
  const briefSection = element("section", "event-watch event-brief");
  briefSection.append(element("h4", "", "Event Brief"));
  const brief = card.event_brief;
  if (brief) {
    const status = element("p", "muted");
    const level = brief.uncertainty_level;
    status.append(element("span", `result-badge uncertainty-${level}`, `Uncertainty: ${level}`),
      ` · ${brief.source_mode}${brief.model_version ? ` (${brief.model_version})` : ""} · `, timestamp(brief.cutoff_at_utc));
    briefSection.append(element("p", "", brief.plain_english_summary), status);
    if (brief.citations.length) {
      const sources = element("ul", "brief-sources");
      for (const citation of brief.citations) {
        const item = element("li");
        item.append(sourceLink({headline: citation.title, url: citation.url}, ""));
        sources.append(item);
      }
      briefSection.append(sources);
    }
  } else {
    briefSection.append(element("p", "muted", "Refresh to generate the first Event Brief for this symbol."));
  }
  lines.push(briefSection);
  const watch = element("section", "event-watch");
  watch.append(element("h4", "", "Event Watch"));
  const {recent_sec: filings, upcoming_earnings: earnings} = card.event_watch;
  if (!filings.length && !earnings) {
    watch.append(element("p", "muted", "No major SEC filings or scheduled earnings flagged"));
  }
  for (const filing of filings) {
    const row = element("p", "muted");
    const accepted = new Date(filing.published_at_utc);
    const when = filing.published_precision === "date" ? `${filing.filing_et_date} ET (filing date only)` :
      `${etDateTimeSeconds.format(accepted)} ET · ${secTimeBeijing.format(accepted)} Beijing`;
    row.append(sourceLink({headline: filing.title, url: filing.url}, ""), ` · ${when}`);
    watch.append(row);
  }
  if (earnings) {
    const day = earnings.first_et_date === earnings.last_et_date ? earnings.first_et_date :
      `${earnings.first_et_date} to ${earnings.last_et_date}`;
    watch.append(element("p", "", `Upcoming earnings scheduled on ${day} ET — expect wider moves`));
  }
  lines.push(watch);
  $("next-day-risk").replaceChildren(...lines);
}

async function loadRiskCard(symbol, model, request) {
  try {
    const query = new URLSearchParams({model, horizon: "1d"});
    const card = await api(`/api/risk-card/${encodeURIComponent(symbol)}?${query}`);
    if (request === chartRequest) renderRiskCard(card);
  } catch {
    if (request === chartRequest) {
      $("next-day-risk").replaceChildren(element("p", "muted", "The next-day risk card is temporarily unavailable."));
    }
  }
}

async function loadManualChart() {
  const symbol = $("sim-symbol").value;
  if (!manualContext || !symbol) return;
  const query = new URLSearchParams({interval: $("sim-interval").value, range: $("sim-range").value,
    model: manualContext.model, horizon: manualContext.horizon});
  const key = symbol + ":" + query.get("interval") + ":" + query.get("range");
  const request = ++chartRequest;
  $("next-day-risk").replaceChildren(element("p", "muted", `Loading ${symbol} next-day risk…`));
  loadRiskCard(symbol, manualContext.model, request);
  $("sim-vwap").disabled = query.get("interval") !== "1h";
  $("sim-chart-note").textContent = "Loading " + symbol + " chart…";
  try {
    const next = await api(`/api/chart/${encodeURIComponent(symbol)}?${query}`);
    if (request !== chartRequest) return;
    const oldLength = simChart?.candles.length ?? 0;
    const same = simChartKey === key && oldLength > 0;
    const atEnd = simStart + simCount >= oldLength;
    simChart = next;
    simChartKey = key;
    const bars = next.candles.length;
    const count = same && simCount > 0 && simCount < oldLength ? simCount : bars;
    moveSimWindow(count, !same || atEnd ? bars - count : simStart);
    $("sim-quote").textContent = next.quote ? simPrice.format(next.quote.price) : "—";
    $("sim-quote-time").textContent = next.quote ? next.quote.source + " · " + simTime(next.quote.at_utc) : "Quote unavailable";
    const scope = next.sample ? "Synthetic prices" : next.interval === "1h" ? "Stored regular-session bars" : "XNYS daily candles";
    const last = next.candles.at(-1);
    const fillWaiting = next.markers.some((marker) => !marker.candle_at_utc);
    $("sim-chart-note").textContent = [scope, last && !last.complete ? "Latest session is partial" : "",
      fillWaiting ? "A fill has no completed candle yet" : "",
      next.forecast_band ? `${modelName(next.forecast_band.model)} ${next.forecast_band.horizon} range ${pct(next.forecast_band.low_pct / 100)} to ${pct(next.forecast_band.high_pct / 100)}` : ""]
      .filter(Boolean).join(" · ");
  } catch (error) {
    if (request !== chartRequest) return;
    if (key !== simChartKey) {
      simChart = null;
      drawManualChart();
    }
    $("sim-chart-note").textContent = error.message;
    $("sim-quote").textContent = "—";
    $("sim-quote-time").textContent = "Quote unavailable";
  }
}

window.addEventListener("alphapulse:arena", renderManualArena);
window.addEventListener("alphapulse:trading-context", (event) => {
  manualContext = event.detail;
  updateSimSymbols();
  loadManualChart();
});
new ResizeObserver(drawManualChart).observe(manualCanvas);
$("sim-season").addEventListener("change", () => loadManualAccount($("sim-season").value));
for (const id of ["sim-symbol", "sim-interval", "sim-range"]) $(id).addEventListener("change", () => {
  if (id === "sim-symbol") queuePreview();
  loadManualChart();
});
for (const id of ["sim-ma5", "sim-ma20", "sim-vwap", "sim-band", "sim-events", "sim-palette"]) {
  $(id).addEventListener("change", drawManualChart);
}
$("sim-order").addEventListener("input", queuePreview);
$("sim-pan").addEventListener("input", (event) => moveSimWindow(simCount, Number(event.target.value)));
$("sim-latest").addEventListener("click", () => moveSimWindow(simCount, (simChart?.candles.length ?? 0) - simCount));
function zoomManualChart(factor) {
  const nextCount = Math.min(simChart?.candles.length ?? 0, Math.max(12, Math.round(simCount * factor)));
  const latest = simStart + simCount >= (simChart?.candles.length ?? 0);
  moveSimWindow(nextCount, latest ? (simChart?.candles.length ?? 0) - nextCount : simStart + Math.round((simCount - nextCount) / 2));
}
$("sim-zoom-in").addEventListener("click", () => zoomManualChart(0.6));
$("sim-zoom-out").addEventListener("click", () => zoomManualChart(1.65));
function focusManualCandle(event) {
  if (!simPlot) return;
  const {left, right, dx, top, volBase} = simPlot;
  const bounds = manualCanvas.getBoundingClientRect();
  const x = event.clientX - bounds.left - manualCanvas.clientLeft;
  const y = event.clientY - bounds.top - manualCanvas.clientTop;
  if (x < left || x >= right) return;
  simFocus = {index: Math.min(simCount - 1, Math.floor((x - left) / dx)),
    y: Math.max(top, Math.min(volBase, y))};
  drawManualChart();
}
manualCanvas.addEventListener("pointermove", focusManualCandle);
manualCanvas.addEventListener("pointerdown", focusManualCandle);
manualCanvas.addEventListener("pointerleave", (event) => {
  if (event.pointerType === "touch") return;
  simFocus = null;
  drawManualChart();
});
manualCanvas.addEventListener("keydown", (event) => {
  if (!["ArrowLeft", "ArrowRight"].includes(event.key) || !simCount) return;
  event.preventDefault();
  const index = simFocus ? simFocus.index + (event.key === "ArrowRight" ? 1 : -1) : simCount - 1;
  simFocus = {index: Math.max(0, Math.min(simCount - 1, index))};
  drawManualChart();
});

document.querySelectorAll("[data-sim-fraction]").forEach((button) => button.addEventListener("click", () => {
  if (!activeSimAccount) return;
  const fraction = Number(button.dataset.simFraction);
  const buy = $("sim-side").value === "BUY";
  const position = activeSimAccount.positions.find((item) => item.symbol === $("sim-symbol").value);
  $("sim-unit").value = buy ? "usd" : "shares";
  const decimals = buy ? 2 : 8;
  const scale = 10 ** decimals;
  const capacity = buy ? activeSimAccount.buying_power : position?.available_shares ?? 0;
  $("sim-size").value = (Math.floor(Math.round(capacity * scale) * fraction) / scale).toFixed(decimals);
  queuePreview();
}));

$("sim-order").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (submitting || $("sim-submit").disabled) return;
  const ticket = simTicket();
  if (!ticket) return;
  const key = JSON.stringify(ticket);
  if (key !== pendingOrderKey?.key) pendingOrderKey = {key, id: crypto.randomUUID()};
  submitting = true;
  $("sim-submit").disabled = true;
  try {
    const order = await write("/api/sim/orders", "POST", {...ticket, client_order_id: pendingOrderKey.id});
    $("sim-order-status").textContent = `Order #${order.id} ${order.status === "FILLED" ? "filled" : "queued"}.`;
    pendingOrderKey = null;
    $("sim-size").value = "";
    await loadManualAccount(null, true);
  } catch (error) {
    $("sim-order-status").textContent = error.message;
  } finally {
    submitting = false;
    queuePreview();
  }
});

$("sim-reset").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!activeSimAccount || $("sim-reset-submit").disabled) return;
  $("sim-reset-submit").disabled = true;
  try {
    const next = await write("/api/sim/reset", "POST", {account_id: activeSimAccount.id, initial_cash: $("sim-capital").value,
      fee_plan: $("sim-fee-plan").value, slippage_bps: $("sim-slip").value, sec_per_million: $("sim-sec").value});
    $("sim-reset-status").textContent = `Started personal season ${next.id}.`;
    pendingOrderKey = null;
    await loadManualAccount();
  } catch (error) {
    $("sim-reset-status").textContent = error.message;
  } finally {
    $("sim-reset-submit").disabled = Boolean(simAccount?.ended_at_utc);
  }
});

loadManualAccount();
setInterval(simSessionTick, 1000);
setInterval(() => {
  if (!document.hidden && !submitting) loadManualAccount($("sim-season").value, true);
}, 15000);
setInterval(() => {
  if (!document.hidden && !submitting) loadManualChart();
}, 45000);
