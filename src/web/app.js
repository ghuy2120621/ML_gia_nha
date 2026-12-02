(() => {
  const NUMERIC_FIELDS = [
    "area",
    "floor_count",
    "bedroom_count",
    "bathroom_count",
    "frontage_width",
    "house_depth",
    "road_width",
  ];
  const POSITIVE_OPTIONAL = {
    frontage_width: "Chiều rộng mặt tiền phải lớn hơn 0 m.",
    house_depth: "Chiều sâu nhà phải lớn hơn 0 m.",
  };
  const NON_NEGATIVE_OPTIONAL = {
    floor_count: "Số tầng không được âm.",
    bedroom_count: "Số phòng ngủ không được âm.",
    bathroom_count: "Số phòng tắm không được âm.",
    road_width: "Độ rộng đường trước nhà không được âm.",
  };
  const ALL_FIELDS = [
    ...NUMERIC_FIELDS,
    "province_name",
    "district_name",
    "ward_name",
    "house_direction",
    "balcony_direction",
  ];

  const form = document.getElementById("predict-form");
  const formErrors = document.getElementById("form-errors");
  const formErrorList = document.getElementById("form-error-list");
  const predictionPage = document.getElementById("page-predict");
  const resultHeading = document.getElementById("result-heading");
  const submitBtn = document.getElementById("submit-btn");
  const resetBtn = document.getElementById("reset-btn");
  const spinner = submitBtn.querySelector(".btn-spinner");
  const btnLabel = submitBtn.querySelector(".btn-label");
  const modelBanner = document.getElementById("model-banner");
  const resultEmpty = document.getElementById("result-empty");
  const resultError = document.getElementById("result-error");
  const resultContent = document.getElementById("result-content");
  const resultShort = document.getElementById("result-short");
  const resultExact = document.getElementById("result-exact");
  const resultLocation = document.getElementById("result-location");
  const SVG_NS = "http://www.w3.org/2000/svg";

  let isSubmitting = false;

  function setFieldError(field, message) {
    const input = document.getElementById(field);
    const errorEl = document.getElementById(`error-${field}`);
    if (!input || !errorEl) return;
    if (message) {
      input.setAttribute("aria-invalid", "true");
      errorEl.textContent = message;
      errorEl.hidden = false;
    } else {
      input.removeAttribute("aria-invalid");
      errorEl.textContent = "";
      errorEl.hidden = true;
    }
  }

  function clearAllFieldErrors() {
    ALL_FIELDS.forEach((field) => setFieldError(field, ""));
    formErrorList.replaceChildren();
    formErrors.hidden = true;
  }

  function showFormErrors(errors) {
    const messages = Object.entries(errors);
    for (const [field, message] of messages) {
      const input = document.getElementById(field);
      if (!input || !form.contains(input)) continue;
      setFieldError(field, message);
      const link = document.createElement("a");
      link.href = `#${field}`;
      link.textContent = message;
      link.addEventListener("click", (event) => {
        event.preventDefault();
        const details = input.closest("details");
        if (details) details.open = true;
        input.focus();
      });
      const item = document.createElement("li");
      item.dataset.field = field;
      item.appendChild(link);
      formErrorList.appendChild(item);
    }
    formErrors.hidden = !formErrorList.childElementCount;
    if (!formErrors.hidden && !predictionPage.hidden) formErrors.focus();
    return !formErrors.hidden;
  }

  function setSubmitting(loading) {
    isSubmitting = loading;
    form.setAttribute("aria-busy", String(loading));
    submitBtn.disabled = loading;
    resetBtn.disabled = loading;
    spinner.hidden = !loading;
    btnLabel.textContent = loading ? "Đang dự đoán..." : "Dự đoán giá";
  }

  function showResultError(message) {
    resultEmpty.hidden = true;
    resultContent.hidden = true;
    resultError.textContent = message;
    resultError.hidden = false;
  }

  function showEmptyResult() {
    resultError.hidden = true;
    resultContent.hidden = true;
    resultEmpty.hidden = false;
  }

  function showPrediction(data) {
    resultEmpty.hidden = true;
    resultError.hidden = true;
    const location = data.location || {};
    const locationText = [location.ward_name, location.district_name, location.province_name].filter(Boolean).join(", ");
    resultLocation.textContent = `Khu vực căn nhà: ${locationText || "Chưa chọn địa phương"}`;
    resultShort.textContent = data.formatted_short;
    resultExact.textContent = data.formatted_exact;
    renderPriceGuidance(data.price_guidance || {});
    resultContent.hidden = false;
    if (!predictionPage.hidden && (form.contains(document.activeElement) || document.activeElement === document.body)) {
      resultHeading.focus();
    }
  }

  function renderPriceGuidance(guidance) {
    const reference = document.getElementById("local-reference");
    const suggestions = document.getElementById("similar-areas");
    const empty = document.getElementById("similar-empty");
    const similarAreas = Array.isArray(guidance.similar_areas) ? guidance.similar_areas : [];
    reference.replaceChildren();
    suggestions.replaceChildren();

    if (guidance.reference) {
      const item = guidance.reference;
      const delta = Number(item.difference_pct);
      const title = document.createElement("strong");
      title.textContent = `${delta < 0 ? "Thấp hơn" : "Cao hơn"} trung vị khu vực ${Math.abs(delta).toFixed(1)}% theo giá/m²`;
      const detail = document.createElement("span");
      detail.textContent =
        `Trung vị ${formatMoney(item.median_price_per_m2_vnd, true)} · ${formatCount(item.rows)} tin · ${item.scope} · ${item.area_band}`;
      reference.append(title, detail);
    } else {
      const detail = document.createElement("span");
      detail.textContent = `Chưa đủ ${guidance.area_band || "các tin cùng diện tích"} để tạo mức tham chiếu đáng tin cậy.`;
      reference.appendChild(detail);
    }

    document.getElementById("similar-scope").textContent = similarAreas.length
      ? `${guidance.suggestion_type === "lower_price" ? "Khu vực giá thấp hơn" : "Khu vực có mức giá gần dự đoán nhất"} · ${guidance.similar_scope}`
      : (guidance.similar_scope || "");
    empty.hidden = similarAreas.length > 0;
    empty.textContent = "Chưa có đủ tin ở khu vực tương tự để gợi ý thêm.";
    similarAreas.forEach((item) => {
      const card = document.createElement("article");
      card.className = "suggestion-card";
      const name = document.createElement("strong");
      name.textContent = item.name;
      const price = document.createElement("span");
      price.textContent = formatMoney(item.median_price_per_m2_vnd, true);
      const count = document.createElement("small");
      const delta = Number(item.difference_pct);
      count.textContent = `${formatCount(item.rows)} tin · ${delta < 0 ? "thấp hơn" : "cao hơn"} dự đoán ${Math.abs(delta).toFixed(1)}%`;
      card.append(name, price, count);
      suggestions.appendChild(card);
    });
  }

  function formatCount(value) {
    return Number(value).toLocaleString("vi-VN");
  }

  function formatMoney(value, perM2 = false) {
    if (value == null || !Number.isFinite(Number(value))) return "Chưa đủ dữ liệu";
    const amount = Number(value);
    if (perM2) return `${(amount / 1_000_000).toLocaleString("vi-VN", { maximumFractionDigits: 1 })} triệu/m²`;
    if (amount >= 1_000_000_000) return `${(amount / 1_000_000_000).toLocaleString("vi-VN", { maximumFractionDigits: 2 })} tỷ`;
    if (amount >= 1_000_000) return `${(amount / 1_000_000).toLocaleString("vi-VN", { maximumFractionDigits: 1 })} triệu`;
    return `${Math.round(amount).toLocaleString("vi-VN")} VND`;
  }

  function svgElement(tag, attrs = {}, value = "") {
    const node = document.createElementNS(SVG_NS, tag);
    Object.entries(attrs).forEach(([key, attrValue]) => node.setAttribute(key, attrValue));
    if (value) node.textContent = value;
    return node;
  }

  function tableRow(heading, values) {
    const row = document.createElement("tr");
    const label = document.createElement("th");
    label.scope = "row";
    label.textContent = heading;
    row.appendChild(label);
    for (const value of values) {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.appendChild(cell);
    }
    return row;
  }

  function normalizePlace(text) {
    return text.trim().toLocaleLowerCase("vi").normalize("NFD").replace(/\p{M}/gu, "").replace(/đ/g, "d");
  }

  function renderPeriod(id, period) {
    const label = document.getElementById(id);
    const dates = period.match(/^(\d{4})-(\d{2})-(\d{2})\s*[–—-]\s*(\d{4})-(\d{2})-(\d{2})$/);
    if (!dates) {
      label.textContent = period;
      return;
    }
    const date = (year, month, day) => {
      const time = document.createElement("time");
      time.dateTime = `${year}-${month}-${day}`;
      time.textContent = `${day}/${month}/${year}`;
      return time;
    };
    label.replaceChildren(date(...dates.slice(1, 4)), " – ", date(...dates.slice(4, 7)));
  }

  function renderMarket(data) {
    const market = data.market;
    document.getElementById("market-total").textContent = formatCount(market.total_listings);
    renderPeriod("market-period", market.period);
    document.getElementById("market-province-count").textContent = formatCount(market.province_count);
    document.getElementById("market-highest-price").textContent = formatMoney(market.highest_median.median_listing_price_vnd);
    document.getElementById("market-highest-name").textContent =
      `${market.highest_median.name} · ${formatCount(market.highest_median.listing_count)} tin`;

    const chart = document.getElementById("market-chart");
    const top = market.by_province.filter((row) => row.median_price_per_m2_vnd != null).slice(0, 10);
    const max = Math.max(...top.map((row) => Number(row.median_price_per_m2_vnd)), 1);
    chart.replaceChildren(...top.map((row) => {
      const item = document.createElement("li");
      const name = document.createElement("span");
      name.textContent = row.name;
      const track = document.createElement("span");
      track.className = "chart-track";
      track.setAttribute("aria-hidden", "true");
      const bar = document.createElement("span");
      bar.style.width = `${100 * row.median_price_per_m2_vnd / max}%`;
      track.appendChild(bar);
      const value = document.createElement("strong");
      value.textContent = formatMoney(row.median_price_per_m2_vnd, true);
      item.append(name, track, value);
      return item;
    }));

    const body = document.getElementById("market-table-body");
    const search = document.getElementById("market-search");
    const tableScroll = document.getElementById("market-table-scroll");
    const tableCount = document.getElementById("market-table-count");
    const noResults = document.getElementById("market-no-results");
    const rows = market.by_province.map((row) => ({
      key: normalizePlace(row.name),
      element: tableRow(row.name, [
        formatCount(row.listing_count),
        formatMoney(row.median_listing_price_vnd),
        formatMoney(row.median_price_per_m2_vnd, true),
      ]),
    }));
    function filterMarketTable() {
      const query = normalizePlace(search.value);
      const matches = rows.filter((row) => row.key.includes(query));
      body.replaceChildren(...matches.map((row) => row.element));
      const empty = matches.length === 0;
      tableScroll.hidden = empty;
      noResults.hidden = !empty;
      tableScroll.scrollTop = 0;
      tableCount.textContent = `${formatCount(matches.length)} tỉnh/thành`;
    }
    search.disabled = false;
    search.addEventListener("input", filterMarketTable);
    filterMarketTable();
    document.getElementById("market-source").textContent =
      `${market.scope} Giai đoạn: ${market.period}.`;
  }

  function renderActualPredicted(points) {
    const chart = document.getElementById("actual-predicted-chart");
    chart.setAttribute("viewBox", "0 0 420 250");
    chart.replaceChildren();
    const values = points.flatMap((point) => [Number(point.actual_median_vnd), Number(point.predicted_median_vnd)]).filter((n) => n > 0);
    const min = Math.log10(Math.min(...values)) - 0.05;
    const max = Math.log10(Math.max(...values)) + 0.05;
    const left = 64, right = 398, top = 14, bottom = 217;
    const scaleX = (value) => left + (Math.log10(value) - min) / (max - min || 1) * (right - left);
    const scaleY = (value) => bottom - (Math.log10(value) - min) / (max - min || 1) * (bottom - top);
    for (let exponent = Math.floor(min); exponent <= Math.floor(max); exponent += 1) {
      for (const step of [1, 3]) {
        const value = step * 10 ** exponent;
        const x = scaleX(value);
        const y = scaleY(value);
        if (x < left || x > right || y < top || y > bottom) continue;
        chart.append(
          svgElement("line", { x1: x, y1: top, x2: x, y2: bottom, class: "chart-gridline" }),
          svgElement("line", { x1: left, y1: y, x2: right, y2: y, class: "chart-gridline" }),
          svgElement("text", { x, y: bottom + 20, "text-anchor": "middle", class: "chart-axis-label" }, formatMoney(value)),
          svgElement("text", { x: left - 8, y: y + 4, "text-anchor": "end", class: "chart-axis-label" }, formatMoney(value))
        );
      }
    }
    chart.append(
      svgElement("line", { x1: left, y1: bottom, x2: right, y2: top, class: "chart-reference" }),
      svgElement("line", { x1: left, y1: top, x2: left, y2: bottom, class: "chart-axis" }),
      svgElement("line", { x1: left, y1: bottom, x2: right, y2: bottom, class: "chart-axis" })
    );
    points.forEach((point, index) => {
      const x = scaleX(Number(point.actual_median_vnd));
      const y = scaleY(Number(point.predicted_median_vnd));
      const dot = svgElement("circle", { cx: x, cy: y, r: 6, class: "chart-dot" });
      dot.appendChild(svgElement("title", {}, `Nhóm ${index + 1}: niêm yết ${formatMoney(point.actual_median_vnd)}, dự đoán ${formatMoney(point.predicted_median_vnd)}, ${formatCount(point.rows)} tin`));
      chart.appendChild(dot);
    });
    const body = document.getElementById("actual-predicted-body");
    body.replaceChildren(...points.map((point, index) =>
      tableRow(`Nhóm ${index + 1}`, [formatCount(point.rows), formatMoney(point.actual_median_vnd), formatMoney(point.predicted_median_vnd)])
    ));
  }

  function renderEvaluation(data) {
    const evaluation = data.evaluation;
    const lasso = evaluation.model_metrics.find((model) => model.name === "TN1 Lasso");
    document.getElementById("eval-rmse").textContent = lasso.val_rmse_log.toFixed(3);
    document.getElementById("eval-mae").textContent = lasso.val_mae_log.toFixed(3);
    document.getElementById("eval-r2").textContent = lasso.val_r2_log.toFixed(3);
    document.getElementById("eval-cv-rmse").textContent =
      `${lasso.cv_rmse_log_mean.toFixed(3)} ± ${lasso.cv_rmse_log_std.toFixed(3)}`;
    document.getElementById("eval-model").textContent = `TN1 Lasso · ${formatCount(evaluation.rows)} tin`;
    renderPeriod("eval-validation-period", evaluation.period);
    renderActualPredicted(evaluation.actual_predicted_deciles);

    const regions = document.getElementById("region-error-body");
    regions.replaceChildren(...evaluation.mae_by_province.map((row) =>
      tableRow(row.name, [formatCount(row.rows), Number(row.mae_log).toFixed(3), formatMoney(row.mae_vnd)])
    ));

    const models = document.getElementById("model-compare-body");
    models.replaceChildren(...evaluation.model_metrics.map((row) => {
      const selected = row.name === "TN1 Lasso";
      const tr = tableRow(selected ? `${row.name} (đã chọn)` : row.name, [
        row.val_rmse_log.toFixed(3), row.val_mae_log.toFixed(3), row.val_r2_log.toFixed(3),
        `${row.val_mape_pct.toFixed(1)}%`,
        `${row.cv_rmse_log_mean.toFixed(3)} ± ${row.cv_rmse_log_std.toFixed(3)}`,
        `${row.cv_mae_log_mean.toFixed(3)} ± ${row.cv_mae_log_std.toFixed(3)}`,
        row.weighted_score.toFixed(2),
      ]);
      tr.classList.toggle("selected-model", selected);
      return tr;
    }));
    document.getElementById("evaluation-source").textContent =
      `Validation: ${evaluation.period}, ${formatCount(evaluation.rows)} tin. So sánh mô hình dựa trên validation và 5 fold CV; không sử dụng test.`;
  }

  function setupNavigation() {
    const links = [...document.querySelectorAll("[data-page-target]")];
    const pages = [...document.querySelectorAll(".app-page")];

    function showPage(moveFocus) {
      const link = links.find((item) => item.hash === window.location.hash);
      if (!link && window.location.hash && moveFocus) return;
      const activeLink = link || links[0];
      const activePage = document.getElementById(`page-${activeLink.dataset.pageTarget}`);
      const changed = activePage.hidden;
      for (const item of links) {
        if (item === activeLink) item.setAttribute("aria-current", "page");
        else item.removeAttribute("aria-current");
      }
      for (const page of pages) page.hidden = page !== activePage;
      if (moveFocus && changed) {
        window.scrollTo(0, 0);
        activePage.querySelector("h1").focus({ preventScroll: true });
      }
    }

    window.addEventListener("hashchange", () => showPage(true));
    showPage(false);
  }

  async function loadDashboard() {
    try {
      const response = await fetch("/dashboard_data.json", { cache: "no-store" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();
      renderMarket(data);
      renderEvaluation(data);
    } catch (_err) {
      ["market-error", "evaluation-error"].forEach((id) => {
        const error = document.getElementById(id);
        error.textContent = "Không tải được bảng tổng hợp dữ liệu. Hãy chạy lại bước tạo dashboard hoặc kiểm tra tệp dữ liệu tổng hợp.";
        error.hidden = false;
      });
    }
  }

  function populateSelect(selectId, items) {
    const select = document.getElementById(selectId);
    if (!select) return;
    while (select.options.length > 1) {
      select.remove(1);
    }
    const fragment = document.createDocumentFragment();
    items.forEach((item) => {
      const option = document.createElement("option");
      option.value = item;
      option.textContent = item;
      fragment.appendChild(option);
    });
    select.appendChild(fragment);
  }

  function populateDatalist(listId, items) {
    const list = document.getElementById(listId);
    if (!list) return;
    list.textContent = "";
    const fragment = document.createDocumentFragment();
    items.forEach((item) => {
      const option = document.createElement("option");
      option.value = item;
      fragment.appendChild(option);
    });
    list.appendChild(fragment);
  }

  async function loadMetadata() {
    try {
      const res = await fetch("/api/metadata", { cache: "no-store" });
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      const meta = await res.json();
      if (!meta.model_available) {
        modelBanner.textContent =
          meta.model_error || "Không thể tải mô hình dự đoán. Vui lòng kiểm tra artifact của dự án.";
        modelBanner.hidden = false;
      } else {
        modelBanner.hidden = true;
      }

      const cats = meta.categories || {};
      populateSelect("province_name", cats.province_name || []);
      populateSelect("house_direction", cats.house_direction || []);
      populateSelect("balcony_direction", cats.balcony_direction || []);
      populateDatalist("district-options", cats.district_name || []);
      populateDatalist("ward-options", cats.ward_name || []);
    } catch (_err) {
      modelBanner.textContent =
        "Không thể kết nối tới máy chủ để tải thông tin mô hình. Vui lòng tải lại trang hoặc kiểm tra máy chủ Python.";
      modelBanner.hidden = false;
    }
  }

  function collectAndValidate() {
    const payload = {};
    const errors = {};

    const rawArea = document.getElementById("area").value.trim();
    if (!rawArea) {
      errors.area = "Vui lòng nhập diện tích căn nhà.";
    } else {
      const areaVal = Number(rawArea);
      if (!Number.isFinite(areaVal)) {
        errors.area = "Diện tích phải là một số hợp lệ.";
      } else if (areaVal <= 0) {
        errors.area = "Diện tích phải lớn hơn 0 m².";
      } else {
        payload.area = areaVal;
      }
    }

    Object.entries(POSITIVE_OPTIONAL).forEach(([field, msg]) => {
      const raw = document.getElementById(field).value.trim();
      if (!raw) {
        payload[field] = null;
      } else {
        const val = Number(raw);
        if (!Number.isFinite(val)) {
          errors[field] = "Giá trị phải là số hợp lệ hoặc để trống.";
        } else if (val <= 0) {
          errors[field] = msg;
        } else {
          payload[field] = val;
        }
      }
    });

    Object.entries(NON_NEGATIVE_OPTIONAL).forEach(([field, msg]) => {
      const raw = document.getElementById(field).value.trim();
      if (!raw) {
        payload[field] = null;
      } else {
        const val = Number(raw);
        if (!Number.isFinite(val)) {
          errors[field] = "Giá trị phải là số hợp lệ hoặc để trống.";
        } else if (val < 0) {
          errors[field] = msg;
        } else {
          payload[field] = val;
        }
      }
    });

    ["province_name", "district_name", "ward_name", "house_direction", "balcony_direction"].forEach(
      (field) => {
        const raw = document.getElementById(field).value.trim();
        payload[field] = raw || null;
      }
    );

    return { payload, errors };
  }

  ALL_FIELDS.forEach((field) => {
    const el = document.getElementById(field);
    if (!el) return;
    const clearError = () => {
      setFieldError(field, "");
      formErrorList.querySelector(`[data-field="${field}"]`)?.remove();
      formErrors.hidden = !formErrorList.childElementCount;
    };
    el.addEventListener("input", clearError);
    el.addEventListener("change", clearError);
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (isSubmitting) return;

    clearAllFieldErrors();
    const { payload, errors } = collectAndValidate();
    showEmptyResult();
    if (showFormErrors(errors)) return;

    setSubmitting(true);
    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await response.json();

      if (!response.ok || !data.ok) {
        if (!showFormErrors(data.field_errors || {})) {
          showResultError(data.error || "Không thể dự đoán giá. Vui lòng thử lại.");
        }
        return;
      }

      showPrediction(data);
    } catch (_err) {
      showResultError(
        "Không thể kết nối tới máy chủ dự đoán. Vui lòng kiểm tra máy chủ đang chạy và thử lại."
      );
    } finally {
      setSubmitting(false);
    }
  });

  resetBtn.addEventListener("click", () => {
    if (isSubmitting) return;
    form.reset();
    document.getElementById("property-details").open = false;
    clearAllFieldErrors();
    showEmptyResult();
    document.getElementById("area").focus();
  });

  setupNavigation();
  loadMetadata();
  loadDashboard();
})();
