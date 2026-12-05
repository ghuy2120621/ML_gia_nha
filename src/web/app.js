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
  let modelAvailable = true;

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
  }

  function setSubmitting(loading) {
    isSubmitting = loading;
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
      price.textContent = `${formatMoney(item.median_price_per_m2_vnd, true)} /m²`;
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

  function renderMarket(data) {
    const market = data.market;
    document.getElementById("market-total").textContent = formatCount(market.total_listings);
    document.getElementById("market-period").textContent = market.period;
    document.getElementById("market-province-count").textContent = formatCount(market.province_count);
    document.getElementById("market-highest-price").textContent = formatMoney(market.highest_median.median_listing_price_vnd);
    document.getElementById("market-highest-name").textContent =
      `${market.highest_median.name} · ${formatCount(market.highest_median.listing_count)} tin`;

    const chart = document.getElementById("market-chart");
    chart.setAttribute("viewBox", "0 0 760 460");
    chart.replaceChildren();
    const top = market.by_province.filter((row) => row.median_price_per_m2_vnd != null).slice(0, 10);
    const max = Math.max(...top.map((row) => Number(row.median_price_per_m2_vnd)), 1);
    top.forEach((row, index) => {
      const y = 24 + index * 43;
      chart.append(
        svgElement("text", { x: 0, y: y + 17, class: "chart-label" }, row.name),
        svgElement("rect", { x: 190, y, width: Math.max(2, 385 * row.median_price_per_m2_vnd / max), height: 25, rx: 3, class: "chart-bar" }),
        svgElement("text", { x: 590, y: y + 17, class: "chart-value" }, formatMoney(row.median_price_per_m2_vnd, true))
      );
    });

    const body = document.getElementById("market-table-body");
    body.replaceChildren();
    market.by_province.forEach((row) => {
      const tr = document.createElement("tr");
      [row.name, formatCount(row.listing_count), formatMoney(row.median_listing_price_vnd), formatMoney(row.median_price_per_m2_vnd, true)]
        .forEach((value) => {
          const td = document.createElement("td");
          td.textContent = value;
          tr.appendChild(td);
        });
      body.appendChild(tr);
    });
    document.getElementById("market-source").textContent =
      `Nguồn: ${data.source}. ${market.scope} Giai đoạn: ${market.period}. Giá là giá niêm yết, không phải giá giao dịch.`;
  }

  function renderActualPredicted(points) {
    const chart = document.getElementById("actual-predicted-chart");
    chart.setAttribute("viewBox", "0 0 760 440");
    chart.replaceChildren();
    const values = points.flatMap((point) => [Number(point.actual_median_vnd), Number(point.predicted_median_vnd)]).filter((n) => n > 0);
    const min = Math.log10(Math.min(...values));
    const max = Math.log10(Math.max(...values));
    const left = 84, right = 720, top = 30, bottom = 365;
    const scaleX = (value) => left + (Math.log10(value) - min) / (max - min || 1) * (right - left);
    const scaleY = (value) => bottom - (Math.log10(value) - min) / (max - min || 1) * (bottom - top);
    chart.append(
      svgElement("line", { x1: left, y1: bottom, x2: right, y2: top, class: "chart-reference" }),
      svgElement("line", { x1: left, y1: top, x2: left, y2: bottom, class: "chart-axis" }),
      svgElement("line", { x1: left, y1: bottom, x2: right, y2: bottom, class: "chart-axis" }),
      svgElement("text", { x: 345, y: 420, class: "chart-axis-label" }, "Trung vị giá thực tế · VND, thang log"),
      svgElement("text", { x: 18, y: 225, transform: "rotate(-90 18 225)", class: "chart-axis-label" }, "Trung vị giá dự đoán · VND, thang log")
    );
    points.forEach((point, index) => {
      const x = scaleX(Number(point.actual_median_vnd));
      const y = scaleY(Number(point.predicted_median_vnd));
      const dot = svgElement("circle", { cx: x, cy: y, r: 6, class: "chart-dot" });
      dot.appendChild(svgElement("title", {}, `Nhóm ${index + 1}: thực ${formatMoney(point.actual_median_vnd)}, dự đoán ${formatMoney(point.predicted_median_vnd)}, ${formatCount(point.rows)} tin`));
      chart.appendChild(dot);
    });
    const body = document.getElementById("actual-predicted-body");
    body.replaceChildren();
    points.forEach((point, index) => {
      const tr = document.createElement("tr");
      [`Nhóm ${index + 1}`, formatCount(point.rows), formatMoney(point.actual_median_vnd), formatMoney(point.predicted_median_vnd)]
        .forEach((value) => {
          const td = document.createElement("td");
          td.textContent = value;
          tr.appendChild(td);
        });
      body.appendChild(tr);
    });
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
    document.getElementById("eval-validation-period").textContent = evaluation.period;
    renderActualPredicted(evaluation.actual_predicted_deciles);

    const regions = document.getElementById("region-error-body");
    regions.replaceChildren();
    evaluation.mae_by_province.forEach((row) => {
      const tr = document.createElement("tr");
      [row.name, formatCount(row.rows), Number(row.mae_log).toFixed(3), formatMoney(row.mae_vnd)]
        .forEach((value) => {
          const td = document.createElement("td");
          td.textContent = value;
          tr.appendChild(td);
        });
      regions.appendChild(tr);
    });

    const models = document.getElementById("model-compare-body");
    models.replaceChildren();
    evaluation.model_metrics.forEach((row) => {
      const tr = document.createElement("tr");
      if (row.name === "TN1 Lasso") tr.className = "selected-model";
      [row.name, row.val_rmse_log.toFixed(3), row.val_mae_log.toFixed(3), row.val_r2_log.toFixed(3),
        `${row.val_mape_pct.toFixed(1)}%`,
        `${row.cv_rmse_log_mean.toFixed(3)} ± ${row.cv_rmse_log_std.toFixed(3)}`,
        `${row.cv_mae_log_mean.toFixed(3)} ± ${row.cv_mae_log_std.toFixed(3)}`,
        row.weighted_score.toFixed(2)]
        .forEach((value) => {
          const td = document.createElement("td");
          td.textContent = value;
          tr.appendChild(td);
        });
      models.appendChild(tr);
    });
    document.getElementById("evaluation-source").textContent =
      `Validation: ${evaluation.period}, ${formatCount(evaluation.rows)} tin. So sánh mô hình dựa trên validation và 5 fold CV; không sử dụng test.`;
  }

  function setupNavigation() {
    const buttons = [...document.querySelectorAll("[data-page-target]")];
    buttons.forEach((button) => button.addEventListener("click", () => {
      const target = button.dataset.pageTarget;
      buttons.forEach((item) => {
        const active = item === button;
        item.classList.toggle("active", active);
        item.setAttribute("aria-current", active ? "page" : "false");
      });
      document.querySelectorAll(".app-page").forEach((page) => {
        page.hidden = page.id !== `page-${target}`;
      });
    }));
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
      modelAvailable = Boolean(meta.model_available);

      if (!modelAvailable) {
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
      modelAvailable = false;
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
    el.addEventListener("input", () => setFieldError(field, ""));
    el.addEventListener("change", () => setFieldError(field, ""));
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (isSubmitting) return;

    clearAllFieldErrors();
    const { payload, errors } = collectAndValidate();
    const errorEntries = Object.entries(errors);
    if (errorEntries.length > 0) {
      errorEntries.forEach(([field, message]) => setFieldError(field, message));
      const firstInvalid = document.getElementById(errorEntries[0][0]);
      if (firstInvalid) firstInvalid.focus();
      showResultError("Vui lòng sửa các trường được đánh dấu lỗi trước khi dự đoán.");
      return;
    }

    setSubmitting(true);
    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await response.json();

      if (!response.ok || !data.ok) {
        if (data.field_errors && typeof data.field_errors === "object") {
          const serverErrors = Object.entries(data.field_errors);
          serverErrors.forEach(([field, message]) => setFieldError(field, message));
          if (serverErrors.length > 0) {
            const firstInvalid = document.getElementById(serverErrors[0][0]);
            if (firstInvalid) firstInvalid.focus();
          }
        }
        showResultError(data.error || "Không thể dự đoán giá. Vui lòng thử lại.");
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
    document.getElementById("estimate_year").value = "2026";
    clearAllFieldErrors();
    showEmptyResult();
    document.getElementById("area").focus();
  });

  setupNavigation();
  loadMetadata();
  loadDashboard();
})();
