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
  const resultPeriod = document.getElementById("result-period");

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
    resultPeriod.textContent = `Năm ước tính ${data.estimate_year} · mốc tham chiếu ${data.reference_period}`;
    resultShort.textContent = data.formatted_short;
    resultExact.textContent = data.formatted_exact;
    resultContent.hidden = false;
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

  loadMetadata();
})();
