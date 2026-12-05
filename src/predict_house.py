"""Dự đoán giá niêm yết cho một căn nhà từ JSON đầu vào."""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from .features import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from .models.ridge_lasso import predict


ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "models" / "vietnam_house_lasso.pkl"
REQUIRED = {"area", "published_at"}
ALLOWED = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES + ["published_at"])
TRAIN_MIN_YEAR_MONTH = (2025, 6)
TRAIN_MAX_YEAR_MONTH = (2026, 3)
TRAIN_DATE_RANGE_LABEL = "06/2025 – 03/2026"
_VIETNAMESE_COLLATOR_ORDER = (
    "0123456789aáàảãạăắằẳẵặâấầẩẫậbcdđeéèẻẽẹêếềểễệfghiíìỉĩịjklmnoóòỏõọôốồổỗộơớờởỡợpqrstuúùủũụưứừửữựvwxyýỳỷỹỵz"
)
_CHAR_RANK = {ch: idx for idx, ch in enumerate(_VIETNAMESE_COLLATOR_ORDER)}


def _vi_sort_key(text: str) -> tuple[tuple[int, str], ...]:
    return tuple((_CHAR_RANK.get(ch, 1000 + ord(ch)), ch) for ch in text.casefold())


def load_artifact(artifact_path: Path = ARTIFACT) -> dict:
    """Nạp và kiểm tra artifact mô hình Lasso đã huấn luyện."""
    if not artifact_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy tệp mô hình tại '{artifact_path.relative_to(ROOT) if artifact_path.is_relative_to(ROOT) else artifact_path}'."
        )
    try:
        with artifact_path.open("rb") as file:
            artifact = pickle.load(file)
    except Exception as error:
        raise ValueError(f"Không thể đọc tệp mô hình: {error}") from error
    if not isinstance(artifact, dict) or artifact.get("model") != "self_implemented_lasso":
        raise ValueError("Artifact không phải mô hình Lasso của dự án.")
    for key in ("preprocessor", "weights", "features"):
        if key not in artifact:
            raise ValueError(f"Artifact thiếu thành phần bắt buộc: '{key}'.")
    return artifact


def extract_category_options(artifact: dict) -> dict[str, list[str]]:
    """Trích xuất danh mục địa danh và hướng đã học từ OneHotEncoder trong artifact."""
    empty = {name: [] for name in CATEGORICAL_FEATURES}
    try:
        encoder = artifact["preprocessor"].named_transformers_["categorical"].named_steps["encoder"]
        categories = encoder.categories_
        infrequent = getattr(encoder, "infrequent_categories_", [None] * len(CATEGORICAL_FEATURES))
    except (AttributeError, KeyError, TypeError):
        return empty

    options: dict[str, list[str]] = {}
    for idx, name in enumerate(CATEGORICAL_FEATURES):
        values = [str(v) for v in categories[idx] if v is not None]
        if name in {"house_direction", "balcony_direction"} and infrequent[idx] is not None:
            rare = {str(v) for v in infrequent[idx]}
            values = [v for v in values if v not in rare]
        options[name] = sorted(values, key=_vi_sort_key)
    return options


def is_extrapolated_date(published_at: str | pd.Timestamp) -> bool:
    """Kiểm tra ngày đăng tin có nằm ngoài phạm vi 06/2025 – 03/2026 hay không."""
    date = pd.Timestamp(published_at)
    if pd.isna(date):
        raise ValueError("'published_at' phải có giá trị ngày hợp lệ.")
    ym = (date.year, date.month)
    return ym < TRAIN_MIN_YEAR_MONTH or ym > TRAIN_MAX_YEAR_MONTH


def format_vnd_summary(price_vnd: float) -> dict[str, str]:
    """Định dạng giá VND dễ đọc theo tỷ/triệu VND và số nguyên đầy đủ."""
    rounded = round(max(0.0, float(price_vnd)))
    exact = f"{rounded:,}".replace(",", ".") + " VND"
    if rounded >= 1_000_000_000:
        value_text = f"{rounded / 1_000_000_000:.2f}".rstrip("0").rstrip(".").replace(".", ",")
        short = f"{value_text} tỷ VND"
    elif rounded >= 1_000_000:
        value_text = f"{rounded / 1_000_000:.1f}".rstrip("0").rstrip(".").replace(".", ",")
        short = f"{value_text} triệu VND"
    else:
        short = exact
    return {"formatted_short": short, "formatted_exact": exact}


def make_feature_row(payload: dict) -> pd.DataFrame:
    """Kiểm tra input và tạo các trường thời gian giống pipeline huấn luyện."""
    if not isinstance(payload, dict):
        raise ValueError("Input JSON phải là một object.")
    unknown = set(payload) - ALLOWED
    missing = REQUIRED - set(payload)
    if unknown:
        raise ValueError(f"Trường không được hỗ trợ: {', '.join(sorted(unknown))}")
    if missing:
        raise ValueError(f"Thiếu trường bắt buộc: {', '.join(sorted(missing))}")

    try:
        date = pd.Timestamp(payload["published_at"])
    except (TypeError, ValueError) as error:
        raise ValueError("'published_at' phải là ngày ISO, ví dụ 2026-03-15.") from error
    if pd.isna(date):
        raise ValueError("'published_at' phải có giá trị ngày hợp lệ.")
    numeric = {}
    for name in NUMERIC_FEATURES:
        if name in {"year", "month", "quarter", "months_since_start"}:
            continue
        value = payload.get(name)
        if value is None:
            numeric[name] = np.nan
        elif isinstance(value, bool):
            raise ValueError(f"'{name}' phải là số hoặc null.")
        else:
            try:
                numeric[name] = float(value)
            except (TypeError, ValueError) as error:
                raise ValueError(f"'{name}' phải là số hoặc null.") from error
            if not np.isfinite(numeric[name]):
                raise ValueError(f"'{name}' phải là số hữu hạn hoặc null.")
    if not np.isfinite(numeric["area"]) or numeric["area"] <= 0:
        raise ValueError("'area' phải là số lớn hơn 0.")

    for name in CATEGORICAL_FEATURES:
        value = payload.get(name)
        if value is not None and not isinstance(value, str):
            raise ValueError(f"'{name}' phải là chuỗi hoặc null.")

    year, month = date.year, date.month
    row = {
        **numeric,
        "year": year,
        "month": month,
        "quarter": (month - 1) // 3 + 1,
        "months_since_start": year * 12 + month - (2025 * 12 + 6),
        **{name: payload.get(name) for name in CATEGORICAL_FEATURES},
    }
    return pd.DataFrame([row], columns=NUMERIC_FEATURES + CATEGORICAL_FEATURES)


def predict_from_artifact(payload: dict, artifact: dict) -> float:
    """Trả về giá niêm yết dự đoán bằng VND từ artifact đã nạp."""
    row = make_feature_row(payload)
    features = artifact["features"]
    x = artifact["preprocessor"].transform(row[features])
    log_price = predict(x, artifact["weights"])[0]
    return max(0.0, float(np.expm1(log_price)))


def predict_price(payload: dict, artifact_path: Path = ARTIFACT) -> float:
    """Trả về giá niêm yết dự đoán bằng VND."""
    artifact = load_artifact(artifact_path)
    return predict_from_artifact(payload, artifact)


def main() -> None:
    parser = argparse.ArgumentParser(description="Dự đoán giá niêm yết nhà ở Việt Nam.")
    parser.add_argument("input_json", type=Path, help="Đường dẫn đến JSON thông tin căn nhà")
    args = parser.parse_args()
    try:
        payload = json.loads(args.input_json.read_text(encoding="utf-8"))
        price = predict_price(payload)
    except (OSError, json.JSONDecodeError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps({
        "predicted_listing_price_vnd": round(price),
        "formatted": f"{price:,.0f} VND",
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
