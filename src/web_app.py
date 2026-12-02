"""Máy chủ web tối giản phục vụ giao diện dự đoán giá niêm yết nhà ở Việt Nam."""

from __future__ import annotations

import argparse
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
from typing import Any

from .features import CATEGORICAL_FEATURES
from .comparable_prices import price_guidance
from .predict_house import (
    ALLOWED,
    ARTIFACT,
    TRAIN_DATE_RANGE_LABEL,
    extract_category_options,
    format_vnd_summary,
    load_artifact,
    predict_from_artifact,
)


WEB_DIR = Path(__file__).resolve().parent / "web"
MAX_BODY_BYTES = 64 * 1024
ESTIMATE_YEAR = 2026
REFERENCE_DATE = "2026-03-30"
WEB_ALLOWED = ALLOWED - {"published_at"}
POSITIVE_OPTIONAL_FIELDS = {
    "frontage_width": "Chiều rộng mặt tiền phải lớn hơn 0 m.",
    "house_depth": "Chiều sâu nhà phải lớn hơn 0 m.",
}
NON_NEGATIVE_OPTIONAL_FIELDS = {
    "floor_count": "Số tầng không được âm.",
    "bedroom_count": "Số phòng ngủ không được âm.",
    "bathroom_count": "Số phòng tắm không được âm.",
    "road_width": "Độ rộng đường trước nhà không được âm.",
}
STATIC_ROUTES: dict[str, tuple[str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
    "/market-neighborhood.webp": ("market-neighborhood.webp", "image/webp"),
    "/dashboard_data.json": ("dashboard_data.json", "application/json; charset=utf-8"),
}


class ModelService:
    """Giữ trạng thái nạp artifact mô hình và phục vụ dự đoán."""

    def __init__(self, artifact_path: Path = ARTIFACT) -> None:
        self.artifact_path = artifact_path
        self.artifact: dict[str, Any] | None = None
        self.load_error: str | None = None
        self.categories: dict[str, list[str]] = {name: [] for name in CATEGORICAL_FEATURES}
        self.dashboard_data: dict[str, Any] = {}
        try:
            dashboard_path = WEB_DIR / "dashboard_data.json"
            self.dashboard_data = json.loads(dashboard_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
        self.reload()

    def reload(self) -> None:
        try:
            self.artifact = load_artifact(self.artifact_path)
            self.categories = extract_category_options(self.artifact)
            self.load_error = None
        except (OSError, ValueError) as error:
            self.artifact = None
            self.categories = {name: [] for name in CATEGORICAL_FEATURES}
            self.load_error = (
                f"Không thể tải mô hình dự đoán ({error}). "
                "Vui lòng kiểm tra lại tệp artifact models/vietnam_house_lasso.pkl."
            )

    def metadata(self) -> dict[str, Any]:
        return {
            "model_available": self.artifact is not None,
            "model_error": self.load_error,
            "training_range": TRAIN_DATE_RANGE_LABEL,
            "estimate_year": ESTIMATE_YEAR,
            "categories": self.categories,
        }


def _parse_number(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        value = stripped
    if isinstance(value, bool):
        raise ValueError("not_a_number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("not_finite")
    return number


def validate_web_payload(raw: Any) -> tuple[dict[str, Any], dict[str, str]]:
    """Chuẩn hóa dữ liệu từ form web và trả về (payload, field_errors)."""
    if not isinstance(raw, dict):
        raise ValueError("Dữ liệu gửi lên phải là một JSON object.")

    unknown = set(raw) - WEB_ALLOWED
    if unknown:
        raise ValueError(f"Trường không được hỗ trợ: {', '.join(sorted(unknown))}")

    cleaned: dict[str, Any] = {}
    field_errors: dict[str, str] = {}

    # 1. Diện tích (bắt buộc > 0)
    try:
        area = _parse_number(raw.get("area"))
    except (TypeError, ValueError):
        field_errors["area"] = "Diện tích phải là một số hợp lệ."
    else:
        if area is None:
            field_errors["area"] = "Vui lòng nhập diện tích căn nhà."
        elif area <= 0:
            field_errors["area"] = "Diện tích phải lớn hơn 0 m²."
        else:
            cleaned["area"] = area

    # Giao diện chọn năm 2026; dùng mốc cuối cùng trong dữ liệu để tránh ngoại suy tháng.
    cleaned["published_at"] = REFERENCE_DATE

    # 3. Các trường số tùy chọn
    for field, negative_msg in POSITIVE_OPTIONAL_FIELDS.items():
        try:
            num = _parse_number(raw.get(field))
        except (TypeError, ValueError):
            field_errors[field] = "Giá trị phải là số hợp lệ hoặc để trống."
        else:
            if num is not None and num <= 0:
                field_errors[field] = negative_msg
            else:
                cleaned[field] = num

    for field, negative_msg in NON_NEGATIVE_OPTIONAL_FIELDS.items():
        try:
            num = _parse_number(raw.get(field))
        except (TypeError, ValueError):
            field_errors[field] = "Giá trị phải là số hợp lệ hoặc để trống."
        else:
            if num is not None and num < 0:
                field_errors[field] = negative_msg
            else:
                cleaned[field] = num

    # 4. Các trường phân loại tùy chọn
    for field in CATEGORICAL_FEATURES:
        val = raw.get(field)
        if val is None:
            cleaned[field] = None
        elif not isinstance(val, str):
            field_errors[field] = "Giá trị phải là văn bản hoặc để trống."
        else:
            stripped = val.strip()
            cleaned[field] = stripped if stripped else None

    return cleaned, field_errors


def handle_predict_request(raw: Any, service: ModelService) -> tuple[int, dict[str, Any]]:
    """Xử lý logic dự đoán và ánh xạ mã HTTP phù hợp."""
    try:
        payload, field_errors = validate_web_payload(raw)
    except ValueError as error:
        return HTTPStatus.BAD_REQUEST, {
            "ok": False,
            "error": str(error),
            "field_errors": {},
        }

    if field_errors:
        return HTTPStatus.BAD_REQUEST, {
            "ok": False,
            "error": "Vui lòng kiểm tra lại các trường chưa hợp lệ.",
            "field_errors": field_errors,
        }

    if service.artifact is None:
        return HTTPStatus.SERVICE_UNAVAILABLE, {
            "ok": False,
            "error": service.load_error or "Mô hình dự đoán hiện chưa sẵn sàng.",
            "field_errors": {},
        }

    try:
        price_vnd = predict_from_artifact(payload, service.artifact)
        summary = format_vnd_summary(price_vnd)
        guidance = price_guidance(
            service.dashboard_data.get("market", {}).get("area_comparisons", {}),
            payload,
            price_vnd,
        )
    except Exception as error:
        return HTTPStatus.INTERNAL_SERVER_ERROR, {
            "ok": False,
            "error": f"Không thể thực hiện dự đoán từ dữ liệu đã nhập ({error}).",
            "field_errors": {},
        }

    return HTTPStatus.OK, {
        "ok": True,
        "predicted_listing_price_vnd": round(price_vnd),
        **summary,
        "location": {
            key: payload.get(key)
            for key in ("province_name", "district_name", "ward_name")
        },
        "estimate_year": ESTIMATE_YEAR,
        "price_guidance": guidance,
    }


class HousePriceHandler(BaseHTTPRequestHandler):
    """HTTP handler cho giao diện web và API dự đoán."""

    def __init__(self, *args: Any, service: ModelService, web_dir: Path = WEB_DIR, **kwargs: Any) -> None:
        self.service = service
        self.web_dir = web_dir
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:
        # Không ghi dữ liệu request người dùng vào log chuẩn.
        pass

    def _send_json(self, status: int, data: dict[str, Any]) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_static(self, filename: str, content_type: str) -> None:
        target = (self.web_dir / filename).resolve()
        if not target.is_relative_to(self.web_dir.resolve()) or not target.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Không tìm thấy tài nguyên."})
            return
        content = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in STATIC_ROUTES:
            filename, content_type = STATIC_ROUTES[path]
            self._send_static(filename, content_type)
            return
        if path == "/api/health":
            self._send_json(
                HTTPStatus.OK,
                {"ok": True, "model_available": self.service.artifact is not None},
            )
            return
        if path == "/api/metadata":
            self._send_json(HTTPStatus.OK, self.service.metadata())
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Đường dẫn không tồn tại."})

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path != "/api/predict":
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Endpoint không tồn tại."})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Header Content-Length không hợp lệ."})
            return

        if content_length <= 0 or content_length > MAX_BODY_BYTES:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Kích thước dữ liệu gửi lên không hợp lệ."})
            return

        raw_bytes = self.rfile.read(content_length)
        try:
            payload = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Dữ liệu JSON không hợp lệ."})
            return

        status, response = handle_predict_request(payload, self.service)
        self._send_json(status, response)


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    artifact_path: Path = ARTIFACT,
    web_dir: Path = WEB_DIR,
) -> ThreadingHTTPServer:
    """Khởi tạo HTTP server (dùng được cho cả chạy thực tế và kiểm thử)."""
    service = ModelService(artifact_path=artifact_path)
    handler = partial(HousePriceHandler, service=service, web_dir=web_dir)
    return ThreadingHTTPServer((host, port), handler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy giao diện web dự đoán giá niêm yết nhà ở Việt Nam.")
    parser.add_argument("--host", default="127.0.0.1", help="Địa chỉ lắng nghe (mặc định: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Cổng HTTP (mặc định: 8000)")
    parser.add_argument("--artifact", type=Path, default=ARTIFACT, help="Đường dẫn tới artifact mô hình .pkl")
    args = parser.parse_args()

    server = create_server(host=args.host, port=args.port, artifact_path=args.artifact)
    print(f"Serving prediction app at http://{args.host}:{server.server_address[1]}")
    print("Press Ctrl+C to stop the server.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
