"""Kiểm thử cho CLI dự đoán, kiểm tra dữ liệu và máy chủ web."""

from __future__ import annotations

from http import HTTPStatus
import io
import json
from pathlib import Path
import unittest

from src.predict_house import (
    ARTIFACT,
    format_vnd_summary,
    is_extrapolated_date,
    predict_price,
)
from src.web_app import (
    HousePriceHandler,
    ModelService,
    WEB_DIR,
    handle_predict_request,
    validate_web_payload,
)


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_JSON = ROOT / "examples" / "house_input.json"


class _FakeRequest:
    def __init__(self, raw_bytes: bytes = b"") -> None:
        self._rfile = io.BytesIO(raw_bytes)
        self._wfile = io.BytesIO()

    def makefile(self, mode: str, *_args, **_kwargs):
        return self._rfile if "r" in mode else self._wfile

    def sendall(self, data: bytes) -> None:
        self._wfile.write(data)


def _invoke_handler(
    method: str,
    path: str,
    service: ModelService,
    body: bytes = b"",
) -> tuple[int, dict[str, str], bytes]:
    """Gọi trực tiếp HousePriceHandler trong bộ nhớ để kiểm tra HTTP routing/headers."""
    request_line = f"{method} {path} HTTP/1.1\r\nHost: localhost\r\n"
    if body:
        request_line += f"Content-Length: {len(body)}\r\nContent-Type: application/json\r\n"
    request_line += "\r\n"
    raw_req = request_line.encode("utf-8") + body
    fake_sock = _FakeRequest(raw_req)
    HousePriceHandler(fake_sock, ("127.0.0.1", 0), None, service=service, web_dir=WEB_DIR)
    raw_resp = fake_sock._wfile.getvalue()
    head, _, resp_body = raw_resp.partition(b"\r\n\r\n")
    lines = head.decode("utf-8").split("\r\n")
    status = int(lines[0].split(" ", 2)[1])
    headers = {k.lower(): v for k, v in (line.split(": ", 1) for line in lines[1:] if ": " in line)}
    return status, headers, resp_body


class PredictHelpersTest(unittest.TestCase):
    def test_format_vnd_summary(self) -> None:
        self.assertEqual(format_vnd_summary(8_500_000_000)["formatted_short"], "8,5 tỷ VND")
        self.assertEqual(format_vnd_summary(18_824_395_878)["formatted_short"], "18,82 tỷ VND")
        self.assertEqual(format_vnd_summary(18_824_395_878)["formatted_exact"], "18.824.395.878 VND")
        self.assertEqual(format_vnd_summary(850_000_000)["formatted_short"], "850 triệu VND")
        self.assertEqual(format_vnd_summary(950_000)["formatted_short"], "950.000 VND")

    def test_extrapolation_range(self) -> None:
        self.assertFalse(is_extrapolated_date("2025-06-01"))
        self.assertFalse(is_extrapolated_date("2026-03-15"))
        self.assertTrue(is_extrapolated_date("2025-05-31"))
        self.assertTrue(is_extrapolated_date("2026-04-01"))
        self.assertTrue(is_extrapolated_date("2026-11-29"))

    def test_validate_web_payload_minimal_and_errors(self) -> None:
        cleaned, errors = validate_web_payload({
            "area": "75.5",
            "floor_count": "",
            "province_name": "  ",
        })
        self.assertEqual(errors, {})
        self.assertEqual(cleaned["area"], 75.5)
        self.assertEqual(cleaned["published_at"], "2026-03-30")
        self.assertIsNone(cleaned["floor_count"])
        self.assertIsNone(cleaned["province_name"])

        _, bad_errors = validate_web_payload({
            "area": "0",
            "frontage_width": "-2",
            "bedroom_count": "-1",
        })
        self.assertIn("area", bad_errors)
        self.assertIn("frontage_width", bad_errors)
        self.assertIn("bedroom_count", bad_errors)
        with self.assertRaises(ValueError):
            validate_web_payload({"area": 80, "published_at": "2026-11-29"})

    def test_cli_example_prediction(self) -> None:
        payload = json.loads(EXAMPLE_JSON.read_text(encoding="utf-8"))
        price = predict_price(payload, ARTIFACT)
        self.assertEqual(round(price), 18824395878)


class WebHandlerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.service = ModelService(artifact_path=ARTIFACT)

    def test_static_and_metadata(self) -> None:
        status, headers, body = _invoke_handler("GET", "/", self.service)
        self.assertEqual(status, HTTPStatus.OK)
        self.assertIn("text/html", headers.get("content-type", ""))
        self.assertIn("Dự đoán giá niêm yết nhà ở Việt Nam", body.decode("utf-8"))
        self.assertIn("Năm ước tính", body.decode("utf-8"))
        self.assertNotIn("Ngày đăng tin", body.decode("utf-8"))
        self.assertNotIn("Mốc tham chiếu", body.decode("utf-8"))
        self.assertNotIn("Kết quả phụ thuộc vào dữ liệu đầu vào", body.decode("utf-8"))

        status_css, headers_css, _ = _invoke_handler("GET", "/styles.css", self.service)
        self.assertEqual(status_css, HTTPStatus.OK)
        self.assertIn("text/css", headers_css.get("content-type", ""))

        status_js, headers_js, _ = _invoke_handler("GET", "/app.js", self.service)
        self.assertEqual(status_js, HTTPStatus.OK)
        self.assertIn("javascript", headers_js.get("content-type", ""))

        status_image, headers_image, image_body = _invoke_handler(
            "GET", "/market-neighborhood.webp", self.service
        )
        self.assertEqual(status_image, HTTPStatus.OK)
        self.assertEqual(headers_image.get("content-type"), "image/webp")
        self.assertEqual(image_body[8:12], b"WEBP")

        status_dashboard, _, dashboard_body = _invoke_handler(
            "GET", "/dashboard_data.json", self.service
        )
        self.assertEqual(status_dashboard, HTTPStatus.OK)
        dashboard = json.loads(dashboard_body.decode("utf-8"))
        self.assertFalse(dashboard["test_used"])
        self.assertEqual(len(dashboard["market"]["by_province"]), 63)
        self.assertEqual(len(dashboard["evaluation"]["model_metrics"]), 6)

        status_meta, _, meta_body = _invoke_handler("GET", "/api/metadata", self.service)
        self.assertEqual(status_meta, HTTPStatus.OK)
        meta = json.loads(meta_body.decode("utf-8"))
        self.assertTrue(meta["model_available"])
        self.assertEqual(len(meta["categories"]["province_name"]), 63)
        self.assertEqual(len(meta["categories"]["house_direction"]), 12)

    def test_predict_example_and_minimal(self) -> None:
        example = json.loads(EXAMPLE_JSON.read_text(encoding="utf-8"))
        example.pop("published_at")
        status, _, body = _invoke_handler(
            "POST", "/api/predict", self.service, body=json.dumps(example).encode("utf-8")
        )
        self.assertEqual(status, HTTPStatus.OK)
        res = json.loads(body.decode("utf-8"))
        self.assertTrue(res["ok"])
        self.assertGreater(res["predicted_listing_price_vnd"], 0)
        self.assertTrue(res["formatted_short"].endswith("VND"))
        self.assertEqual(res["estimate_year"], 2026)
        self.assertEqual(res["location"]["province_name"], "Hồ Chí Minh")
        self.assertEqual(res["price_guidance"]["reference"]["area_band"], "80–<100 m²")
        self.assertGreater(res["price_guidance"]["reference"]["rows"], 30)

        minimal = json.dumps({
            "area": 60,
            "floor_count": "",
            "province_name": "",
        }).encode("utf-8")
        status_min, _, body_min = _invoke_handler("POST", "/api/predict", self.service, body=minimal)
        self.assertEqual(status_min, HTTPStatus.OK)
        res_min = json.loads(body_min.decode("utf-8"))
        self.assertTrue(res_min["ok"])
        self.assertGreater(res_min["predicted_listing_price_vnd"], 0)

    def test_predict_validation_error(self) -> None:
        bad = json.dumps({"area": -5}).encode("utf-8")
        status, _, body = _invoke_handler("POST", "/api/predict", self.service, body=bad)
        self.assertEqual(status, HTTPStatus.BAD_REQUEST)
        res = json.loads(body.decode("utf-8"))
        self.assertFalse(res["ok"])
        self.assertIn("area", res["field_errors"])


class MissingArtifactHandlerTest(unittest.TestCase):
    def test_missing_artifact_returns_friendly_error_without_fake_price(self) -> None:
        service = ModelService(artifact_path=ROOT / "models" / "does_not_exist.pkl")
        status_meta, _, meta_body = _invoke_handler("GET", "/api/metadata", service)
        self.assertEqual(status_meta, HTTPStatus.OK)
        meta = json.loads(meta_body.decode("utf-8"))
        self.assertFalse(meta["model_available"])
        self.assertIn("Không thể tải mô hình", meta["model_error"])

        payload = json.dumps({"area": 80}).encode("utf-8")
        status_pred, _, pred_body = _invoke_handler("POST", "/api/predict", service, body=payload)
        self.assertEqual(status_pred, HTTPStatus.SERVICE_UNAVAILABLE)
        res = json.loads(pred_body.decode("utf-8"))
        self.assertFalse(res["ok"])
        self.assertNotIn("predicted_listing_price_vnd", res)

        # Direct function check too
        code, direct_res = handle_predict_request({"area": 80}, service)
        self.assertEqual(code, HTTPStatus.SERVICE_UNAVAILABLE)
        self.assertFalse(direct_res["ok"])


if __name__ == "__main__":
    unittest.main()
