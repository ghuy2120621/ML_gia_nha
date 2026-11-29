"""So sánh giá với các tin tổng hợp cùng khu vực và khoảng diện tích."""

from __future__ import annotations

from typing import Any


AREA_BANDS = (
    (0.0, 40.0, "Dưới 40 m²"),
    (40.0, 60.0, "40–<60 m²"),
    (60.0, 80.0, "60–<80 m²"),
    (80.0, 100.0, "80–<100 m²"),
    (100.0, 150.0, "100–<150 m²"),
    (150.0, 200.0, "150–<200 m²"),
    (200.0, 300.0, "200–<300 m²"),
    (300.0, float("inf"), "Từ 300 m²"),
)
MIN_COMPARABLE_LISTINGS = 30


def area_band_for(area: float) -> str:
    for lower, upper, label in AREA_BANDS:
        if lower <= area < upper:
            return label
    raise ValueError("Diện tích phải lớn hơn 0.")


def price_guidance(
    aggregates: dict[str, list[dict[str, Any]]],
    payload: dict[str, Any],
    predicted_price_vnd: float,
) -> dict[str, Any]:
    """So sánh mức dự đoán với trung vị tin cùng khoảng diện tích và vị trí."""
    area = float(payload["area"])
    band = area_band_for(area)
    province = payload.get("province_name")
    district = payload.get("district_name")

    district_rows = aggregates.get("by_district", [])
    province_rows = aggregates.get("by_province", [])
    national_rows = aggregates.get("national", [])
    exact = [
        row for row in district_rows
        if row["province_name"] == province
        and row["district_name"] == district
        and row["area_band"] == band
        and row["rows"] >= MIN_COMPARABLE_LISTINGS
    ] if province and district else []
    local = [
        row for row in province_rows
        if row["province_name"] == province
        and row["area_band"] == band
        and row["rows"] >= MIN_COMPARABLE_LISTINGS
    ] if province else []
    national = [
        row for row in national_rows
        if row["area_band"] == band and row["rows"] >= MIN_COMPARABLE_LISTINGS
    ]

    if exact:
        reference, scope = exact[0], "Quận/huyện đã chọn"
    elif local:
        reference, scope = local[0], "Tỉnh/thành đã chọn"
    elif national:
        reference, scope = national[0], "Toàn bộ dữ liệu"
    else:
        reference, scope = None, None

    predicted_per_m2 = predicted_price_vnd / area
    if reference and reference.get("median_price_per_m2_vnd"):
        delta_pct = (
            predicted_per_m2 / reference["median_price_per_m2_vnd"] - 1
        ) * 100
        reference_result = {
            "scope": scope,
            "area_band": band,
            "rows": reference["rows"],
            "median_listing_price_vnd": reference["median_listing_price_vnd"],
            "median_price_per_m2_vnd": reference["median_price_per_m2_vnd"],
            "predicted_price_per_m2_vnd": predicted_per_m2,
            "difference_pct": delta_pct,
        }
    else:
        reference_result = None

    candidates = []
    if province:
        similar_scope = f"Cùng tỉnh/thành · {band}"
        if predicted_per_m2 > 0:
            candidates = [
                row for row in district_rows
                if row["province_name"] == province
                and row["area_band"] == band
                and row["rows"] >= MIN_COMPARABLE_LISTINGS
                and row["district_name"] != district
                and row.get("median_price_per_m2_vnd") is not None
            ]
    else:
        similar_scope = f"Các tỉnh/thành · {band}"
        if predicted_per_m2 > 0:
            candidates = [
                row for row in province_rows
                if row["area_band"] == band
                and row["rows"] >= MIN_COMPARABLE_LISTINGS
                and row.get("median_price_per_m2_vnd") is not None
            ]

    cheaper = [
        row for row in candidates
        if row["median_price_per_m2_vnd"] < predicted_per_m2
    ]
    ranked = sorted(
        cheaper or candidates,
        key=lambda item: abs(item["median_price_per_m2_vnd"] - predicted_per_m2),
    )[:3]
    suggestions = []
    for row in ranked:
        delta = (row["median_price_per_m2_vnd"] / predicted_per_m2 - 1) * 100
        suggestions.append({
            "name": row.get("district_name") or row["province_name"],
            "median_listing_price_vnd": row["median_listing_price_vnd"],
            "median_price_per_m2_vnd": row["median_price_per_m2_vnd"],
            "rows": row["rows"],
            "difference_pct": delta,
        })

    return {
        "area_band": band,
        "reference": reference_result,
        "similar_scope": similar_scope,
        "suggestion_type": "lower_price" if cheaper else "closest_price",
        "similar_areas": suggestions,
    }
