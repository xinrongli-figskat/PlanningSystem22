"""Lightweight Varghese 2016 pullout force surrogate model.

This module implements a lightweight literature-based surrogate estimator for
pedicle screw pullout strength using Varghese et al. 2016 Table 9 experimental
ExV values. It is intended for research decision-support and should not be
interpreted as patient-specific validated pullout force.
"""

import math

def _get_varghese_table9_dataset():
    """Return Table 9 ExV experimental pullout force data from Varghese et al. 2016."""
    return [
        {"reinsertion": 0, "density_kg_m3": 80, "insertion_depth_percent": 70, "insertion_angle_deg": 0, "experimental_pullout_force_n": 185},
        {"reinsertion": 0, "density_kg_m3": 80, "insertion_depth_percent": 80, "insertion_angle_deg": 10, "experimental_pullout_force_n": 205},
        {"reinsertion": 0, "density_kg_m3": 80, "insertion_depth_percent": 90, "insertion_angle_deg": 20, "experimental_pullout_force_n": 239},
        {"reinsertion": 0, "density_kg_m3": 80, "insertion_depth_percent": 100, "insertion_angle_deg": 30, "experimental_pullout_force_n": 221},
        {"reinsertion": 0, "density_kg_m3": 80, "insertion_depth_percent": 70, "insertion_angle_deg": 30, "experimental_pullout_force_n": 180},
        {"reinsertion": 0, "density_kg_m3": 80, "insertion_depth_percent": 80, "insertion_angle_deg": 20, "experimental_pullout_force_n": 186},
        {"reinsertion": 0, "density_kg_m3": 80, "insertion_depth_percent": 90, "insertion_angle_deg": 10, "experimental_pullout_force_n": 220},
        {"reinsertion": 0, "density_kg_m3": 80, "insertion_depth_percent": 100, "insertion_angle_deg": 0, "experimental_pullout_force_n": 286},
        {"reinsertion": 1, "density_kg_m3": 80, "insertion_depth_percent": 70, "insertion_angle_deg": 30, "experimental_pullout_force_n": 163},
        {"reinsertion": 1, "density_kg_m3": 80, "insertion_depth_percent": 80, "insertion_angle_deg": 20, "experimental_pullout_force_n": 129},
        {"reinsertion": 1, "density_kg_m3": 80, "insertion_depth_percent": 90, "insertion_angle_deg": 10, "experimental_pullout_force_n": 195},
        {"reinsertion": 1, "density_kg_m3": 80, "insertion_depth_percent": 100, "insertion_angle_deg": 0, "experimental_pullout_force_n": 229},
        {"reinsertion": 0, "density_kg_m3": 160, "insertion_depth_percent": 70, "insertion_angle_deg": 0, "experimental_pullout_force_n": 448},
        {"reinsertion": 0, "density_kg_m3": 160, "insertion_depth_percent": 80, "insertion_angle_deg": 10, "experimental_pullout_force_n": 508},
        {"reinsertion": 0, "density_kg_m3": 160, "insertion_depth_percent": 90, "insertion_angle_deg": 20, "experimental_pullout_force_n": 605},
        {"reinsertion": 0, "density_kg_m3": 160, "insertion_depth_percent": 100, "insertion_angle_deg": 30, "experimental_pullout_force_n": 479},
        {"reinsertion": 0, "density_kg_m3": 160, "insertion_depth_percent": 70, "insertion_angle_deg": 30, "experimental_pullout_force_n": 256},
        {"reinsertion": 0, "density_kg_m3": 160, "insertion_depth_percent": 80, "insertion_angle_deg": 20, "experimental_pullout_force_n": 451},
        {"reinsertion": 0, "density_kg_m3": 160, "insertion_depth_percent": 90, "insertion_angle_deg": 10, "experimental_pullout_force_n": 509},
        {"reinsertion": 0, "density_kg_m3": 160, "insertion_depth_percent": 100, "insertion_angle_deg": 0, "experimental_pullout_force_n": 745},
        {"reinsertion": 1, "density_kg_m3": 160, "insertion_depth_percent": 70, "insertion_angle_deg": 30, "experimental_pullout_force_n": 164},
        {"reinsertion": 1, "density_kg_m3": 160, "insertion_depth_percent": 80, "insertion_angle_deg": 20, "experimental_pullout_force_n": 351},
        {"reinsertion": 1, "density_kg_m3": 160, "insertion_depth_percent": 90, "insertion_angle_deg": 10, "experimental_pullout_force_n": 356},
        {"reinsertion": 1, "density_kg_m3": 160, "insertion_depth_percent": 100, "insertion_angle_deg": 0, "experimental_pullout_force_n": 645},
        {"reinsertion": 0, "density_kg_m3": 240, "insertion_depth_percent": 70, "insertion_angle_deg": 10, "experimental_pullout_force_n": 634},
        {"reinsertion": 0, "density_kg_m3": 240, "insertion_depth_percent": 80, "insertion_angle_deg": 0, "experimental_pullout_force_n": 879},
        {"reinsertion": 0, "density_kg_m3": 240, "insertion_depth_percent": 90, "insertion_angle_deg": 30, "experimental_pullout_force_n": 784},
        {"reinsertion": 0, "density_kg_m3": 240, "insertion_depth_percent": 100, "insertion_angle_deg": 20, "experimental_pullout_force_n": 829},
        {"reinsertion": 0, "density_kg_m3": 240, "insertion_depth_percent": 70, "insertion_angle_deg": 20, "experimental_pullout_force_n": 606},
        {"reinsertion": 0, "density_kg_m3": 240, "insertion_depth_percent": 80, "insertion_angle_deg": 30, "experimental_pullout_force_n": 628},
        {"reinsertion": 0, "density_kg_m3": 240, "insertion_depth_percent": 90, "insertion_angle_deg": 0, "experimental_pullout_force_n": 968},
        {"reinsertion": 0, "density_kg_m3": 240, "insertion_depth_percent": 100, "insertion_angle_deg": 10, "experimental_pullout_force_n": 958},
        {"reinsertion": 1, "density_kg_m3": 240, "insertion_depth_percent": 70, "insertion_angle_deg": 20, "experimental_pullout_force_n": 492},
        {"reinsertion": 1, "density_kg_m3": 240, "insertion_depth_percent": 80, "insertion_angle_deg": 30, "experimental_pullout_force_n": 512},
        {"reinsertion": 1, "density_kg_m3": 240, "insertion_depth_percent": 90, "insertion_angle_deg": 0, "experimental_pullout_force_n": 794},
        {"reinsertion": 1, "density_kg_m3": 240, "insertion_depth_percent": 100, "insertion_angle_deg": 10, "experimental_pullout_force_n": 774},
        {"reinsertion": 0, "density_kg_m3": 300, "insertion_depth_percent": 70, "insertion_angle_deg": 10, "experimental_pullout_force_n": 888},
        {"reinsertion": 0, "density_kg_m3": 300, "insertion_depth_percent": 80, "insertion_angle_deg": 0, "experimental_pullout_force_n": 1066},
        {"reinsertion": 0, "density_kg_m3": 300, "insertion_depth_percent": 90, "insertion_angle_deg": 30, "experimental_pullout_force_n": 1122},
        {"reinsertion": 0, "density_kg_m3": 300, "insertion_depth_percent": 100, "insertion_angle_deg": 20, "experimental_pullout_force_n": 1213},
        {"reinsertion": 0, "density_kg_m3": 300, "insertion_depth_percent": 70, "insertion_angle_deg": 20, "experimental_pullout_force_n": 806},
        {"reinsertion": 0, "density_kg_m3": 300, "insertion_depth_percent": 80, "insertion_angle_deg": 30, "experimental_pullout_force_n": 822},
        {"reinsertion": 0, "density_kg_m3": 300, "insertion_depth_percent": 90, "insertion_angle_deg": 0, "experimental_pullout_force_n": 1255},
        {"reinsertion": 0, "density_kg_m3": 300, "insertion_depth_percent": 100, "insertion_angle_deg": 10, "experimental_pullout_force_n": 1256},
        {"reinsertion": 1, "density_kg_m3": 300, "insertion_depth_percent": 70, "insertion_angle_deg": 20, "experimental_pullout_force_n": 572},
        {"reinsertion": 1, "density_kg_m3": 300, "insertion_depth_percent": 80, "insertion_angle_deg": 30, "experimental_pullout_force_n": 1005},
        {"reinsertion": 1, "density_kg_m3": 300, "insertion_depth_percent": 90, "insertion_angle_deg": 0, "experimental_pullout_force_n": 1065},
        {"reinsertion": 1, "density_kg_m3": 300, "insertion_depth_percent": 100, "insertion_angle_deg": 10, "experimental_pullout_force_n": 1216},
    ]




def _safe_float(value, default=0.0):
    """Convert input to a finite Python float, otherwise use default."""
    try:
        converted = float(value)
    except Exception:
        return float(default)
    if not math.isfinite(converted):
        return float(default)
    return float(converted)


def _clip(value, min_value, max_value):
    """Clip a numeric value and report whether clipping/defaulting happened."""
    invalid = False
    try:
        numeric_value = float(value)
        if not math.isfinite(numeric_value):
            invalid = True
            numeric_value = float(min_value)
    except Exception:
        invalid = True
        numeric_value = float(min_value)

    clipped_value = max(float(min_value), min(float(max_value), numeric_value))
    clipped = invalid or abs(clipped_value - numeric_value) > 1e-12
    return float(clipped_value), bool(clipped)


def _normalize_reinsertion(value):
    """Normalize reinsertion to 0 or 1."""
    invalid = False
    try:
        numeric_value = float(value)
        if not math.isfinite(numeric_value):
            invalid = True
            numeric_value = 0.0
    except Exception:
        invalid = True
        numeric_value = 0.0
    normalized = 1 if numeric_value >= 0.5 else 0
    clipped = invalid or numeric_value not in (0.0, 1.0)
    return int(normalized), bool(clipped)


def _normalize_feature_vector(
    density_kg_m3,
    insertion_depth_percent,
    insertion_angle_deg,
    reinsertion,
):
    """Normalize feature vector before distance calculation."""
    density_norm = (_safe_float(density_kg_m3, 80.0) - 80.0) / (300.0 - 80.0)
    depth_norm = (_safe_float(insertion_depth_percent, 70.0) - 70.0) / (100.0 - 70.0)
    angle_norm = _safe_float(insertion_angle_deg, 0.0) / 30.0
    reinsertion_norm = float(int(reinsertion))
    return [
        float(density_norm),
        float(depth_norm),
        float(angle_norm),
        float(reinsertion_norm),
    ]


def _make_nearest_point(row, distance, weight=0.0):
    """Build a JSON-friendly nearest point record."""
    return {
        "density_kg_m3": float(row["density_kg_m3"]),
        "insertion_depth_percent": float(row["insertion_depth_percent"]),
        "insertion_angle_deg": float(row["insertion_angle_deg"]),
        "reinsertion": int(row["reinsertion"]),
        "experimental_pullout_force_n": float(row["experimental_pullout_force_n"]),
        "distance": float(distance),
        "weight": float(weight),
    }


def _inverse_distance_predict(
    query,
    dataset,
    power=2.0,
    k_nearest=8,
):
    """Predict pullout force using inverse distance weighted interpolation."""
    power = max(_safe_float(power, 2.0), 1e-8)
    k_nearest = min(8, max(1, int(_safe_float(k_nearest, 8))))

    query_vector = _normalize_feature_vector(
        query.get("density_kg_m3"),
        query.get("insertion_depth_percent"),
        query.get("insertion_angle_deg"),
        query.get("reinsertion"),
    )

    nearest_points = []
    for row in dataset:
        row_vector = _normalize_feature_vector(
            row.get("density_kg_m3"),
            row.get("insertion_depth_percent"),
            row.get("insertion_angle_deg"),
            row.get("reinsertion"),
        )
        distance = math.sqrt(
            sum((query_value - row_value) ** 2 for query_value, row_value in zip(query_vector, row_vector))
        )
        nearest_points.append(_make_nearest_point(row, distance, 0.0))

    nearest_points.sort(key=lambda item: item["distance"])
    nearest_points = nearest_points[:k_nearest]

    if nearest_points and nearest_points[0]["distance"] < 1e-8:
        nearest_points[0]["weight"] = 1.0
        for point in nearest_points[1:]:
            point["weight"] = 0.0
        return float(nearest_points[0]["experimental_pullout_force_n"]), nearest_points, True

    weight_sum = 0.0
    weighted_force_sum = 0.0
    for point in nearest_points:
        weight = 1.0 / (point["distance"] ** power)
        point["weight"] = float(weight)
        weight_sum += weight
        weighted_force_sum += weight * point["experimental_pullout_force_n"]

    if weight_sum <= 0:
        return None, nearest_points, False
    return float(weighted_force_sum / weight_sum), nearest_points, False


def _default_error_result(error_message):
    """Return a JSON-friendly safe default result when prediction fails."""
    return {
        "estimated_pullout_force_n": None,
        "pullout_model_type": "varghese_2016_inverse_distance_surrogate",
        "density_kg_m3": None,
        "insertion_depth_percent": None,
        "insertion_angle_deg": None,
        "reinsertion": None,
        "input_clipped": True,
        "exact_match": False,
        "prediction_note": "Prediction failed; see error_message.",
        "nearest_points": [],
        "interpolation_power": 2.0,
        "k_nearest": 8,
        "source_dataset": "Varghese et al. 2016 Table 9 experimental ExV values",
        "features_used": [
            "density_kg_m3",
            "insertion_depth_percent",
            "insertion_angle_deg",
            "reinsertion",
        ],
        "reference": "Varghese et al., 2016",
        "is_experiment_based_surrogate": True,
        "limitation": "Model is based on polyurethane foam experimental data and should not be interpreted as patient-specific validated pullout force.",
        "error_message": str(error_message),
    }


def estimate_pullout_force_varghese_surrogate(
    density_kg_m3,
    insertion_depth_percent,
    insertion_angle_deg=0.0,
    reinsertion=0,
):
    """Estimate pullout force from Varghese Table 9 using IDW interpolation."""
    print("[VARGHESE-SURROGATE] start")
    raw_input = {
        "density_kg_m3": density_kg_m3,
        "insertion_depth_percent": insertion_depth_percent,
        "insertion_angle_deg": insertion_angle_deg,
        "reinsertion": reinsertion,
    }
    print("[VARGHESE-SURROGATE] input:", raw_input)

    try:
        density_kg_m3, density_clipped = _clip(density_kg_m3, 80.0, 300.0)
        insertion_depth_percent, depth_clipped = _clip(insertion_depth_percent, 70.0, 100.0)
        insertion_angle_deg, angle_clipped = _clip(insertion_angle_deg, 0.0, 30.0)
        reinsertion, reinsertion_clipped = _normalize_reinsertion(reinsertion)

        clipped_input = {
            "density_kg_m3": float(density_kg_m3),
            "insertion_depth_percent": float(insertion_depth_percent),
            "insertion_angle_deg": float(insertion_angle_deg),
            "reinsertion": int(reinsertion),
        }
        print("[VARGHESE-SURROGATE] clipped input:", clipped_input)

        query = {
            "density_kg_m3": density_kg_m3,
            "insertion_depth_percent": insertion_depth_percent,
            "insertion_angle_deg": insertion_angle_deg,
            "reinsertion": reinsertion,
        }
        prediction, nearest_points, exact_match = _inverse_distance_predict(
            query=query,
            dataset=_get_varghese_table9_dataset(),
            power=2.0,
            k_nearest=8,
        )
        estimated_pullout_force_n = None
        if prediction is not None:
            estimated_pullout_force_n = round(float(prediction), 2)

        prediction_note = (
            "Exact experimental point found in Varghese Table 9."
            if exact_match
            else "Interpolated from nearest Varghese Table 9 experimental points."
        )
        result = {
            "estimated_pullout_force_n": estimated_pullout_force_n,
            "pullout_model_type": "varghese_2016_inverse_distance_surrogate",
            "density_kg_m3": float(density_kg_m3),
            "insertion_depth_percent": float(insertion_depth_percent),
            "insertion_angle_deg": float(insertion_angle_deg),
            "reinsertion": int(reinsertion),
            "input_clipped": bool(density_clipped or depth_clipped or angle_clipped or reinsertion_clipped),
            "exact_match": bool(exact_match),
            "prediction_note": prediction_note,
            "nearest_points": nearest_points[:8],
            "interpolation_power": 2.0,
            "k_nearest": 8,
            "source_dataset": "Varghese et al. 2016 Table 9 experimental ExV values",
            "features_used": [
                "density_kg_m3",
                "insertion_depth_percent",
                "insertion_angle_deg",
                "reinsertion",
            ],
            "reference": "Varghese et al., 2016",
            "is_experiment_based_surrogate": True,
            "limitation": "Model is based on polyurethane foam experimental data and should not be interpreted as patient-specific validated pullout force."
        }
        print("[VARGHESE-SURROGATE] estimated_pullout_force_n:", estimated_pullout_force_n)
        print("[VARGHESE-SURROGATE] done")
        return result
    except Exception as exc:
        result = _default_error_result(exc)
        print("[VARGHESE-SURROGATE] clipped input:", None)
        print("[VARGHESE-SURROGATE] estimated_pullout_force_n:", None)
        print("[VARGHESE-SURROGATE] done")
        return result


def _print_test_summary(name, result):
    """Print compact test output for manual verification."""
    print("case name:", name)
    print("estimated_pullout_force_n:", result.get("estimated_pullout_force_n"))
    print("exact_match:", result.get("exact_match"))
    print("input_clipped:", result.get("input_clipped"))
    print("prediction_note:", result.get("prediction_note"))
    print("nearest_points first 3:", result.get("nearest_points", [])[:3])


if __name__ == "__main__":
    dataset = _get_varghese_table9_dataset()
    print("dataset size:", len(dataset))
    print("first row:", dataset[0])
    print("last row:", dataset[-1])

    test_cases = {
        "A": {
            "density_kg_m3": 300,
            "insertion_depth_percent": 70,
            "insertion_angle_deg": 0,
            "reinsertion": 0,
        },
        "B": {
            "density_kg_m3": 300,
            "insertion_depth_percent": 70,
            "insertion_angle_deg": 10,
            "reinsertion": 0,
        },
        "C": {
            "density_kg_m3": 160,
            "insertion_depth_percent": 100,
            "insertion_angle_deg": 0,
            "reinsertion": 0,
        },
        "D": {
            "density_kg_m3": 432.7,
            "insertion_depth_percent": 58.08,
            "insertion_angle_deg": 0,
            "reinsertion": 0,
        },
    }
    for name, params in test_cases.items():
        result = estimate_pullout_force_varghese_surrogate(**params)
        _print_test_summary(name, result)
