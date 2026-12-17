"""Run inference on a synthetic record (not a real collision or safety decision)."""
import pandas as pd
from src.features import CLASS_NAMES, MODELS_DIR, load_pipeline, time_of_day_band

def sample_record():
    return pd.DataFrame([{
        "speed_limit": 30, "number_of_vehicles": 2,
        "latitude": 51.507, "longitude": -0.128,
        "collision_hour": 14, "collision_month": 6, "is_weekend": 0,
        "road_type_label": "Single carriageway", "first_road_class_label": "A",
        "urban_or_rural_area_label": "Urban", "light_conditions_label": "Daylight",
        "weather_conditions_label": "Fine no high winds", "road_surface_conditions_label": "Dry",
        "junction_detail_label": "Not at junction", "junction_control_label": "Give way or uncontrolled",
        "time_of_day_band": time_of_day_band(14),
    }])

if __name__ == "__main__":
    pipeline = load_pipeline(MODELS_DIR / "best_model_pipeline.joblib")
    X = sample_record()
    print("Predicted class:", CLASS_NAMES[int(pipeline.predict(X)[0])])
    print("Uncalibrated class scores:", dict(zip(CLASS_NAMES, pipeline.predict_proba(X)[0])))
