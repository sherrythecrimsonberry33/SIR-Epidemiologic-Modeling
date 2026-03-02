"""
export_json.py


commands used:
    py -3 src/export_json.py
    py -3 src/export_json.py --csv_path compact.csv --checkpoint models/best_lstm.pt --output_dir web/public/predictions
"""

import argparse
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from tqdm import tqdm

from src.data_loader import get_eligible_countries, load_compact
from src.predict import load_model, predict_country


def export_all(
    csv_path: str = "compact.csv",
    checkpoint_path: str = "models/best_lstm.pt",
    output_dir: str = "web/public/predictions",
    n_mc_passes: int = 50,
    forecast_days: int = 90,
    device: str = "cpu",
) -> None:

    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading model from {checkpoint_path} ...")
    model, country_registry = load_model(checkpoint_path, device=device)

    print(f"Loading data from {csv_path} ...")
    df_all = load_compact(csv_path)

    # Only export countries that are both eligible AND in the model registry
    eligible = get_eligible_countries(df_all)
    exportable = [c for c in eligible if c in country_registry]
    print(f"Exporting {len(exportable)} countries ...")

    failed = []
    for country in tqdm(exportable, desc="Exporting"):
        try:
            result = predict_country(
                country, df_all, model, country_registry,
                n_mc_passes=n_mc_passes,
                forecast_days=forecast_days,
                device=device,
            )
            # Use ISO code as filename
            iso = df_all[df_all["country"] == country]["code"].iloc[0]
            out_path = os.path.join(output_dir, f"{iso}.json")
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(result, f, separators=(",", ":"))
        except Exception as e:
            print(f"\nWARN: {country} failed: {e}")
            failed.append(country)

    # Write country index for the frontend dropdown
    index = []
    for country in exportable:
        if country in failed:
            continue
        iso_series = df_all[df_all["country"] == country]["code"]
        if iso_series.empty:
            continue
        iso = iso_series.iloc[0]
        continent_series = df_all[df_all["country"] == country]["continent"]
        continent = continent_series.iloc[0] if not continent_series.empty else ""
        index.append({"country": country, "iso": str(iso), "continent": str(continent)})

    index.sort(key=lambda x: x["country"])
    index_path = os.path.join(output_dir, "_index.json")
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(index, f, separators=(",", ":"))

    n_success = len(exportable) - len(failed)
    print(f"\nExport complete: {n_success} countries written to {output_dir}/")
    if failed:
        print(f"Failed ({len(failed)}): {failed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export SIR+LSTM predictions to JSON")
    parser.add_argument("--csv_path", default="compact.csv")
    parser.add_argument("--checkpoint", default="models/best_lstm.pt")
    parser.add_argument("--output_dir", default="web/public/predictions")
    parser.add_argument("--n_mc_passes", type=int, default=50)
    parser.add_argument("--forecast_days", type=int, default=90)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    export_all(
        csv_path=args.csv_path,
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        n_mc_passes=args.n_mc_passes,
        forecast_days=args.forecast_days,
        device=args.device,
    )
