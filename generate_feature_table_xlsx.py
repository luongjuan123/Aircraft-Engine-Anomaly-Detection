#!/usr/bin/env python3
"""
Generate an Excel workbook (feature_definitions.xlsx) containing all 105 features
with their Name, Meaning, and Measure (Unit / Formulation).
"""

from pathlib import Path
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

BASE_SENSORS = {
    "AILERON_LH": {
        "desc": "Left aileron surface deflection (roll control)",
        "unit": "Degrees (°)",
    },
    "AILERON_RH": {
        "desc": "Right aileron surface deflection (roll control)",
        "unit": "Degrees (°)",
    },
    "ANGLE_OF_ATTACK": {
        "desc": "Aerodynamic angle of attack between chord line and relative airflow",
        "unit": "Degrees (°)",
    },
    "BARO_ALTITUDE": {
        "desc": "Barometric corrected pressure altitude above mean sea level",
        "unit": "Feet (ft)",
    },
    "COMPUTED_AIRSPEED": {
        "desc": "Computed indicated airspeed of the aircraft",
        "unit": "Knots (kts)",
    },
    "SELECTED_COURSE": {
        "desc": "Autopilot / navigation system selected course setting",
        "unit": "Degrees (°)",
    },
    "DRIFT_ANGLE": {
        "desc": "Angular drift difference between heading and actual ground track",
        "unit": "Degrees (°)",
    },
    "ELEVATOR_LEFT": {
        "desc": "Left elevator surface deflection (pitch control)",
        "unit": "Degrees (°)",
    },
    "TE_FLAP_POSITION": {
        "desc": "Trailing edge flap deployment setting / extension position",
        "unit": "Discrete detent position",
    },
    "GLIDESLOPE_DEVIATION": {
        "desc": "Vertical angular displacement from the ILS 3-degree glide path",
        "unit": "% full-scale deflection (dots)",
    },
    "SELECTED_HEADING": {
        "desc": "Flight director / autopilot selected heading target",
        "unit": "Degrees (°)",
    },
    "LOCALIZER_DEVIATION": {
        "desc": "Lateral angular displacement from the ILS runway centerline",
        "unit": "% full-scale deflection (dots)",
    },
    "CORE_SPEED_AVG": {
        "desc": "Low-pressure (LP) compressor core spool rotational speed (N1)",
        "unit": "% of maximum RPM (% N1)",
    },
    "TOTAL_PRESSURE": {
        "desc": "Pitot stagnation / total air pressure",
        "unit": "Millibars (mbar)",
    },
    "PITCH_ANGLE": {
        "desc": "Aircraft nose pitch attitude relative to horizon",
        "unit": "Degrees (°)",
    },
    "ROLL_ANGLE": {
        "desc": "Aircraft bank / roll attitude angle relative to horizon",
        "unit": "Degrees (°)",
    },
    "RUDDER_POSITION": {
        "desc": "Rudder surface deflection (yaw control)",
        "unit": "Degrees (°)",
    },
    "TRUE_HEADING": {
        "desc": "Geographic true heading angle of the aircraft",
        "unit": "Degrees (°)",
    },
    "VERT_ACCELERATION": {
        "desc": "Normal-axis vertical load factor / acceleration",
        "unit": "g force (1 g ≈ 9.81 m/s²)",
    },
    "WIND_SPEED": {
        "desc": "Ambient atmospheric wind velocity calculated by air data computer",
        "unit": "Knots (kts)",
    },
}

AGG_INFO = {
    "mean": ("160-second time-averaged mean of", "time average"),
    "std": ("160-second standard deviation / variability of", "standard deviation"),
    "min": ("Minimum extreme value reached during the 160-second approach for", "minimum"),
    "max": ("Maximum peak value reached during the 160-second approach for", "maximum"),
    "slope": ("Linear temporal rate of change (trend) across the 160-second approach for", "per second (linear slope)"),
}

DOMAIN_FEATURES = {
    "glideslope_rms": {
        "meaning": "Overall root-mean-square vertical deviation from nominal ILS glide path (tracking stability)",
        "measure": "% full-scale deflection (RMS = sqrt(mean(GLIDESLOPE_DEV²)))",
    },
    "localizer_rms": {
        "meaning": "Overall root-mean-square lateral deviation from runway centerline beam (approach alignment stability)",
        "measure": "% full-scale deflection (RMS = sqrt(mean(LOCALIZER_DEV²)))",
    },
    "airspeed_delta": {
        "meaning": "Net airspeed change from start of the 160-second approach to stabilization/touchdown",
        "measure": "Knots (kts) [Airspeed_t=160 - Airspeed_t=0]",
    },
    "flap_deploy_time_frac": {
        "meaning": "Fraction of approach elapsed before trailing edge flaps reach >= 90% of maximum deployment",
        "measure": "Dimensionless ratio in [0.0, 1.0] (t_deploy / 160 s)",
    },
    "core_speed_range": {
        "meaning": "Dynamic engine compressor speed range spanned during approach (engine throttle responsiveness)",
        "measure": "% of maximum RPM [max(N1) - min(N1)]",
    },
}


def build_feature_table():
    rows = []
    idx = 0

    # 1. Statistical Aggregations (20 sensors x 5 stats = 100 features)
    for stat, (desc_prefix, unit_suffix) in AGG_INFO.items():
        for sensor_name, sinfo in BASE_SENSORS.items():
            feat_name = f"{sensor_name}_{stat}"
            meaning = f"{desc_prefix} {sinfo['desc']}."
            measure = f"{sinfo['unit']} ({unit_suffix})"
            category = "Engine & Propulsion" if sensor_name in ["CORE_SPEED_AVG", "TOTAL_PRESSURE"] else \
                       "Flight Controls" if "AILERON" in sensor_name or "ELEVATOR" in sensor_name or "RUDDER" in sensor_name or "FLAP" in sensor_name else \
                       "Navigation & Guidance" if "HEADING" in sensor_name or "COURSE" in sensor_name or "DEVIATION" in sensor_name else \
                       "Flight Dynamics & Environment"
            rows.append({
                "index": idx,
                "name": feat_name,
                "category": category,
                "meaning": meaning,
                "measure": measure,
            })
            idx += 1

    # 2. Domain Engineered Features (5 features)
    for feat_name, finfo in DOMAIN_FEATURES.items():
        rows.append({
            "index": idx,
            "name": feat_name,
            "category": "Domain-Engineered Summary",
            "meaning": finfo["meaning"],
            "measure": finfo["measure"],
        })
        idx += 1

    return rows


def export_xlsx(rows, output_path: Path):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Feature Definitions"

    # Ensure grid lines are visible
    ws.views.sheetView[0].showGridLines = True

    # Header styling
    header_fill = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    subhead_font = Font(name="Calibri", size=10, italic=True, color="595959")
    data_font = Font(name="Calibri", size=10)
    name_font = Font(name="Consolas", size=9.5, bold=True, color="1F4E79")

    thin_border_side = Side(border_style="thin", color="D9D9D9")
    thin_border = Border(left=thin_border_side, right=thin_border_side, top=thin_border_side, bottom=thin_border_side)

    zebra_fill = PatternFill(start_color="F9FAFB", end_color="F9FAFB", fill_type="solid")
    white_fill = PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")

    headers = ["Feature Index", "Feature Name", "Category", "Meaning / Description", "Measure / Engineering Unit"]
    ws.append(headers)

    header_row = ws[1]
    for cell in header_row:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 28

    for r in rows:
        row_idx = r["index"] + 2
        fill = zebra_fill if r["index"] % 2 == 1 else white_fill
        ws.append([
            r["index"],
            r["name"],
            r["category"],
            r["meaning"],
            r["measure"],
        ])

        ws.cell(row=row_idx, column=1).alignment = Alignment(horizontal="center", vertical="center")
        ws.cell(row=row_idx, column=1).font = data_font

        ws.cell(row=row_idx, column=2).alignment = Alignment(horizontal="left", vertical="center")
        ws.cell(row=row_idx, column=2).font = name_font

        ws.cell(row=row_idx, column=3).alignment = Alignment(horizontal="center", vertical="center")
        ws.cell(row=row_idx, column=3).font = data_font

        ws.cell(row=row_idx, column=4).alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
        ws.cell(row=row_idx, column=4).font = data_font

        ws.cell(row=row_idx, column=5).alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
        ws.cell(row=row_idx, column=5).font = data_font

        for col in range(1, 6):
            cell = ws.cell(row=row_idx, column=col)
            cell.fill = fill
            cell.border = thin_border

        ws.row_dimensions[row_idx].height = 22

    # Column widths
    ws.column_dimensions["A"].width = 14
    ws.column_dimensions["B"].width = 30
    ws.column_dimensions["C"].width = 28
    ws.column_dimensions["D"].width = 75
    ws.column_dimensions["E"].width = 45

    output_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(output_path)
    print(f"Exported {len(rows)} features to {output_path}")


def main():
    base_dir = Path(__file__).resolve().parent
    rows = build_feature_table()
    out_xlsx = base_dir / "feature_definitions.xlsx"
    export_xlsx(rows, out_xlsx)


if __name__ == "__main__":
    main()
