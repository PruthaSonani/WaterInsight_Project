"""WaterInsight — residential water consumption intelligence."""
from html import escape
import json
import calendar
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
# Model feature and prediction logic (same formulas as notebooks 04–06).
INPUTS = ['population', 'households', 'single_family_pct', 'small_multifamily_pct', 'apartment_pct',
          'avg_temp_c', 'rainfall_mm', 'humidity_pct']

HISTORY_INPUTS = ['prev12_avg_lpcd', 'same_month_last_year_lpcd']

FEATURES = ['avg_household_size', 'single_family_pct', 'small_multifamily_pct', 'apartment_pct', 'avg_temp_c',
            'rainfall_mm', 'humidity_pct', 'log_rain', 'heat_above_20', 'heat_x_house_share', 'dry_heat',
            'vpd_from_inputs', 'log_population', 'log_households']

FORECAST_FEATURES = FEATURES + ['log_same_month_last_year', 'log_prev12_avg', 'seasonal_index']

LABELS = {'population': 'Total population', 'households': 'Total households',
          'single_family_pct': 'Individual homes (%)', 'small_multifamily_pct': 'Small multifamily (2–4 units) (%)',
          'apartment_pct': 'Apartments (5+ units) (%)', 'avg_temp_c': 'Average temperature (°C)',
          'rainfall_mm': 'Monthly rainfall (mm)', 'humidity_pct': 'Relative humidity (%)',
          'avg_household_size': 'People per household', 'log_rain': 'Log rainfall', 'heat_above_20': 'Heat above 20 °C',
          'heat_x_house_share': 'Heat × individual home share', 'dry_heat': 'Dry heat',
          'vpd_from_inputs': 'Vapour pressure deficit', 'log_population': 'Log population',
          'log_households': 'Log households',
          'prev12_avg_lpcd': 'Last 12 months average use (L/person/day)',
          'same_month_last_year_lpcd': 'Same month last year use (L/person/day)',
          'log_same_month_last_year': 'Log same month last year use', 'log_prev12_avg': 'Log last 12 months average use',
          'seasonal_index': 'Seasonal index (same month ÷ 12-month average)'}

def build_features(data):
    x = data[INPUTS].copy().astype(float)
    x['avg_household_size'] = x.population / x.households
    x['log_population'] = np.log(x.population)
    x['log_households'] = np.log(x.households)
    x['log_rain'] = np.log1p(x.rainfall_mm)
    x['heat_above_20'] = np.maximum(x.avg_temp_c - 20, 0)
    x['heat_x_house_share'] = x.heat_above_20 * x.single_family_pct / 100
    x['dry_heat'] = x.heat_above_20 / (1 + x.rainfall_mm / 30)
    x['vpd_from_inputs'] = .6108 * np.exp(17.27 * x.avg_temp_c / (x.avg_temp_c + 237.3)) * (1 - x.humidity_pct / 100)
    return x[FEATURES]

def build_forecast_features(data):
    x = build_features(data)
    same = data['same_month_last_year_lpcd'].astype(float).values
    avg12 = data['prev12_avg_lpcd'].astype(float).values
    x['log_same_month_last_year'] = np.log(same)
    x['log_prev12_avg'] = np.log(avg12)
    x['seasonal_index'] = np.log(same / avg12)
    return x[FORECAST_FEATURES]

def forecast_to_lpcd(log_change, data):
    return np.exp(log_change) * data['same_month_last_year_lpcd'].values

def volume_to_lpcd(volume_m3, population, days):
    """Convert a total residential volume (m³) for a period into litres per person per day."""
    if not all(np.isfinite([volume_m3, population, days])) or volume_m3 < 0 or population <= 0 or days <= 0:
        raise ValueError("Volume must be nonnegative and historical population and days must be positive.")
    return volume_m3 * 1000 / days / population

def validate_inputs(values, ranges=None, with_history=False):
    x = pd.Series(values, dtype=float)
    keys = INPUTS + (HISTORY_INPUTS if with_history else [])
    errors, warnings = [], []
    if not np.isfinite(x[keys]).all():
        errors.append('Every input must be a finite number.')
        return errors, warnings
    if x.population <= 0 or x.households <= 0:
        errors.append('Population and households must be positive.')
    if x.households > x.population:
        errors.append('Households cannot exceed population.')
    shares = x[['single_family_pct', 'small_multifamily_pct', 'apartment_pct']]
    if not shares.between(0, 100).all() or not np.isclose(shares.sum(), 100, atol=.01):
        errors.append('The three housing percentages must add up to 100%.')
    if x.rainfall_mm < 0 or not 0 <= x.humidity_pct <= 100:
        errors.append('Rainfall must be nonnegative and humidity must be 0–100%.')
    if not -30 <= x.avg_temp_c <= 55:
        errors.append('Temperature must be within −30 to 55 °C.')
    if with_history and not (x[HISTORY_INPUTS] > 0).all():
        errors.append('Past consumption values must be greater than zero.')
    if not errors and ranges:
        for k in keys:
            if k in ranges and (x[k] < ranges[k]['min'] or x[k] > ranges[k]['max']):
                warnings.append(f'{LABELS[k]} is outside the training range.')
        size = x.population / x.households
        if not ranges['avg_household_size']['min'] <= size <= ranges['avg_household_size']['max']:
            warnings.append('Average household size is outside the training range.')
        if with_history and 'seasonal_ratio' in ranges:
            ratio = x.same_month_last_year_lpcd / x.prev12_avg_lpcd
            if not ranges['seasonal_ratio']['min'] <= ratio <= ranges['seasonal_ratio']['max']:
                warnings.append('Same-month use compared with the 12-month average is unusual for the training data. '
                                'Check that both values use L/person/day.')
    return errors, warnings

def _outputs(lpcd, population, households, low=None, high=None):
    size = population / households
    out = {'per_person_l': lpcd, 'per_household_l': lpcd * size, 'total_daily_l': lpcd * population,
           'total_daily_m3': lpcd * population / 1000, 'total_monthly_l': lpcd * population * 30,
           'total_monthly_m3': lpcd * population * 30 / 1000}
    if low is not None:
        out.update({'per_person_low': low, 'per_person_high': high,
                    'total_monthly_m3_low': low * population * 30 / 1000,
                    'total_monthly_m3_high': high * population * 30 / 1000})
    return out

def predict_forecast(model, values, interval=None):
    """Main prediction with past consumption. interval = (low, high) log-ratio quantiles."""
    errors, _ = validate_inputs(values, with_history=True)
    if errors:
        raise ValueError('; '.join(errors))
    row = pd.DataFrame([values])
    lpcd = float(forecast_to_lpcd(model.predict(build_forecast_features(row)), row)[0])
    low, high = (lpcd * np.exp(interval[0]), lpcd * np.exp(interval[1])) if interval else (None, None)
    return _outputs(lpcd, float(values['population']), float(values['households']), low, high)

def predict_benchmark(model, values, interval=None):
    """Fallback without history: model predicts L/household/day from the eight inputs."""
    errors, _ = validate_inputs(values)
    if errors:
        raise ValueError('; '.join(errors))
    n, h = float(values['population']), float(values['households'])
    lphd = max(0., float(model.predict(build_features(pd.DataFrame([values])))[0]))
    lpcd = lphd * h / n
    low, high = (lpcd * np.exp(interval[0]), lpcd * np.exp(interval[1])) if interval else (None, None)
    return _outputs(lpcd, n, h, low, high)

st.set_page_config(page_title="WaterInsight", page_icon="💧", layout="wide", initial_sidebar_state="expanded")
st.markdown(f"<style>{(APP_DIR / 'style.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

NAVY, BLUE, TEAL, PURPLE, AMBER, RED, GREY = "#163A57", "#287DD4", "#079E9A", "#8062CD", "#D99525", "#D65C68", "#91A6B9"
PALETTE = [BLUE, TEAL, PURPLE, AMBER, RED, "#4AA163"]
HOUSING = ["single_family_pct", "small_multifamily_pct", "apartment_pct"]
HOUSING_NAMES = ["Individual homes", "Small multifamily (2–4 units)", "Apartments (5+ units)"]
SEASONS = ["Winter", "Spring", "Summer", "Autumn"]
SEASON_COLORS = {"Winter": BLUE, "Spring": TEAL, "Summer": AMBER, "Autumn": PURPLE}
PARTITIONS = {"development": "Development training", "previous_audit": "Development (earlier audit areas)", "fresh_audit": "Reserved-area benchmark"}
PAGES = ["Data Overview", "Water Demand Prediction", "Future Demand Planning", "Data Analytics", "Anomaly Detection", "Model Information"]
OUTPUTS = [
    ("Per person / day", "per_person_l", "L/person/day", BLUE, 1),
    ("Per household / day", "per_household_l", "L/household/day", TEAL, 1),
    ("Total daily", "total_daily_m3", "m³/day", PURPLE, 1),
    ("30-day total", "total_monthly_m3", "m³/30 days", AMBER, 0),
]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
MONTH_DAYS = dict(zip(MONTHS, [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]))
MODES = ["Historical Demand Forecasting (10 inputs)", "Water Demand Estimation (8 inputs)"]
UNITS = ["Litres per person per day", "Total volume (m³)"]
WEATHER = {
    "Same as current": (0, 1.0, 0),
    "Warmer and drier": (2, 0.8, -5),
    "Cooler and wetter": (-2, 1.2, 5),
}


@st.cache_resource(show_spinner=False)
def load_models():
    return joblib.load(ROOT / "models/forecast_model.joblib"), joblib.load(ROOT / "models/estimation_model.joblib")


@st.cache_data(show_spinner=False)
def load_tables():
    d = pd.read_csv(ROOT / "datasets/processed/residential_water.csv", parse_dates=["date"])
    results = {name: pd.read_csv(ROOT / "results" / f"{name}.csv") for name in
               ["forecast_model_comparison", "estimation_model_comparison", "forecast_test_score", "estimation_test_score", "forecast_baseline_comparison", "anomaly_scores"]}
    meta = json.loads((ROOT / "models/model_metadata.json").read_text())
    return d, results, meta


data, T, meta = load_tables()
forecast_model, benchmark_model = load_models()
dev = data[data.partition != "fresh_audit"]
FORECAST, BENCH = meta["forecast"], meta["benchmark"]
SELECTED = meta["selected_model"]
ESTIMATION_SELECTED = meta["estimation_model"]
RANGES, BENCH_RANGES = FORECAST["input_ranges"], BENCH["input_ranges"]
FORECAST_TEST = T["forecast_test_score"].iloc[0]
ESTIMATION_TEST = T["estimation_test_score"].iloc[0]


# ---------- Common view helpers ----------
def style_fig(fig, height=360, title=None):
    # A common chart theme keeps all six pages visually consistent.
    fig.update_layout(height=height, template="plotly_white", paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
                      margin=dict(l=16, r=18, t=58, b=42),
                      title=dict(text=title or fig.layout.title.text, x=0.035, xanchor="left",
                                 font=dict(size=15, color=NAVY, family="Arial, sans-serif")),
                      font=dict(color="#45647e", size=12, family="Arial, sans-serif"),
                      hoverlabel=dict(bgcolor="#123854", font_color="#ffffff", bordercolor="#123854"),
                      legend=dict(orientation="h", yanchor="top", y=-0.19, x=0, title_text=""))
    fig.update_xaxes(showgrid=False, automargin=True, linecolor="#d8e7f1", tickcolor="#d8e7f1", zeroline=False)
    fig.update_yaxes(gridcolor="#e8f0f6", automargin=True, zerolinecolor="#d8e7f1")
    return fig


def hero(title, subtitle):
    page_number = PAGES.index(title) + 1 if title in PAGES else 1
    st.markdown(
        f'<div class="wi-hero"><div class="wi-hero-content">'
        f'<div class="wi-eyebrow">WATERINSIGHT / {page_number:02d}</div>'
        f'<h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>'
        '<svg class="wi-hero-art" viewBox="0 0 240 160" aria-hidden="true">'
        '<circle cx="162" cy="80" r="67" fill="none" stroke="white" stroke-opacity=".13" stroke-width="1.5"/>'
        '<circle cx="162" cy="80" r="49" fill="none" stroke="white" stroke-opacity=".17" stroke-width="1.5"/>'
        '<path d="M162 39 C154 53 132 75 132 92 A30 30 0 0 0 192 92 C192 75 170 53 162 39Z" fill="white" fill-opacity=".12" stroke="white" stroke-opacity=".72" stroke-width="2.5"/>'
        '<path d="M142 94 Q153 114 172 106" fill="none" stroke="white" stroke-opacity=".65" stroke-width="2.5" stroke-linecap="round"/>'
        '<path d="M0 137 Q50 117 100 137 T240 137 M0 149 Q50 129 100 149 T240 149" fill="none" stroke="white" stroke-opacity=".12" stroke-width="2"/>'
        '</svg></div>', unsafe_allow_html=True)


def card(label, value, sub="", style=""):
    style = {BLUE:"", TEAL:"green", PURPLE:"", AMBER:"amber", RED:"", GREY:""}.get(style, style)
    st.markdown(f'<div class="wi-card {escape(style)}"><div class="wi-label">{escape(str(label))}</div>'
                f'<div class="wi-value">{escape(str(value))}</div>'
                f'<div class="wi-sub">{escape(str(sub))}</div></div>', unsafe_allow_html=True)


def cards(items, style=""):
    cols = st.columns(len(items), gap="medium")
    for col, item in zip(cols, items):
        with col:
            if len(item) == 3:
                card(*item, style=style)
            else:
                card(*item)


def section(title, subtitle=""):
    sub = f'<span>{escape(subtitle)}</span>' if subtitle else ""
    st.markdown(f'<div class="wi-section"><div>{escape(title)}</div>{sub}</div>', unsafe_allow_html=True)


def prediction_step(number, title, subtitle):
    st.markdown(f'<div class="wi-step"><div class="wi-step-number">{number:02d}</div>'
                f'<div><div class="wi-step-title">{escape(title)}</div>'
                f'<div class="wi-step-sub">{escape(subtitle)}</div></div></div>', unsafe_allow_html=True)


def panel(title, body, warn=False):
    st.markdown(f'<div class="wi-panel{" warn" if warn else ""}"><div class="wi-panel-title">{title}</div>{body}</div>',
                unsafe_allow_html=True)


def insight(text):
    st.markdown(f'<div class="wi-insight">{text}</div>', unsafe_allow_html=True)


def fmt(x, d=0):
    return f"{x:,.{d}f}"


def styled_table(df, *, height=None, formatters=None):
    """Render readable, consistently styled tables without changing source data."""
    table_html = df.to_html(
        index=False, escape=True, border=0, classes="wi-table",
        na_rep="—", formatters=formatters,
        float_format=lambda value: f"{value:,.2f}".rstrip("0").rstrip("."),
    )
    # A single HTML block avoids Markdown interpreting indented table markup.
    table_html = "".join(line.strip() for line in table_html.splitlines())
    scroll_style = f' style="max-height:{int(height)}px"' if height else ""
    st.markdown(
        f'<div class="wi-table-frame"><div class="wi-table-scroll"{scroll_style}>'
        f'{table_html}</div></div>',
        unsafe_allow_html=True,
    )



def note(text):
    insight(escape(str(text)))


def table(df, height=None):
    styled_table(df, height=height)


def chart(fig, height=360, *, ytitle=None, xtitle=None, legend=False):
    # Use the reference chart styling, reserving room for legends and labels.
    title = fig.layout.title.text
    if title:
        import textwrap
        title = "<br>".join(textwrap.wrap(str(title), width=38))
    fig = style_fig(fig, height, title)
    fig.update_layout(autosize=True, width=None, showlegend=legend,
                      margin=dict(l=30, r=24, t=75, b=85 if legend else 52),
                      legend=dict(orientation="h", yanchor="top", y=-.20, x=0, title_text=""))
    if xtitle is not None:
        fig.update_xaxes(title_text=xtitle)
    if ytitle is not None:
        fig.update_yaxes(title_text=ytitle)
    st.plotly_chart(fig, use_container_width=True, theme=None,
                    config={"displaylogo": False, "responsive": True, "scrollZoom": False})


def simple_bar(labels, vals, colors, title, unit, horizontal=False, decimals=0):
    labels, vals = list(labels), list(vals)
    labels_text = [f"{v:,.{decimals}f}" for v in vals]
    marker = dict(color=colors, line=dict(width=0))
    fig = go.Figure(go.Bar(
        x=vals if horizontal else labels, y=labels if horizontal else vals,
        marker=marker, orientation="h" if horizontal else "v",
        text=labels_text, textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:,.2f}<extra></extra>" if horizontal else "%{x}: %{y:,.2f}<extra></extra>",
    ))
    fig.update_layout(title=title, bargap=.37)
    upper = max(max(vals, default=0), 1) * 1.20
    if horizontal:
        fig.update_xaxes(range=[min(0, min(vals, default=0)*1.12), upper], title=unit)
        fig.update_yaxes(autorange="reversed", title="")
    else:
        fig.update_yaxes(range=[min(0, min(vals, default=0)*1.12), upper], title=unit)
        fig.update_xaxes(title="")
    return fig


def donut(labels, values, colors, title, center="", unit=""):
    fig = go.Figure(go.Pie(labels=list(labels), values=list(values), hole=.68, sort=False,
                          marker=dict(colors=colors, line=dict(color="white", width=2)),
                          textinfo="percent", textposition="inside",
                          hovertemplate=f"%{{label}}: %{{value:,.1f}} {unit}<extra></extra>"))
    if center:
        fig.add_annotation(text=center, x=.5, y=.5, showarrow=False, font=dict(size=17, color=NAVY))
    fig.update_layout(title=title)
    return fig


def download(df, title, filename):
    st.download_button(title, df.to_csv(index=False).encode("utf-8"), file_name=filename,
                       mime="text/csv", use_container_width=True)


def default_inputs():
    return dict(population=50000, households=17000, single_family_pct=60., small_multifamily_pct=15.,
                apartment_pct=25., avg_temp_c=26., rainfall_mm=40., humidity_pct=65.,
                prediction_month="July", same_month_last_year_lpcd=360., prev12_avg_lpcd=300.)


def numeric(inp):
    """Only the numeric model inputs (the selected month is used for guidance and unit conversion)."""
    return {k: inp[k] for k in INPUTS + HISTORY_INPUTS if k in inp}


def input_panel(prefix, base, mode=MODES[0], unit=UNITS[0]):
    base = {**default_inputs(), **base}
    section("Residential area", "Enter the current population and number of occupied households.")
    a, b = st.columns(2)
    pop = a.number_input("Total population", min_value=1, max_value=100000000, value=int(base["population"]),
                         step=100, key=prefix+"pop")
    hh = b.number_input("Total households", min_value=1, max_value=100000000, value=int(base["households"]),
                        step=100, key=prefix+"hh")
    section("Housing distribution", "All three percentages must add up to 100%.")
    cols = st.columns(3)
    shares = [col.number_input(label+" (%)", min_value=0., max_value=100., value=float(base[key]),
                               step=1., key=prefix+key) for col, label, key in zip(cols, HOUSING_NAMES, HOUSING)]
    st.caption("Individual homes include detached and attached single-family homes. Multifamily means 2–4 units; apartments mean 5+ units.")
    section("Weather conditions", "Expected average conditions for the month you are predicting.")
    a, b, c = st.columns(3)
    temp = a.number_input("Temperature (°C)", -30., 55., float(base["avg_temp_c"]), step=.5, key=prefix+"temp")
    rain = b.number_input("Rainfall (mm)", 0., 2000., float(base["rainfall_mm"]), step=5., key=prefix+"rain")
    rh = c.number_input("Humidity (%)", 0., 100., float(base["humidity_pct"]), step=1., key=prefix+"rh")
    values = dict(population=pop, households=hh, **dict(zip(HOUSING, shares)), avg_temp_c=temp, rainfall_mm=rain,
                  humidity_pct=rh)
    if mode != MODES[0]:
        return values
    section("Past consumption", "Both values are required. Replace example values with actual records for your area.")
    a, b, c = st.columns(3)
    month = a.selectbox("Month you are predicting", MONTHS, index=MONTHS.index(base["prediction_month"]),
                        key=prefix+"month")
    if unit == UNITS[0]:
        same = b.number_input("Same month last year (L/person/day)", 1., 5000., float(base["same_month_last_year_lpcd"]),
                              step=5., key=prefix+"same")
        avg = c.number_input("Average of last 12 months (L/person/day)", 1., 5000., float(base["prev12_avg_lpcd"]),
                             step=5., key=prefix+"avg")
    else:
        # These extra values are conversion aids, not model features.
        year = a.number_input("Prediction year (conversion only)", 2001, 2100,
                              int(base.get("prediction_year", 2026)), key=prefix+"year")
        month_idx = MONTHS.index(month) + 1
        last_year_days = calendar.monthrange(year - 1, month_idx)[1]
        historical_start = pd.Timestamp(year=year-1, month=month_idx, day=1)
        historical_end = pd.Timestamp(year=year, month=month_idx, day=1)
        period_days = (historical_end - historical_start).days
        historical_pop = b.number_input("Population in the same month last year", 1, 100000000,
                                        int(base.get("historical_population", base["population"])), key=prefix+"hist_pop")
        period_pop = c.number_input("Average population over previous 12 months", 1, 100000000,
                                    int(base.get("historical_avg_population", base["population"])), key=prefix+"hist_avg_pop")
        # Stable initial defaults: changing other form fields must not reset entered volumes.
        example_year = int(base.get("prediction_year", 2026))
        example_month = MONTHS.index(base["prediction_month"]) + 1
        example_days = calendar.monthrange(example_year - 1, example_month)[1]
        example_period_days = (pd.Timestamp(year=example_year, month=example_month, day=1)
                               - pd.Timestamp(year=example_year-1, month=example_month, day=1)).days
        same_m3 = b.number_input("Same month last year (total m³)", 1., 1e10,
                                 float(round(base["same_month_last_year_lpcd"] * base.get("historical_population", base["population"]) * example_days / 1000)),
                                 step=100., key=prefix+"same_m3")
        avg_m3 = c.number_input("Last 12 months (total m³)", 1., 1e11,
                                float(round(base["prev12_avg_lpcd"] * base.get("historical_avg_population", base["population"]) * example_period_days / 1000)),
                                step=1000., key=prefix+"avg_m3")
        same = volume_to_lpcd(same_m3, historical_pop, last_year_days)
        avg = volume_to_lpcd(avg_m3, period_pop, period_days)
        st.caption(f"Converted from historical populations: {same:,.1f} and {avg:,.1f} L/person/day. "
                   "The 12-month total conversion is approximate; enter the arithmetic mean of monthly per-person rates for exact training-compatible input.")
        values.update(prediction_year=year, historical_population=historical_pop,
                      historical_avg_population=period_pop)
    st.caption("For July 2026, use July 2025 and the average of July 2025–June 2026. "
               "Use actual residential deliveries for this area, not the example values supplied in the form.")
    return dict(values, prediction_month=month, same_month_last_year_lpcd=float(same), prev12_avg_lpcd=float(avg))


def valid_result(inp, label="", mode=MODES[0]):
    history = mode == MODES[0]
    errors, warnings = validate_inputs(numeric(inp), RANGES if history else BENCH_RANGES, with_history=history)
    for error in errors:
        st.error(f"{label}: {error}" if label else error)
    if errors:
        return None
    if warnings:
        panel(f"{label + ': ' if label else ''}Outside normal training conditions",
              "<ul>"+"".join("<li>"+escape(w)+"</li>" for w in warnings)+"</ul>Results may be less reliable.", True)
    if history:
        return predict_forecast(forecast_model, numeric(inp), FORECAST["interval_log"])
    return predict_benchmark(benchmark_model, numeric(inp), BENCH["interval_log"])


def change_page(page):
    st.session_state.page = page
    if page == "Future Demand Planning":
        st.session_state.pop("scenario", None)
    if page == "Water Demand Prediction":
        st.session_state.pop("prediction_defaults", None)
    if hasattr(st, "rerun"):
        st.rerun()
    else:
        st.experimental_rerun()


# ---------- Page 1 — Data overview ----------
def page_overview():
    hero("Data Overview", "Understand the actual records, their coverage and the inputs used for residential water estimates.")
    weighted = data.residential_litres.sum() / (data.population * data.days_in_month).sum()
    cards([
        ("Total observations", f"{len(data):,}", f"Area-months from {data.area.nunique()} California service areas"),
        ("Historical coverage", f"{data.date.min():%Y} – {data.date.max():%Y}", f"{data.date.min():%b %Y} to {data.date.max():%b %Y}"),
        ("Model features", str(len(FORECAST_FEATURES)), "Engineered predictors · ten user inputs"),
    ])
    cards([
        ("Average water consumption", f"{data.daily_m3.mean():,.0f} m³/day", "Mean daily residential use per area-month"),
        ("Average per-person use", f"{weighted:,.0f} L", "Per person per day · person-day weighted"),
        ("Average household size", f"{data.avg_household_size.mean():.2f}", "Residents per household · area-month mean"),
    ])
    section("About the dataset", "Purpose, sources and data quality")
    a, b = st.columns(2)
    with a:
        panel("Project objective", "Forecast daily residential consumption per person, per household and for the entire area, plus a standardized 30-day total. A forecast uses eight area inputs and two past-consumption values from the area's records; without records only a rough planning range is shown.")
        panel("Population and housing", "California Department of Finance E-5 estimates, U.S. Census ACS household and housing estimates, with geography-alignment checks. Household counts are estimates.")
    with b:
        panel("Residential water use", "California State Water Resources Control Board, reported residential deliveries and population served by water systems.")
        panel("Weather", "NASA POWER monthly mean temperature, total rainfall and relative humidity matched to the reporting month.")
    section("Data quality and coverage")
    cards([
        ("Missing values", f"{data.isna().sum().sum():,}", "Cleaned dataset", TEAL),
        ("Duplicate area-months", f"{data.duplicated(['area','date']).sum():,}", "One row per area and month", BLUE),
        ("Development areas", f"{dev.area.nunique():,}", "Used for model development", PURPLE),
        ("Reserved areas", f"{data.loc[data.partition=='fresh_audit','area'].nunique():,}", "Unseen audit group", AMBER),
    ])
    overview = data.groupby("partition").agg(Records=("area", "size"), Areas=("area", "nunique"),
                                             Start=("date", "min"), End=("date", "max")).reset_index()
    overview["partition"] = overview.partition.map(PARTITIONS)
    for c in ["Start", "End"]:
        overview[c] = overview[c].dt.strftime("%b %Y")
    table(overview.rename(columns={"partition": "Dataset group"}))
    section("Core dataset descriptions and units")
    with st.expander("Dataset fields and measurement units", expanded=True):
        field_rows = [
            ("Population", "Residents served", "People"), ("Households", "Estimated occupied households", "Households"),
            ("Housing distribution", "Individual, small multifamily and apartment shares", "%; sum = 100"),
            ("Temperature", "Monthly mean air temperature", "°C"), ("Rainfall", "Monthly total precipitation", "mm"),
            ("Humidity", "Monthly mean relative humidity", "%"),
            ("Residential deliveries", "Reported monthly domestic use", "Litres"),
            ("Per-person consumption", "Daily residential use divided by population", "L/person/day"),
            ("Per-household consumption", "Daily residential use divided by estimated households", "L/household/day"),
        ]
        table(pd.DataFrame(field_rows, columns=["Field", "Meaning", "Unit"]))
    section("Complete data dictionary", "Source fields, derived targets and their measurement units.")
    with st.expander("All dataset columns and roles"):
        table(pd.read_csv(ROOT / "datasets/processed/data_dictionary.csv"), height=420)
    section("Model feature descriptions", f"All {len(FORECAST_FEATURES)} predictors used by the saved forecast model.")
    meanings = [
        ("Residents divided by occupied households", "People/household"),
        ("Normalized individual-home share", "%"),
        ("Normalized share in buildings of 2–4 units", "%"),
        ("Normalized share in buildings of 5+ units", "%"),
        ("Monthly mean air temperature", "°C"),
        ("Monthly total precipitation", "mm"),
        ("Monthly mean relative humidity", "%"),
        ("Natural log of 1 + monthly rainfall", "Transformed"),
        ("Temperature above 20 °C, floored at zero", "°C"),
        ("Heat above 20 °C multiplied by individual-home share", "Derived"),
        ("Heat above 20 °C adjusted by rainfall", "Derived"),
        ("Estimated vapour pressure deficit from temperature and humidity", "kPa"),
        ("Natural log of population", "Transformed"),
        ("Natural log of household count", "Transformed"),
        ("Natural log of the area's use in the same month last year", "Transformed"),
        ("Natural log of the area's average use over the previous 12 months", "Transformed"),
        ("Log of same-month use ÷ 12-month average; how seasonal the area is", "Derived"),
    ]
    table(pd.DataFrame([(LABELS[k], description, unit) for k, (description, unit) in zip(FORECAST_FEATURES, meanings)], columns=["Feature","Description","Unit"]))
    with st.expander("Preview cleaned dataset", expanded=True):
        view = data[["area", "date", "population", "households", *HOUSING, "avg_temp_c", "rainfall_mm", "humidity_pct", *HISTORY_INPUTS, "lpcd"]].dropna().head(12).copy()
        view["date"] = view.date.dt.strftime("%b %Y")
        view = view.rename(columns={"area":"Area", "date":"Month", **LABELS, "lpcd":"L/person/day"})
        table(view.round(2), height=360)
    panel("Scope", "The dataset represents reported residential use in California. It excludes commercial or industrial demand, and performance in other regions has not been independently established.")


# ---------- Page 2 — Residential prediction ----------
def show_prediction(inp, out, mode):
    forecast = mode == MODES[0]
    when = f" · {inp['prediction_month']}" if forecast else ""
    prediction_step(2, "Estimated water requirement" if forecast else "Rough planning range (no consumption records)",
                    f"{inp['population']:,.0f} people · {inp['households']:,.0f} households{when} · {inp['avg_temp_c']:g} °C · {inp['rainfall_mm']:g} mm · {inp['humidity_pct']:g}% humidity")
    if not forecast:
        b = ESTIMATION_TEST
        panel("This is a rough range, not a forecast",
              f"Without past consumption the model cannot tell whether this area uses more or less water than similar areas. "
              f"On reserved 2026 areas, the mean absolute error was <b>{b.MAE:,.1f} L/person/day</b>. "
              "The range is indicative, not guaranteed. Add real past consumption records for historical forecasting.", True)
        cards([
            ("Indicative per-person range", f"{out['per_person_low']:,.0f} – {out['per_person_high']:,.0f} L", "L/person/day · indicative range", "big"),
            ("Indicative 30-day range", f"{out['total_monthly_m3_low']:,.0f} – {out['total_monthly_m3_high']:,.0f} m³", "Entire residential area", "big navy"),
        ])
        cards([
            ("Central estimate per person", f"{out['per_person_l']:,.1f} L", "Central estimate · low reliability"),
            ("Central daily estimate", f"{out['total_daily_m3']:,.1f} m³", "Central estimate · low reliability"),
            ("Average household size", f"{inp['population']/inp['households']:.2f}", "Persons per household"),
        ])
    else:
        cards([
            ("Total daily requirement", f"{out['total_daily_m3']:,.1f} m³", f"{out['total_daily_l']:,.0f} litres per day", "big"),
            ("Total 30-day requirement", f"{out['total_monthly_m3']:,.0f} m³", f"Indicative range {out['total_monthly_m3_low']:,.0f} – {out['total_monthly_m3_high']:,.0f} m³", "big navy"),
        ])
        change = 100 * (out["per_person_l"] / inp["same_month_last_year_lpcd"] - 1)
        cards([
            ("Per person per day", f"{out['per_person_l']:,.1f} L", f"Indicative range {out['per_person_low']:,.0f} – {out['per_person_high']:,.0f} L"),
            ("Per household per day", f"{out['per_household_l']:,.1f} L", "Average household estimate"),
            ("Change vs same month last year", f"{change:+.1f}%", f"Last year: {inp['same_month_last_year_lpcd']:,.1f} L/person/day"),
        ])
    prediction_step(3, "Demand visualisation", "Charts generated from your actual prediction result.")
    a, b = st.columns([1.5, 1])
    with a:
        days = np.arange(31)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=days, y=days*out["total_monthly_m3_high"]/30, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=days, y=days*out["total_monthly_m3_low"]/30, mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor="rgba(7,158,154,.12)", name="Indicative range" if not forecast else "Validation-based range"))
        fig.add_trace(go.Scatter(x=days, y=days*out["total_daily_m3"], mode="lines", line=dict(color=TEAL, width=3), name="Estimate"))
        fig.update_layout(title="Cumulative demand through 30 days")
        chart(fig, 360, xtitle="Day of planning period", ytitle="Cumulative volume (m³)", legend=True)
        note("Assumes a constant estimated daily rate. The shaded band is a validation-based range, not a guarantee or a daily forecast.")
    with b:
        if forecast:
            chart(simple_bar(["Same month last year", "12-month average", "This estimate"],
                             [inp["same_month_last_year_lpcd"], inp["prev12_avg_lpcd"], out["per_person_l"]],
                             [GREY, BLUE, TEAL], "Per-person use compared with history", "L/person/day", decimals=1), 360, ytitle="L/person/day")
            note("The model adjusts last year's use for this month's weather and the area's housing and household size.")
        else:
            chart(simple_bar(["Low (indicative)", "Central estimate", "High (indicative)"], [out["per_person_low"], out["per_person_l"], out["per_person_high"]],
                             [BLUE, GREY, PURPLE], "Per-person planning range", "L/person/day", decimals=1), 360, ytitle="L/person/day")
            note("Use the range for preliminary planning only; supply capacity requires a separate engineering assessment.")
    section("How to interpret your estimate", "Calculation and practical meaning")
    if forecast:
        panel("Consumption calculation",
              f"Estimated use per person × {inp['population']:,.0f} people = <b>{out['total_daily_l']:,.0f} litres/day</b>. "
              "Per household = per-person use × household size. The 30-day total is the daily rate × 30.")
        st.caption(f"Reserved 2026 MAE: {FORECAST_TEST.MAE:,.1f} L/person/day. The indicative per-person range contained actual use in {FORECAST['range_coverage_2026']:.1%} of {int(FORECAST_TEST.Records)} test records. Not guaranteed.")
    else:
        panel("Consumption calculation", "The eight-input model estimates litres per household per day; dividing by household size gives per-person use. "
              "The range uses the 10th and 90th percentiles of log(actual/predicted) residuals from development validation. These percentiles do not guarantee 80% test coverage.")
        st.caption(f"On reserved 2026 records, the indicative per-person range contained actual use in {BENCH['range_coverage_2026']:.1%} of {int(ESTIMATION_TEST.Records)} test records.")
    a, b = st.columns(2)
    with a:
        download(pd.DataFrame([("Prediction type", mode)] + list(inp.items()) + list(out.items()), columns=["Item", "Value"]),
                 "Download prediction summary", "waterinsight_prediction.csv")
    with b:
        if st.button("Use this estimate for planning", use_container_width=True, key="go_plan"):
            change_page("Future Demand Planning")


def mode_selectors(prefix, default_mode=MODES[0]):
    a, b = st.columns([1.2, 1])
    mode = a.radio("Prediction type", MODES, index=MODES.index(default_mode), horizontal=True, key=prefix+"mode",
                   help="A forecast needs two past-consumption values. Without them only a rough range is possible.")
    unit = b.radio("Past consumption entered as", UNITS, horizontal=True, key=prefix+"unit",
                   disabled=mode != MODES[0]) if prefix == "pred_" else UNITS[0]
    return mode, unit


def page_prediction():
    hero("Water Demand Prediction", "Forecast daily and 30-day residential water demand from area details, weather and past consumption.")
    prediction_step(1, "Enter area details", "Population, households, housing distribution, weather and past consumption.")
    mode, unit = mode_selectors("pred_")
    st.caption("Example values are prefilled for demonstration. Replace them with your own area details and actual history.")
    with st.form("prediction_form"):
        previous = st.session_state.get("prediction_result")
        if "prediction_defaults" not in st.session_state:
            st.session_state.prediction_defaults = dict(previous[0] if previous else default_inputs())
        inp = input_panel("pred_", st.session_state.prediction_defaults, mode, unit)
        submitted = st.form_submit_button("Generate Prediction", type="primary", use_container_width=True)
    if submitted:
        out = valid_result(inp, mode=mode)
        if out is None:
            st.session_state.pop("prediction_result", None)
        else:
            st.session_state.prediction_result = (inp, out, mode)
    if "prediction_result" in st.session_state:
        old_inputs, out, old_mode = st.session_state.prediction_result
        if old_inputs != inp or old_mode != mode:
            st.info("Submit your updated values to refresh the estimate.")
        if old_mode == mode:
            show_prediction(old_inputs, out, old_mode)
        else:
            st.caption("Generate a prediction in this mode to see its results.")
    else:
        section("What you will receive")
        cards([
            ("Per person", "L/person/day", "Daily use with an indicative range"),
            ("Per household", "L/household/day", "Household daily water consumption"),
            ("Total daily", "m³/day", "Entire residential area"),
            ("30-day total", "m³/30 days", "Standardized 30-day estimate"),
        ])
        note("Enter your values and select Generate Prediction to view the results. Past consumption comes from the area's billing or supply records.")


# ---------- Page 3 — Simple future planning ----------
def future_inputs(base, growth, weather_choice):
    """A planning scenario, not an actual population or climate forecast. Past per-person use is kept unchanged."""
    adjusted = dict(base)
    multiplier = 1 + growth / 100
    adjusted["population"] = max(1, round(base["population"] * multiplier))
    adjusted["households"] = max(1, round(base["households"] * multiplier))
    dt, rain_factor, dh = WEATHER[weather_choice]
    adjusted["avg_temp_c"] = float(np.clip(base["avg_temp_c"] + dt, -30, 55))
    adjusted["rainfall_mm"] = float(base["rainfall_mm"] * rain_factor)
    adjusted["humidity_pct"] = float(np.clip(base["humidity_pct"] + dh, 0, 100))
    return adjusted


def page_planning():
    hero("Future Demand Planning", "See how changes in population and weather could affect the water your area needs.")
    previous = st.session_state.get("prediction_result")
    base = {**default_inputs(), **(previous[0] if previous else {})}
    mode, _ = mode_selectors("plan_", previous[2] if previous else MODES[0])
    base_defaults = base
    section("Set your planning scenario", "Start with your latest prediction or the example area, then choose the expected change.")
    with st.form("scenario_form"):
        if previous:
            st.caption("Starting area: values from your latest Water Demand Prediction.")
            if previous[2] != MODES[0] and mode == MODES[0]:
                st.warning("Your last estimate had no history. The editable history below is illustrative; replace it with actual records before using this scenario.")
        else:
            st.caption("Starting area: an illustrative example (50,000 people and 17,000 households). You can edit it below.")
        with st.expander("Edit current area, weather and past consumption (optional)", expanded=False):
            current = input_panel("plan_base_", base_defaults, mode)
        a, b = st.columns([1.05, 1])
        growth = a.slider("Population and household change (%)", min_value=-30, max_value=100,
                          value=10, step=1, key="plan_growth",
                          help="Both counts change by the same percentage. Household size will remain approximately the same.")
        weather = b.selectbox("Future weather assumption", list(WEATHER),
                              index=0,
                              key="plan_weather")
        st.caption("Weather options are illustrative: warmer/drier = +2 °C, −20% rainfall, −5 humidity points; cooler/wetter is the opposite. Values stay within physical input limits.")
        submit = st.form_submit_button("Compare scenarios", type="primary", use_container_width=True)

    # Do not silently forecast from example history after an eight-input estimate.
    if previous and previous[2] != MODES[0] and mode == MODES[0] and not submit and st.session_state.get("plan_source") != (dict(base), mode):
        st.info("Enter actual historical consumption and compare scenarios to continue.")
        return
    # The default scenario is displayed immediately for a labelled example.
    source = (dict(base), mode)
    if submit or "scenario" not in st.session_state or st.session_state.get("plan_source") != source:
        st.session_state.plan_source = source
        future = future_inputs(current, growth, weather)
        history = mode == MODES[0]
        errors1, _ = validate_inputs(numeric(current), with_history=history)
        errors2, _ = validate_inputs(numeric(future), with_history=history)
        if errors1 or errors2:
            for e in errors1: st.error("Current area: "+e)
            for e in errors2: st.error("Future area: "+e)
            st.session_state.pop("scenario", None)
            return
        st.session_state.scenario = (dict(current), future, growth, weather, mode)

    if "scenario" not in st.session_state:
        return
    current, future, growth, weather, mode = st.session_state.scenario
    o1 = valid_result(current, "Current", mode)
    o2 = valid_result(future, "Future", mode)
    if not (o1 and o2):
        return
    if mode != MODES[0]:
        panel("Rough ranges only", "No past consumption was entered, so both cases use the Water Demand Estimation model. "
              "Compare the direction of change, not the exact volumes.", True)
    now, then = o1["total_monthly_m3"], o2["total_monthly_m3"]
    delta = then - now
    pct = 100 * delta / now if now > 0 else None
    direction = "More water needed" if delta > 0.005 else "Less water needed" if delta < -0.005 else "No material change"
    section("Estimated demand at a glance", "Compare the current area with your selected what-if scenario.")
    cards([
        ("Change in daily demand", f"{o2['total_daily_m3']-o1['total_daily_m3']:+,.1f} m³", "Additional or reduced daily requirement"),
        ("Change in 30-day demand", f"{delta:+,.0f} m³", "Additional or reduced volume across 30 days"),
        ("Demand change", f"{pct:+.1f}%" if pct is not None else "Not defined", "Relative to current demand"),
    ])
    panel(direction, f"Under this scenario, the 30-day total is <b>{abs(delta):,.0f} m³ "
          f"{'higher' if delta > 0 else 'lower' if delta < 0 else 'different'}</b> than the starting estimate"
          + (f" ({pct:+.1f}%)." if pct is not None else ". Percentage change is undefined when the current estimate is zero.")
          + " These are model estimates for two sets of assumptions, not a dated forecast.")

    a, b = st.columns([1.25, 1])
    with a:
        chart(simple_bar(["Current", "Future"], [now, then], [BLUE, TEAL],
                         "30-day water demand comparison", "m³ / 30 days"), 340, ytitle="Cubic metres / 30 days")
    with b:
        chart(simple_bar(["Current", "Future"], [o1["total_daily_m3"], o2["total_daily_m3"]], [BLUE, TEAL],
                         "Daily water demand comparison", "m³ / day", decimals=1), 340, ytitle="Cubic metres / day")
    section("Current vs future consumption", "Units are kept separate so changes can be compared accurately.")
    rows = []
    for label, key, unit, color, decimals in OUTPUTS:
        first, second = o1[key], o2[key]
        rows.append({"Measure": label, "Current": f"{first:,.{decimals}f}", "Future": f"{second:,.{decimals}f}",
                     "Change": f"{second-first:+,.{decimals}f}", "Unit": unit})
    table(pd.DataFrame(rows))

    section("Planning interpretation", "Use these estimates as a starting point for residential supply planning.")
    panel("What the change means", f"The scenario changes the estimated daily requirement by <b>{o2['total_daily_m3']-o1['total_daily_m3']:+,.1f} m³/day</b>. Actual supply capacity must also consider leakage, peak demand, storage and non-residential use, which are outside this model.")
    section("Assumptions behind this comparison")
    note(f"Population and households change by {growth:+d}%. Housing composition stays the same. Weather assumption: {weather.lower()}. "
         + ("Past per-person use stays the same in both cases. " if mode == MODES[0] else "")
         + "Both cases are evaluated separately by the saved model.")
    assumptions = [
        ("Population", "population", "people", 0), ("Occupied households", "households", "households", 0),
        ("Individual homes", "single_family_pct", "%", 1), ("Small multifamily", "small_multifamily_pct", "%", 1),
        ("Apartments", "apartment_pct", "%", 1), ("Temperature", "avg_temp_c", "°C", 1),
        ("Rainfall", "rainfall_mm", "mm", 1), ("Humidity", "humidity_pct", "%", 1),
    ] + ([("Same month last year", "same_month_last_year_lpcd", "L/person/day", 1),
          ("Average of last 12 months", "prev12_avg_lpcd", "L/person/day", 1)] if mode == MODES[0] else [])
    with st.expander("View all current and future inputs"):
        table(pd.DataFrame([{"Input": name, "Current": f"{current[key]:,.{digits}f}", "Future": f"{future[key]:,.{digits}f}", "Unit": unit}
                            for name, key, unit, digits in assumptions]))
    records = pd.DataFrame([{"Scenario": "Current", "Prediction type": mode, **current, **o1},
                            {"Scenario": "Future", "Prediction type": mode, **future, **o2}])
    download(records, "Download scenario comparison", "waterinsight_scenario_comparison.csv")


# ---------- Page 4 — Analytics ----------
def page_analytics():
    hero("Data Analytics", "Explore real consumption patterns by season, housing, weather and population.")
    a, b = st.columns([1, 1])
    cohort = a.selectbox("Observation group", ["All observations", "Development only", "Reserved-area benchmark"])
    years = sorted(data.year.unique().tolist())
    yrs = b.select_slider("Data years", options=years, value=(min(years), max(years)))
    view = data[data.year.between(*yrs)].copy()
    if cohort == "Development only":
        view = view[view.partition != "fresh_audit"]
    elif cohort == "Reserved-area benchmark":
        view = view[view.partition == "fresh_audit"]
    if view.empty:
        st.warning("No observations match this selection. Choose another year or group.")
        return
    cards([
        ("Observations", f"{len(view):,}", "Selected area-months"),
        ("Service areas", f"{view.area.nunique():,}", "Unique selected areas"),
        ("Median per person", f"{view.lpcd.median():,.1f} L", "Daily use"),
        ("Median per household", f"{view.lphd.median():,.1f} L", "Daily use"),
    ])
    section("Historical consumption trend", "Monthly median across the selected service areas.")
    monthly = view.groupby("date", as_index=False).lpcd.median()
    monthly["Rolling average"] = monthly.lpcd.rolling(12, min_periods=1).mean()
    fig = go.Figure()
    fig.add_scatter(x=monthly.date,y=monthly.lpcd,mode="lines+markers",name="Monthly median",line=dict(color=BLUE,width=2.5))
    fig.add_scatter(x=monthly.date,y=monthly["Rolling average"],mode="lines",name="12-observation rolling mean",line=dict(color=AMBER,width=2.5))
    fig.update_layout(title="Median residential use per person")
    chart(fig, 350, ytitle="L/person/day", xtitle="Reporting month", legend=True)
    note("The rolling mean uses up to 12 available monthly medians, not a weather forecast.")
    section("Monthly and seasonal patterns")
    season = view.groupby("season").lpcd.median().reindex(SEASONS).dropna()
    a, b = st.columns([1.4,1])
    with a:
        months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
        monthly_view = view.assign(Month=view.month.map(dict(enumerate(months,1))))
        fig = px.box(monthly_view,x="Month",y="lpcd",points=False,color_discrete_sequence=[PURPLE],
                     category_orders={"Month":months},title="Per-person consumption by month")
        chart(fig,360,ytitle="L/person/day",xtitle="Month")
    with b:
        chart(simple_bar(season.index, season.values, [SEASON_COLORS[s] for s in season.index],
                         "Median use per person by season", "L/person/day", decimals=1), 360, ytitle="L/person/day")
    note(f"{season.idxmax()} has the highest observed median per-person use in this selection.")
    section("How widely does use vary?")
    a, b = st.columns(2)
    with a:
        fig = px.histogram(view, x="lpcd", nbins=40, title="Distribution of per-person consumption", color_discrete_sequence=[BLUE])
        chart(fig, 310, xtitle="L/person/day", ytitle="Area-months")
    with b:
        fig = px.histogram(view, x="lphd", nbins=40, title="Distribution of per-household consumption", color_discrete_sequence=[PURPLE])
        chart(fig, 310, xtitle="L/household/day", ytitle="Area-months")
    note("The bars show how frequently each range of consumption occurs; higher bars mean more observed records.")
    section("How does housing mix relate to use?", "Each area contributes one average to the housing charts.")
    avg = view.groupby("area", as_index=False)[HOUSING+["lpcd", "population"]].mean()
    a, b = st.columns(2)
    with a:
        fig = donut(HOUSING_NAMES, avg[HOUSING].mean().values, [BLUE, TEAL, PURPLE],
                    "Average housing composition", f"<b>{len(avg):,}</b><br>areas", "%")
        chart(fig, 345, legend=True)
    with b:
        housing_options = {LABELS[k]: k for k in HOUSING}
        chosen = st.selectbox("Housing characteristic", list(housing_options))
        col = housing_options[chosen]
        fig = px.scatter(avg, x=col, y="lpcd", hover_name="area", color="lpcd",
                         color_continuous_scale=["#67CECD", BLUE, PURPLE], opacity=.75, title="Housing share and observed per-person use",
                         labels={col:LABELS[col], "lpcd":"L/person/day"})
        fig.update_layout(coloraxis_showscale=False)
        chart(fig, 345, xtitle=LABELS[col], ytitle="L/person/day")
    note("Each point is one area. The relationship is observational; it does not establish that a housing type causes a particular consumption rate.")
    section("Weather and water consumption", "Select a weather factor to see the observed relationship.")
    options = {"Temperature (°C)":"avg_temp_c", "Rainfall (mm)":"rainfall_mm", "Humidity (%)":"humidity_pct"}
    name = st.selectbox("Weather measure", list(options))
    c = options[name]
    a, b = st.columns([1.3, 1])
    with a:
        fig = px.scatter(view, x=c, y="lpcd", color="season", color_discrete_map=SEASON_COLORS, opacity=.48,
                         title="Weather vs daily use per person", labels={c:name,"lpcd":"L/person/day"},
                         hover_data=["area"])
        chart(fig, 390, xtitle=name, ytitle="L/person/day", legend=True)
    with b:
        # Quantile groups make the trend easier to read and retain all observations.
        series = view[c]
        if series.nunique() >= 2:
            cut = pd.qcut(series, q=min(4, series.nunique()), duplicates="drop")
            bins = view.assign(Group=cut).groupby("Group", observed=True).lpcd.median()
            labels = [f"{p.left:,.1f} to {p.right:,.1f}" for p in bins.index]
            chart(simple_bar(labels, bins.values, PALETTE[:len(bins)], "Median use by weather range", "L/person/day", decimals=1),
                  390, ytitle="L/person/day", xtitle=name)
        else:
            chart(simple_bar([name], [view.lpcd.median()], [BLUE], "Median daily use", "L/person/day", decimals=1),
                  390, ytitle="L/person/day")
    note("Weather ranges group the observed records into approximately equal-sized groups. These are historical associations, not a climate forecast.")
    section("How does area size relate to total water use?")
    sel = st.selectbox("Area size measure", ["Population", "Households"])
    c = "population" if sel == "Population" else "households"
    avg = view.groupby("area", as_index=False)[["population", "households", "daily_m3", "lpcd"]].median()
    a, b = st.columns(2)
    with a:
        fig = px.scatter(avg, x=c, y="daily_m3", color="lpcd", color_continuous_scale=["#69CAC9", BLUE, PURPLE],
                         hover_name="area", title="Area size and daily total consumption", opacity=.8,
                         log_x=True, log_y=True, labels={c:sel,"daily_m3":"m³/day","lpcd":"L/person/day"})
        chart(fig, 365, xtitle=f"{sel} (log scale)", ytitle="m³/day (log scale)")
    with b:
        top = avg.sort_values("daily_m3", ascending=False).head(8)
        chart(simple_bar(top.area, top.daily_m3, [BLUE, TEAL, PURPLE, AMBER, BLUE, TEAL, PURPLE, AMBER][:len(top)],
                         "Areas with largest median daily use", "m³/day", horizontal=True), 365, xtitle="m³/day")
    note("Larger areas usually require more total water even when their per-person use is similar. The log scale makes differently sized areas easier to compare.")
    with st.expander("Detailed feature correlation"):
        cols = INPUTS + ["lpcd"]
        mat = view[cols].corr().rename(index=LABELS, columns=LABELS).rename(index={"lpcd":"Per-person use"}, columns={"lpcd":"Per-person use"})
        fig = px.imshow(mat, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, text_auto=".2f", aspect="auto",
                        title="Correlation between observed variables")
        chart(fig, 480)
        note("Correlation ranges from −1 to +1; it measures association, not causation.")



# ---------- Page 5 — Unusual observations ----------
def page_anomalies():
    hero("Anomaly Detection", "Identify unusual historical consumption and compare actual use with model expectations.")
    an = T["anomaly_scores"].copy()
    an["date"] = pd.to_datetime(an.date)
    section("Detection summary", "All development-area observations, before choosing an individual area.")
    counts_all = an.status.value_counts()
    cards([("Total flagged months", f"{int(an.status.ne('Normal').sum()):,}", f"Across {len(an):,} observations", BLUE), ("High flags", f"{int(counts_all.get('Unusually high',0)):,}", "Robust residual score above 3", RED), ("Low flags", f"{int(counts_all.get('Unusually low',0)):,}", "Robust residual score below −3", PURPLE)])
    panel("Detection method", "Expected use comes from area-disjoint predictions of the forecast model (past consumption, weather and housing), from January 2024 onward. The difference between observed and expected consumption is compared with the area's typical residual using a robust score. Flags identify unusual records for investigation, not confirmed leakage.")
    section("Explore an individual service area")
    area = st.selectbox("Historical service area", sorted(an.area.unique()), key="anomaly_area")
    v = an[an.area == area].sort_values("date")
    high = v.status.eq("Unusually high").sum()
    low = v.status.eq("Unusually low").sum()
    cards([
        ("Months observed", f"{len(v):,}", f"{area}"),
        ("Unusually high", f"{high:,}", "Above typical model residual", RED),
        ("Unusually low", f"{low:,}", "Below typical model residual", PURPLE),
        ("Normal observations", f"{v.status.eq('Normal').sum():,}", "Not flagged", TEAL),
    ])
    section("Observed vs expected daily use", "Colored markers highlight unusual months in the selected area.")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=v.date, y=v.lpcd, mode="lines+markers", name="Observed", line=dict(color=BLUE,width=2.7), marker=dict(size=5)))
    fig.add_trace(go.Scatter(x=v.date, y=v.expected_lpcd, mode="lines", name="Expected", line=dict(color=TEAL,dash="dash",width=2.4)))
    for name, color, symbol in [("Unusually high", RED, "triangle-up"), ("Unusually low", PURPLE, "triangle-down")]:
        z = v[v.status == name]
        fig.add_trace(go.Scatter(x=z.date, y=z.lpcd, mode="markers", name=name, marker=dict(color=color,size=12,symbol=symbol)))
    fig.update_layout(title=f"{area} · observed and expected consumption")
    chart(fig, 390, ytitle="L/person/day", xtitle="Reporting month", legend=True)
    a, b = st.columns([1.15, 1])
    with a:
        order = ["Normal", "Unusually high", "Unusually low"]
        counts = v.status.value_counts().reindex(order, fill_value=0)
        chart(donut(order, counts.values, [TEAL, RED, PURPLE], "Selected area: observation status",
                    f"<b>{int(high+low)}</b><br>flagged", "months"), 310, legend=True)
    with b:
        panel("What does a flag mean?", "The model estimates expected per-person consumption using area-disjoint development predictions. A month is flagged when its residual is more than 3 robust deviations above or below the area's typical residual.")
        panel("What to do next", "Review the reporting month, weather conditions, population and billing records. A flagged observation is <b>not proof of a leak, illegal use or meter fault</b>.", True)
    section("Flagged months for the selected area")
    flagged = v[v.status != "Normal"].sort_values("robust_z", key=abs, ascending=False)
    if flagged.empty:
        st.success("No unusual months are flagged for this area.")
    else:
        f = flagged[["date", "lpcd", "expected_lpcd", "residual", "status"]].copy()
        f["date"] = f.date.dt.strftime("%b %Y")
        table(f.rename(columns={"date":"Month","lpcd":"Actual (L/person/day)","expected_lpcd":"Expected (L/person/day)",
                                "residual":"Difference (L/day)","status":"Status"}).round(1), height=350)
    with st.expander("All development-area flags"):
        all_flags = an[an.status != "Normal"].sort_values("robust_z", key=abs, ascending=False)
        count = an.status.value_counts()
        st.caption(f"All areas: {len(an):,} months, {int(count.get('Unusually high',0)):,} high flags and {int(count.get('Unusually low',0)):,} low flags.")
        st.dataframe(all_flags[["area", "date", "lpcd", "expected_lpcd", "robust_z", "status"]].round(2),
                     hide_index=True, use_container_width=True, height=310)
    download(v, "Download selected area observations", "waterinsight_area_anomalies.csv")


# ---------- Page 6 — Model performance and details ----------
def page_model():
    hero("Model Information", "Five trained candidates for each prediction mode, compared using MAE, RMSE and R².")
    cards([
        ("Historical forecast", SELECTED, "10 inputs · 17 engineered features"),
        ("Water demand estimate", ESTIMATION_SELECTED, "8 inputs · 14 engineered features"),
        ("Models trained", "10", "Five for each prediction mode"),
    ])
    panel("How models are selected",
          "The candidates are fitted and validated using separate development areas. "
          "Higher R² and lower MAE/RMSE indicate stronger predictive performance. "
          "The final selected model is then checked on reserved 2026 areas using a separate fit on pre-2026 development records. "
          "These reserved areas were examined in earlier research, so this is not a wholly new independent test.")
    section("Historical demand forecasting", "Five candidates · area-disjoint and forward validation averages · L/person/day")
    forecast_comparison = T["forecast_model_comparison"].copy()
    forecast_comparison["Selection"] = np.where(forecast_comparison.Model == SELECTED, "Selected", "")
    table(forecast_comparison.rename(columns={"R2": "R²"}).round(3))
    note("Candidates model the log change from actual consumption in the same month last year, then convert predictions to litres/person/day. The comparison averages grouped-validation and forward-validation scores. Extra Trees (R² 0.8638), Linear Regression (0.8637) and Gradient Boosting (0.8636) are effectively tied; Extra Trees is retained as numerically highest.")
    section("Water demand estimation", "Five candidates · five-fold area-disjoint validation · L/person/day")
    estimation_comparison = T["estimation_model_comparison"].copy()
    estimation_comparison["Selection"] = np.where(estimation_comparison.Model == ESTIMATION_SELECTED, "Selected", "")
    table(estimation_comparison.rename(columns={"R2": "R²"}).round(3))
    note("Candidates predict litres/household/day using eight inputs, then convert to litres/person/day. No consumption history is needed.")
    section("Final selected model scores", "Reserved 2026 test · errors in L/person/day")
    final = pd.concat([T["forecast_test_score"], T["estimation_test_score"]], ignore_index=True)
    table(final.rename(columns={"R2": "R²"}).round(3))
    note("The forecast needs real history, so it covers fewer eligible observations. The estimation mode covers all reserved records. R² is not percentage accuracy.")
    section("What does consumption history add?", "Same 180 reserved 2026 records · 19 areas · errors in L/person/day")
    baseline = T["forecast_baseline_comparison"].rename(columns={"R2": "R²"})
    styled_table(baseline, formatters={"R²": "{:.4f}".format})
    note("Actual consumption history explains most of the improvement. The forecast reduces MAE by about 6% versus simply repeating the same month last year. The eight-input score here uses the same 180 rows, not the full 193-row test.")
    section("Training details and hyperparameters")
    a, b = st.columns(2)
    for col, title, name, settings in [
        (a, "Historical forecasting", SELECTED, FORECAST),
        (b, "Water demand estimation", ESTIMATION_SELECTED, BENCH)
    ]:
        with col:
            panel(title, f"<b>{escape(name)}</b> · {settings['training_records']:,} records across {settings['training_areas']} areas.<br>"
                  f"Training period: {settings['training_period']}<br>Training target: {escape(settings['target'])}")
            with st.expander("Selected model parameters"):
                values = settings["params"]
                shown = ["n_estimators", "min_samples_leaf", "max_features", "bootstrap",
                         "random_state", "learning_rate", "max_depth", "max_iter", "max_leaf_nodes", "fit_intercept"]
                table(pd.DataFrame([{"Parameter": key, "Value": str(values[key])} for key in shown if key in values]))
    panel("Important limitations", "Results apply to reported California residential consumption. Household counts are estimates. "
          "The historical forecast assumes actual prior consumption and supplied weather. "
          "The eight-input estimate has limited reliability for new areas. Ranges are indicative and the 30-day total is a standardized projection.", True)
    download(final.rename(columns={"R2": "R²"}), "Download selected model scores", "waterinsight_model_scores.csv")


# ---------- Navigation ----------
with st.sidebar:
    st.markdown('<div class="wi-brand-wrap"><div class="wi-brand">Water<span>Insight</span></div><div class="wi-tagline">WATER DEMAND INTELLIGENCE</div></div><div class="wi-side-rule"></div><div class="wi-side-label">WORKSPACE</div>',unsafe_allow_html=True)
    if st.session_state.get("page") not in PAGES:
        st.session_state.page = PAGES[0]
    for name in PAGES:
        if st.button(name, key="nav_"+name, type="primary" if st.session_state.page == name else "secondary",
                     use_container_width=True):
            change_page(name)
    st.markdown(f'<div class="wi-side-rule"></div><div class="wi-side-label">PROJECT DETAILS</div><div class="wi-side-info"><b>Scope</b>Residential water consumption<br><b>Model</b>{SELECTED} (forecast) · {ESTIMATION_SELECTED} (estimate)<br><b>Data region</b>California, USA</div>',unsafe_allow_html=True)

{
    "Data Overview": page_overview,
    "Water Demand Prediction": page_prediction,
    "Future Demand Planning": page_planning,
    "Data Analytics": page_analytics,
    "Anomaly Detection": page_anomalies,
    "Model Information": page_model,
}[st.session_state.page]()

st.markdown('<div class="wi-footer">WaterInsight · Residential water consumption intelligence</div>', unsafe_allow_html=True)
