import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from dash import Dash, dcc, html, Input, Output, callback, dash_table
import numpy as np
import os

# HPSNZ colour palette
C = {
    "black":       "#000000",
    "orange":      "#DB6B30",
    "silver":      "#BBBCBC",
    "red":         "#EE5340",
    "aqua":        "#00AEC7",
    "blue":        "#0E4174",
    "green":       "#79BE70",
    "surface":     "#FFFFFF",
    "surface-alt": "#F7F7F7",
    "nav-bg":      "#1A1A1A",
}

# Diverging heatmap scale: blue → white → red
HPSNZ_SCALE = [[0, C["blue"]], [0.5, C["surface"]], [1, C["red"]]]

# Categorical colour sequence for scatter plots
HPSNZ_SEQ = [C["blue"], C["orange"], C["aqua"], C["green"], C["red"], C["silver"]]

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
# Try multiple candidate locations so the app finds Master.xlsx regardless of
# how Gunicorn sets __file__ or the working directory on Plotly Cloud.
_CANDIDATES = [
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "Master.xlsx"),
    os.path.join(os.getcwd(), "Master.xlsx"),
    "/app/Master.xlsx",
]
DATA_PATH = next((p for p in _CANDIDATES if os.path.exists(p)), _CANDIDATES[0])


def load_data() -> pd.DataFrame:
    if not os.path.exists(DATA_PATH):
        checked = "\n  ".join(_CANDIDATES)
        raise FileNotFoundError(
            f"Master.xlsx not found. Locations checked:\n  {checked}\n"
            f"__file__ = {__file__}\n"
            f"cwd = {os.getcwd()}"
        )
    df = pd.read_excel(DATA_PATH, engine="openpyxl")
    # Ensure Date is datetime
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df


try:
    df = load_data()
    _DATA_ERROR = None
except Exception as _exc:
    import traceback
    _DATA_ERROR = traceback.format_exc()
    # Create an empty stub so the rest of the module can still import
    df = pd.DataFrame()

# Numeric columns only (used throughout the dashboard)
NUMERIC_COLS = df.select_dtypes(include="number").columns.tolist()

# Categorical / grouping columns for filter dropdowns
GROUPING_COLS = ["Athlete", "Bike", "Intent", "HeadSetOrientation", "Fork Orientation"]
GROUPING_COLS = [c for c in GROUPING_COLS if c in df.columns]

# Athlete groups
_all_athletes = sorted(df["Athlete"].dropna().unique().tolist()) if "Athlete" in df.columns else []
ATHLETE_GROUPS = {
    "Endurance": [a for a in _all_athletes if a not in ("EA", "KL")],
    "ME":        [a for a in ["AG", "CS", "KH", "TS"] if a in _all_athletes],
    "SP":        [a for a in ["KL", "EA"]            if a in _all_athletes],
}

# Correlation matrix column groups
CORR_COLS_1 = [c for c in ["HT Angle", "Trail", "Rake Horiz", "FC (mm)",
                            "Avg Position", "Std Dev about 0 (RMS)", "Std Dev about Mean"] if c in NUMERIC_COLS]
CORR_COLS_2 = [c for c in ["HT Angle", "Trail", "Rake Horiz", "FC (mm)",
                            "Handling Response", "Holding Black Line",
                            "Stiffness Feel", "Cornering Transition Stability", "Overall"] if c in NUMERIC_COLS]
CORR_COLS_3 = [c for c in ["Avg Position", "Std Dev about 0 (RMS)", "Std Dev about Mean",
                            "Handling Response", "Holding Black Line",
                            "Stiffness Feel", "Cornering Transition Stability", "Overall"] if c in NUMERIC_COLS]

# All unique cols across groups (used by scatter dropdowns)
DEFAULT_CORR_COLS = list(dict.fromkeys(CORR_COLS_1 + CORR_COLS_2 + CORR_COLS_3))

# FC (mm) slider range
_fc_min = float(np.floor(df["FC (mm)"].min())) if "FC (mm)" in df.columns else 0
_fc_max = float(np.ceil(df["FC (mm)"].max()))  if "FC (mm)" in df.columns else 1000

# HT Angle unique values
_ht_angles = sorted(df["HT Angle"].dropna().unique().tolist()) if "HT Angle" in df.columns else []

# ---------------------------------------------------------------------------
# App layout
# ---------------------------------------------------------------------------
app = Dash(__name__, title="Line Detector Dashboard", suppress_callback_exceptions=False, serve_locally=True)
server = app.server  # Required for Plotly Cloud / WSGI deployment

# If data failed to load, show a clear error page instead of a broken dashboard
if _DATA_ERROR:
    app.layout = html.Div(
        style={"fontFamily": "Arial, sans-serif", "padding": "40px", "maxWidth": "800px", "margin": "0 auto"},
        children=[
            html.H2("⚠️ Dashboard failed to start", style={"color": "#EE5340"}),
            html.P("The data file could not be loaded. Make sure Master.xlsx is deployed alongside Dashboard.py."),
            html.Pre(
                _DATA_ERROR,
                style={
                    "background": "#f4f4f4", "padding": "16px", "borderRadius": "4px",
                    "fontSize": "0.8rem", "overflowX": "auto", "whiteSpace": "pre-wrap",
                },
            ),
        ],
    )
else:
    app.layout = html.Div(
    style={"fontFamily": "Arial, sans-serif", "backgroundColor": C["surface-alt"], "minHeight": "100vh"},
    children=[
        # ── Header ──────────────────────────────────────────────────────────
        html.Div(
            style={
                "backgroundColor": C["nav-bg"],
                "color": C["surface"],
                "padding": "20px 32px",
                "borderBottom": f"3px solid {C['orange']}",
                "display": "flex",
                "alignItems": "center",
                "gap": "16px",
            },
            children=[
                html.H1("Line Detector – Analysis Dashboard", style={"margin": 0, "fontSize": "1.6rem"}),
                html.Span(
                    f"{len(df)} rows · {len(df.columns)} columns",
                    style={"fontSize": "0.85rem", "opacity": "0.65", "marginTop": "4px"},
                ),
            ],
        ),

        # ── Filters bar ─────────────────────────────────────────────────────
        html.Div(
            style={
                "backgroundColor": C["surface"],
                "padding": "14px 32px",
                "display": "flex",
                "flexWrap": "wrap",
                "gap": "20px",
                "alignItems": "flex-end",
                "boxShadow": "0 1px 4px rgba(0,0,0,0.08)",
            },
            children=[
                html.Div(
                    [
                        html.Label("Filter by Athlete", style={"fontSize": "0.78rem", "color": C["blue"], "fontWeight": "600"}),
                        dcc.Dropdown(
                            id="filter-athlete",
                            options=(
                                [{"label": "All", "value": "All"}]
                                + [{"label": "── Groups ──", "value": "_grp", "disabled": True}]
                                + [{"label": f"{g}  ({', '.join(v)})", "value": g} for g, v in ATHLETE_GROUPS.items()]
                                + [{"label": "── Individual ──", "value": "_ind", "disabled": True}]
                                + [{"label": a, "value": a} for a in _all_athletes]
                            ) if "Athlete" in df.columns else [],
                            value="All",
                            clearable=False,
                            style={"width": "220px"},
                        ),
                    ]
                ),
                html.Div(
                    [
                        html.Label("Filter by Bike", style={"fontSize": "0.78rem", "color": C["blue"], "fontWeight": "600"}),
                        dcc.Dropdown(
                            id="filter-bike",
                            options=(
                                [{"label": "All", "value": "All"}]
                                + [{"label": str(v), "value": v} for v in sorted(df["Bike"].dropna().unique())]
                                if "Bike" in df.columns
                                else []
                            ),
                            value="All",
                            clearable=False,
                            style={"width": "130px"},
                        ),
                    ]
                ),
                html.Div(
                    [
                        html.Label("Filter by Intent", style={"fontSize": "0.78rem", "color": C["blue"], "fontWeight": "600"}),
                        dcc.Dropdown(
                            id="filter-intent",
                            options=(
                                [{"label": "All", "value": "All"}]
                                + [{"label": v, "value": v} for v in sorted(df["Intent"].dropna().unique())]
                                if "Intent" in df.columns
                                else []
                            ),
                            value="Black",
                            clearable=False,
                            style={"width": "160px"},
                        ),
                    ]
                ),
                html.Div(
                    [
                        html.Label("Correlation method", style={"fontSize": "0.78rem", "color": C["blue"], "fontWeight": "600"}),
                        dcc.Dropdown(
                            id="corr-method",
                            options=[
                                {"label": "Pearson", "value": "pearson"},
                                {"label": "Spearman", "value": "spearman"},
                                {"label": "Kendall", "value": "kendall"},
                            ],
                            value="pearson",
                            clearable=False,
                            style={"width": "150px"},
                        ),
                    ]
                ),
                html.Div(
                    [
                        html.Label("Filter by HT Angle", style={"fontSize": "0.78rem", "color": C["blue"], "fontWeight": "600"}),
                        dcc.Dropdown(
                            id="filter-ht-angle",
                            options=(
                                [{"label": "All", "value": "All"}]
                                + [{"label": str(v), "value": v} for v in _ht_angles]
                            ) if _ht_angles else [],
                            value="All",
                            clearable=False,
                            style={"width": "130px"},
                        ),
                    ]
                ),
                html.Div(
                    style={"minWidth": "260px"},
                    children=[
                        html.Label(
                            id="filter-fc-label",
                            children=f"FC (mm): {_fc_min:.0f} – {_fc_max:.0f}",
                            style={"fontSize": "0.78rem", "color": C["blue"], "fontWeight": "600"},
                        ),
                        dcc.RangeSlider(
                            id="filter-fc",
                            min=_fc_min,
                            max=_fc_max,
                            step=0.5,
                            value=[_fc_min, _fc_max],
                            marks={int(_fc_min): str(int(_fc_min)), int(_fc_max): str(int(_fc_max))},
                            tooltip={"placement": "bottom", "always_visible": False},
                        ),
                    ]
                ),
            ],
        ),

        # ── Main content ─────────────────────────────────────────────────────
        html.Div(
            style={"padding": "24px 32px", "display": "flex", "flexDirection": "column", "gap": "24px"},
            children=[

                # Correlation matrices in tabs
                html.Div(
                    style={"backgroundColor": "white", "borderRadius": "8px",
                           "boxShadow": "0 1px 6px rgba(0,0,0,0.08)", "padding": "20px"},
                    children=[
                        dcc.Tabs(
                            value="tab-1",
                            colors={"border": C["silver"], "primary": C["blue"], "background": C["surface-alt"]},
                            style={"marginBottom": "16px"},
                            children=[
                                dcc.Tab(
                                    label="Geometry vs. Performance",
                                    value="tab-1",
                                    style={"fontWeight": "600", "color": C["blue"]},
                                    selected_style={"fontWeight": "700", "color": C["surface"],
                                                    "backgroundColor": C["blue"], "borderTop": f"3px solid {C['orange']}"},
                                    children=[
                                        html.P(id="corr-subtitle-1",
                                               style={"margin": "12px 0 8px 0", "color": C["silver"], "fontSize": "0.82rem"}),
                                        dcc.Graph(id="corr-heatmap-1", config={"displayModeBar": True}, style={"height": "560px"}),
                                    ],
                                ),
                                dcc.Tab(
                                    label="Geometry vs. Subjective Ratings",
                                    value="tab-2",
                                    style={"fontWeight": "600", "color": C["blue"]},
                                    selected_style={"fontWeight": "700", "color": C["surface"],
                                                    "backgroundColor": C["blue"], "borderTop": f"3px solid {C['orange']}"},
                                    children=[
                                        html.P(id="corr-subtitle-2",
                                               style={"margin": "12px 0 8px 0", "color": C["silver"], "fontSize": "0.82rem"}),
                                        dcc.Graph(id="corr-heatmap-2", config={"displayModeBar": True}, style={"height": "590px"}),
                                    ],
                                ),
                                dcc.Tab(
                                    label="Performance vs. Subjective Ratings",
                                    value="tab-3",
                                    style={"fontWeight": "600", "color": C["blue"]},
                                    selected_style={"fontWeight": "700", "color": C["surface"],
                                                    "backgroundColor": C["blue"], "borderTop": f"3px solid {C['orange']}"},
                                    children=[
                                        html.P(id="corr-subtitle-3",
                                               style={"margin": "12px 0 8px 0", "color": C["silver"], "fontSize": "0.82rem"}),
                                        dcc.Graph(id="corr-heatmap-3", config={"displayModeBar": True}, style={"height": "560px"}),
                                    ],
                                ),
                            ],
                        ),
                    ],
                ),

                # Scatter plot
                html.Div(
                    style={
                        "backgroundColor": "white",
                        "borderRadius": "8px",
                        "boxShadow": "0 1px 6px rgba(0,0,0,0.08)",
                        "padding": "20px",
                    },
                    children=[
                        html.H2("Scatter Plot", style={"margin": "0 0 16px 0", "fontSize": "1.1rem", "color": C["blue"]}),
                        html.Div(
                            style={"display": "flex", "gap": "24px", "marginBottom": "16px", "flexWrap": "wrap"},
                            children=[
                                html.Div([
                                    html.Label("X axis", style={"fontSize": "0.78rem", "color": C["blue"], "fontWeight": "600"}),
                                    dcc.Dropdown(
                                        id="scatter-x",
                                        options=[{"label": c, "value": c} for c in DEFAULT_CORR_COLS],
                                        value=DEFAULT_CORR_COLS[0] if DEFAULT_CORR_COLS else None,
                                        clearable=False,
                                        style={"width": "240px"},
                                    ),
                                ]),
                                html.Div([
                                    html.Label("Y axis", style={"fontSize": "0.78rem", "color": C["blue"], "fontWeight": "600"}),
                                    dcc.Dropdown(
                                        id="scatter-y",
                                        options=[{"label": c, "value": c} for c in DEFAULT_CORR_COLS],
                                        value=DEFAULT_CORR_COLS[1] if len(DEFAULT_CORR_COLS) > 1 else None,
                                        clearable=False,
                                        style={"width": "240px"},
                                    ),
                                ]),
                                html.Div([
                                    html.Label("Colour by", style={"fontSize": "0.78rem", "color": C["blue"], "fontWeight": "600"}),
                                    dcc.Dropdown(
                                        id="scatter-color",
                                        options=[{"label": "None", "value": "None"}]
                                                + [{"label": c, "value": c} for c in GROUPING_COLS],
                                        value="Athlete",
                                        clearable=False,
                                        style={"width": "180px"},
                                    ),
                                ]),
                            ],
                        ),
                        dcc.Graph(id="scatter-plot", config={"displayModeBar": True}, style={"height": "500px"}),
                    ],
                ),

                # Data table
                html.Div(
                    style={"backgroundColor": "white", "borderRadius": "8px",
                           "boxShadow": "0 1px 6px rgba(0,0,0,0.08)", "padding": "20px"},
                    children=[
                        html.H2("Data", style={"margin": "0 0 16px 0", "fontSize": "1.1rem", "color": C["blue"]}),
                        dash_table.DataTable(
                            id="data-table",
                            columns=[{"name": c, "id": c} for c in df.columns],
                            data=df.astype(str).to_dict("records"),
                            page_size=20,
                            sort_action="native",
                            filter_action="native",
                            style_table={"overflowX": "auto"},
                            style_header={
                                "backgroundColor": C["blue"],
                                "color": C["surface"],
                                "fontWeight": "700",
                                "fontFamily": "Arial, sans-serif",
                                "fontSize": "0.8rem",
                                "border": "none",
                                "whiteSpace": "nowrap",
                            },
                            style_cell={
                                "fontFamily": "Arial, sans-serif",
                                "fontSize": "0.82rem",
                                "padding": "7px 12px",
                                "border": "none",
                                "borderBottom": f"1px solid {C['surface-alt']}",
                                "whiteSpace": "nowrap",
                                "overflow": "hidden",
                                "textOverflow": "ellipsis",
                                "maxWidth": "180px",
                            },
                            style_data_conditional=[
                                {"if": {"row_index": "odd"}, "backgroundColor": C["surface-alt"]},
                                {"if": {"state": "selected"},
                                 "backgroundColor": "#dce8f5", "border": f"1px solid {C['blue']}"},
                            ],
                            style_filter={
                                "fontFamily": "Arial, sans-serif",
                                "fontSize": "0.78rem",
                            },
                        ),
                    ],
                ),

            ],
        ),
    ],
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def apply_filters(athlete, bike, intent, ht_angle="All", fc_range=None):
    filtered = df.copy()
    if athlete != "All" and "Athlete" in filtered.columns:
        if athlete in ATHLETE_GROUPS:
            filtered = filtered[filtered["Athlete"].isin(ATHLETE_GROUPS[athlete])]
        else:
            filtered = filtered[filtered["Athlete"] == athlete]
    if bike != "All" and "Bike" in filtered.columns:
        filtered = filtered[filtered["Bike"] == bike]
    if intent != "All" and "Intent" in filtered.columns:
        filtered = filtered[filtered["Intent"] == intent]
    if ht_angle != "All" and "HT Angle" in filtered.columns:
        filtered = filtered[filtered["HT Angle"] == ht_angle]
    if fc_range is not None and "FC (mm)" in filtered.columns:
        filtered = filtered[
            (filtered["FC (mm)"] >= fc_range[0]) & (filtered["FC (mm)"] <= fc_range[1])
        ]
    return filtered


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------

def _make_heatmap(filtered, columns, method):
    """Build a Heatmap figure and subtitle string for the given columns."""
    sub = filtered[columns].dropna(how="all")
    corr = sub.corr(method=method)
    z = corr.values
    labels = corr.columns.tolist()
    n = len(labels)
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            colorscale=HPSNZ_SCALE,
            zmid=0, zmin=-1, zmax=1,
            text=np.round(z, 2),
            texttemplate="%{text}",
            textfont={"size": 10},
            hoverongaps=False,
            hovertemplate="<b>%{y}</b> × <b>%{x}</b><br>r = %{z:.3f}<extra></extra>",
            colorbar=dict(title="r", thickness=14, len=0.9),
        )
    )
    fig.update_layout(
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(tickangle=-45, tickfont=dict(size=11), showgrid=False),
        yaxis=dict(tickfont=dict(size=11), showgrid=False, autorange="reversed"),
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    subtitle = f"{method.capitalize()} correlation · {n} columns · {len(sub)} rows used"
    return fig, subtitle


@callback(
    Output("corr-heatmap-1", "figure"),
    Output("corr-subtitle-1", "children"),
    Input("filter-athlete", "value"),
    Input("filter-bike", "value"),
    Input("filter-intent", "value"),
    Input("corr-method", "value"),
    Input("filter-ht-angle", "value"),
    Input("filter-fc", "value"),
)
def update_correlation_1(athlete, bike, intent, method, ht_angle, fc_range):
    return _make_heatmap(apply_filters(athlete, bike, intent, ht_angle, fc_range), CORR_COLS_1, method)


@callback(
    Output("corr-heatmap-2", "figure"),
    Output("corr-subtitle-2", "children"),
    Input("filter-athlete", "value"),
    Input("filter-bike", "value"),
    Input("filter-intent", "value"),
    Input("corr-method", "value"),
    Input("filter-ht-angle", "value"),
    Input("filter-fc", "value"),
)
def update_correlation_2(athlete, bike, intent, method, ht_angle, fc_range):
    return _make_heatmap(apply_filters(athlete, bike, intent, ht_angle, fc_range), CORR_COLS_2, method)


@callback(
    Output("corr-heatmap-3", "figure"),
    Output("corr-subtitle-3", "children"),
    Input("filter-athlete", "value"),
    Input("filter-bike", "value"),
    Input("filter-intent", "value"),
    Input("corr-method", "value"),
    Input("filter-ht-angle", "value"),
    Input("filter-fc", "value"),
)
def update_correlation_3(athlete, bike, intent, method, ht_angle, fc_range):
    return _make_heatmap(apply_filters(athlete, bike, intent, ht_angle, fc_range), CORR_COLS_3, method)


@callback(
    Output("scatter-plot", "figure"),
    Input("filter-athlete", "value"),
    Input("filter-bike", "value"),
    Input("filter-intent", "value"),
    Input("scatter-x", "value"),
    Input("scatter-y", "value"),
    Input("scatter-color", "value"),
    Input("filter-ht-angle", "value"),
    Input("filter-fc", "value"),
)
def update_scatter(athlete, bike, intent, x_col, y_col, color_col, ht_angle, fc_range):
    filtered = apply_filters(athlete, bike, intent, ht_angle, fc_range)

    if not x_col or not y_col:
        return go.Figure()

    sub = filtered[[x_col, y_col] + ([color_col] if color_col and color_col != "None" else [])].dropna()

    color = color_col if color_col and color_col != "None" else None

    fig = px.scatter(
        sub,
        x=x_col,
        y=y_col,
        color=color,
        color_discrete_sequence=HPSNZ_SEQ,
        hover_data={c: True for c in sub.columns},
        template="simple_white",
    )

    # Compute trendline and annotate with R²
    try:
        x_vals = sub[x_col].values
        y_vals = sub[y_col].values
        slope, intercept = np.polyfit(x_vals, y_vals, 1)
        y_pred = slope * x_vals + intercept
        ss_res = np.sum((y_vals - y_pred) ** 2)
        ss_tot = np.sum((y_vals - np.mean(y_vals)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot != 0 else float("nan")
        eq = f"y = {slope:.3f}x + {intercept:.3f}   R² = {r2:.3f}"
        x_line = np.array([x_vals.min(), x_vals.max()])
        y_line = slope * x_line + intercept
        fig.add_trace(
            go.Scatter(
                x=x_line, y=y_line,
                mode="lines",
                line=dict(color=C["orange"], width=2, dash="solid"),
                name="Trendline",
                hoverinfo="skip",
            )
        )
    except Exception:
        eq = ""

    fig.update_layout(
        xaxis_title=x_col,
        yaxis_title=y_col,
        margin=dict(l=10, r=10, t=40, b=10),
        title=dict(text=eq, font=dict(size=13), x=0.01, xanchor="left"),
        legend=dict(orientation="h", y=-0.15),
    )
    return fig


@callback(
    Output("filter-fc-label", "children"),
    Input("filter-fc", "value"),
)
def update_fc_label(fc_range):
    if fc_range:
        return f"FC (mm): {fc_range[0]:.1f} – {fc_range[1]:.1f}"
    return "FC (mm)"


@callback(
    Output("data-table", "data"),
    Input("filter-athlete", "value"),
    Input("filter-bike", "value"),
    Input("filter-intent", "value"),
    Input("filter-ht-angle", "value"),
    Input("filter-fc", "value"),
)
def update_table(athlete, bike, intent, ht_angle, fc_range):
    filtered = apply_filters(athlete, bike, intent, ht_angle, fc_range)
    return filtered.astype(str).to_dict("records")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True, port=8050)
