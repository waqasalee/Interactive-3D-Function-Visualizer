import ast
import operator

import numpy as np
import plotly.graph_objects as go
import streamlit as st

# =====================================================================
# STEP 1: PAGE CONFIG
# =====================================================================
st.set_page_config(
    page_title="3D Function Visualizer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =====================================================================
# STEP 2: THEMES (Dark Navy / Light)
# =====================================================================
THEMES = {
    "Dark": {
        "bg": "#0a1224",
        "sidebar": "#0d1830",
        "card": "rgba(20, 38, 72, 0.55)",
        "border": "rgba(80, 140, 255, 0.25)",
        "text": "#e6edf8",
        "muted": "#8fa3c4",
        "accent": "#3b82f6",
        "grid": "rgba(143, 163, 196, 0.18)",
        "plotly_text": "#e6edf8",
    },
    "Light": {
        "bg": "#f3f6fc",
        "sidebar": "#ffffff",
        "card": "#ffffff",
        "border": "#d5deee",
        "text": "#0f1b33",
        "muted": "#5b6b86",
        "accent": "#2563eb",
        "grid": "rgba(15, 27, 51, 0.12)",
        "plotly_text": "#0f1b33",
    },
}

CSS_TEMPLATE = """
<style>
.stApp { background: __BG__; color: __TEXT__; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] {
    background: __SIDEBAR__;
    border-right: 1px solid __BORDER__;
}
html, body, [class*="css"], .stMarkdown, p, label, span, li {
    color: __TEXT__;
}
h1, h2, h3, h4 { color: __TEXT__ !important; letter-spacing: 0.2px; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1400px; }

/* Hero */
.hero {
    background: linear-gradient(135deg, __CARD__, transparent);
    border: 1px solid __BORDER__;
    border-radius: 18px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1.2rem;
}
.hero h1 { margin: 0 0 .3rem 0; font-size: 2rem; }
.hero p { margin: 0; color: __MUTED__; font-size: 1rem; }

/* KPI cards */
.kpi {
    background: __CARD__;
    border: 1px solid __BORDER__;
    border-radius: 14px;
    padding: 1rem 1.1rem;
    backdrop-filter: blur(8px);
    height: 100%;
}
.kpi .label { color: __MUTED__; font-size: .8rem; text-transform: uppercase; letter-spacing: .08em; }
.kpi .value { color: __TEXT__; font-size: 1.7rem; font-weight: 700; margin-top: .2rem; }
.kpi .sub { color: __ACCENT__; font-size: .8rem; margin-top: .1rem; }

/* Bordered containers used as panels */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: __CARD__;
    border: 1px solid __BORDER__ !important;
    border-radius: 16px;
}

/* Tabs */
button[data-baseweb="tab"] { color: __MUTED__; font-weight: 600; }
button[data-baseweb="tab"][aria-selected="true"] { color: __ACCENT__; }
div[data-baseweb="tab-highlight"] { background-color: __ACCENT__; }

/* Inputs */
div[data-baseweb="select"] > div, .stTextInput input {
    background: __CARD__ !important;
    border-color: __BORDER__ !important;
    color: __TEXT__ !important;
}
code { color: __ACCENT__; }

/* Responsive */
@media (max-width: 768px) {
    .block-container { padding: 1rem .8rem 2rem .8rem; }
    .hero h1 { font-size: 1.5rem; }
    .kpi .value { font-size: 1.3rem; }
}
</style>
"""


def apply_theme(theme):
    css = CSS_TEMPLATE
    for key, token in [
        ("bg", "__BG__"), ("sidebar", "__SIDEBAR__"), ("card", "__CARD__"),
        ("border", "__BORDER__"), ("text", "__TEXT__"),
        ("muted", "__MUTED__"), ("accent", "__ACCENT__"),
    ]:
        css = css.replace(token, theme[key])
    st.markdown(css, unsafe_allow_html=True)


def style_figure(fig, theme, height, is_3d=False):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=theme["plotly_text"]),
        margin=dict(l=10, r=10, t=40, b=10),
    )
    if is_3d:
        axis = dict(
            gridcolor=theme["grid"],
            backgroundcolor="rgba(0,0,0,0)",
            color=theme["plotly_text"],
        )
        fig.update_layout(scene=dict(
            xaxis=dict(title="X", **axis),
            yaxis=dict(title="Y", **axis),
            zaxis=dict(title="Z", **axis),
        ))
    else:
        fig.update_xaxes(gridcolor=theme["grid"], zeroline=False)
        fig.update_yaxes(gridcolor=theme["grid"], zeroline=False)
    return fig


def kpi_card(label, value, sub=""):
    return (
        f'<div class="kpi"><div class="label">{label}</div>'
        f'<div class="value">{value}</div><div class="sub">{sub}</div></div>'
    )


# =====================================================================
# STEP 3: SAFE EXPRESSION EVALUATOR (unchanged logic)
# =====================================================================
def calculate(node, x, y):
    operations = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
    }
    math_functions = {
        "sin": np.sin, "cos": np.cos, "tan": np.tan,
        "exp": np.exp, "sqrt": np.sqrt, "log": np.log, "abs": np.abs,
    }

    if isinstance(node, ast.Expression):
        return calculate(node.body, x, y)

    elif isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("Only numeric constants are allowed.")

    elif isinstance(node, ast.Name):
        variables = {"x": x, "y": y, "pi": np.pi, "e": np.e}
        if node.id in variables:
            return variables[node.id]
        raise ValueError("Unknown variable.")

    elif isinstance(node, ast.BinOp):
        op = type(node.op)
        if op not in operations:
            raise ValueError("Unsupported operator.")
        return operations[op](calculate(node.left, x, y), calculate(node.right, x, y))

    elif isinstance(node, ast.UnaryOp):
        value = calculate(node.operand, x, y)
        if isinstance(node.op, ast.USub):
            return -value
        if isinstance(node.op, ast.UAdd):
            return value
        raise ValueError("Unsupported operation.")

    elif isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Invalid function.")
        name = node.func.id
        if name not in math_functions or len(node.args) != 1:
            raise ValueError("Unsupported mathematical function.")
        return math_functions[name](calculate(node.args[0], x, y))

    raise ValueError("Invalid mathematical expression.")


def custom_function(expression, x, y):
    tree = ast.parse(expression, mode="eval")
    result = calculate(tree, x, y)

    if np.isscalar(result):
        result = np.full(x.shape, result)

    result = np.asarray(result, dtype=float)

    if result.shape != x.shape:
        raise ValueError("Invalid result dimensions.")
    if not np.all(np.isfinite(result)):
        raise ValueError("Function has undefined values in this domain.")
    return result


# =====================================================================
# STEP 4: FUNCTION CATALOG
# =====================================================================
FUNCTIONS = {
    "Paraboloid": {
        "latex": "x^2 + y^2",
        "desc": "A bowl-shaped surface with a single minimum at the origin.",
    },
    "Saddle": {
        "latex": "x^2 - y^2",
        "desc": "Curves up along x and down along y, forming a saddle point at the origin.",
    },
    "Gaussian Hill": {
        "latex": "e^{-(x^2 + y^2)}",
        "desc": "A smooth bell-shaped hill with its peak at the origin.",
    },
    "Sine Wave": {
        "latex": "\\sin(x)\\cos(y)",
        "desc": "A periodic wave pattern of alternating peaks and valleys.",
    },
    "Temperature Distribution": {
        "latex": "25 + 10e^{-\\frac{(x-1)^2 + (y-1)^2}{4}}",
        "desc": "Simulated temperature distribution on a metal plate, hottest at (1, 1).",
    },
    "Custom Function": {
        "latex": "",
        "desc": "Enter your own f(x, y) in the sidebar.",
    },
}


def evaluate(selected, X, Y, expression):
    if selected == "Paraboloid":
        return X**2 + Y**2
    if selected == "Saddle":
        return X**2 - Y**2
    if selected == "Gaussian Hill":
        return np.exp(-(X**2 + Y**2))
    if selected == "Sine Wave":
        return np.sin(X) * np.cos(Y)
    if selected == "Temperature Distribution":
        return 25 + 10 * np.exp(-((X - 1) ** 2 + (Y - 1) ** 2) / 4)
    return custom_function(expression, X, Y)


# =====================================================================
# STEP 5: SIDEBAR (theme + function selection + controls)
# =====================================================================
st.sidebar.title("📈 Controls")

theme_name = st.sidebar.radio("Theme", ["Dark", "Light"], horizontal=True)
theme = THEMES[theme_name]
apply_theme(theme)

st.sidebar.divider()
st.sidebar.subheader("Function Selection")
selected = st.sidebar.selectbox("Choose a function:", list(FUNCTIONS.keys()))

expression = ""
if selected == "Custom Function":
    expression = st.sidebar.text_input("Enter f(x,y):", value="x**2 + y**2")
    st.sidebar.caption("Use ** for powers, * for multiplication.")
    st.sidebar.caption("Supported: sin, cos, tan, exp, sqrt, log, abs, pi, e.")

st.sidebar.divider()
st.sidebar.subheader("Plot Settings")
limit = st.sidebar.slider("Domain limit (±)", 1.0, 10.0, 5.0, 0.5)
resolution = st.sidebar.slider("Resolution", 30, 200, 100, 10)
colorscale = st.sidebar.selectbox(
    "Color scale", ["Viridis", "Blues", "Plasma", "Cividis", "Turbo", "Ice"]
)

# =====================================================================
# STEP 6: HEADER / INTRO
# =====================================================================
st.markdown(
    """
    <div class="hero">
        <h1>Interactive 3D Function Visualizer</h1>
        <p>Explore functions of two variables through 3D surfaces, level curves,
        contour maps and cross-sections. Pick a function from the sidebar to begin.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# =====================================================================
# STEP 7: COMPUTE
# =====================================================================
x = np.linspace(-limit, limit, resolution)
y = np.linspace(-limit, limit, resolution)
X, Y = np.meshgrid(x, y)

if selected == "Custom Function" and not expression.strip():
    st.warning("Please enter a function.")
    st.stop()

try:
    Z = evaluate(selected, X, Y, expression)
except Exception as error:
    st.error(f"Unable to calculate function: {error}")
    st.stop()

z_min, z_max, z_mean = float(np.min(Z)), float(np.max(Z)), float(np.mean(Z))

# =====================================================================
# STEP 8: KPI CARDS
# =====================================================================
k1, k2, k3, k4 = st.columns(4)
k1.markdown(kpi_card("X / Y Domain", f"[-{limit:g}, {limit:g}]", "both axes"), unsafe_allow_html=True)
k2.markdown(kpi_card("Approx. Minimum", f"{z_min:.3f}", "over plotting grid"), unsafe_allow_html=True)
k3.markdown(kpi_card("Approx. Maximum", f"{z_max:.3f}", "over plotting grid"), unsafe_allow_html=True)
k4.markdown(kpi_card("Mean Value", f"{z_mean:.3f}", f"{resolution}×{resolution} grid"), unsafe_allow_html=True)

st.write("")

# =====================================================================
# STEP 9: MATHEMATICAL INFORMATION PANEL
# =====================================================================
with st.container(border=True):
    st.subheader(selected)
    info = FUNCTIONS[selected]
    if selected == "Custom Function":
        st.code("f(x,y) = " + expression)
    else:
        st.latex("z = " + info["latex"])
    st.caption(info["desc"])
    st.caption("Range values are estimated over the selected plotting grid.")

st.write("")

# =====================================================================
# STEP 10: VISUALIZATIONS (organized in tabs)
# =====================================================================
tab_surface, tab_contours, tab_section = st.tabs(
    ["🧊 3D Surface", "🗺️ Contours", "✂️ Cross-Section"]
)

with tab_surface:
    with st.container(border=True):
        fig = go.Figure(data=[go.Surface(x=X, y=Y, z=Z, colorscale=colorscale)])
        style_figure(fig, theme, 620, is_3d=True)
        st.plotly_chart(fig, use_container_width=True)

with tab_contours:
    c1, c2 = st.columns(2)

    with c1:
        with st.container(border=True):
            st.markdown("**Level Curves**")
            level_fig = go.Figure(
                data=go.Contour(
                    x=x, y=y, z=Z,
                    contours=dict(coloring="lines", showlabels=True),
                    colorscale=colorscale,
                )
            )
            style_figure(level_fig, theme, 450)
            level_fig.update_layout(xaxis_title="X", yaxis_title="Y")
            st.plotly_chart(level_fig, use_container_width=True)

    with c2:
        with st.container(border=True):
            st.markdown("**Contour Map**")
            contour_fig = go.Figure(
                data=go.Contour(
                    x=x, y=y, z=Z,
                    contours=dict(coloring="heatmap", showlines=True),
                    colorscale=colorscale,
                )
            )
            style_figure(contour_fig, theme, 450)
            contour_fig.update_layout(xaxis_title="X", yaxis_title="Y")
            st.plotly_chart(contour_fig, use_container_width=True)

with tab_section:
    with st.container(border=True):
        st.write("Explore vertical slices of the 3D surface by fixing either X or Y.")

        s1, s2 = st.columns(2)
        with s1:
            direction = st.selectbox(
                "Cross-section direction:",
                ["Fix X (x = constant)", "Fix Y (y = constant)"],
            )
        with s2:
            fixed_value = st.slider(
                "Fixed value:",
                min_value=-float(limit),
                max_value=float(limit),
                value=0.0,
                step=0.5,
            )

        if direction == "Fix X (x = constant)":
            index = int(np.argmin(np.abs(x - fixed_value)))
            section_z = Z[:, index]
            horizontal_values, horizontal_label = y, "Y"
        else:
            index = int(np.argmin(np.abs(y - fixed_value)))
            section_z = Z[index, :]
            horizontal_values, horizontal_label = x, "X"

        cross_fig = go.Figure()
        cross_fig.add_trace(
            go.Scatter(
                x=horizontal_values, y=section_z, mode="lines",
                name="Cross-Section",
                line=dict(width=3, color=theme["accent"]),
                fill="tozeroy",
                fillcolor="rgba(59, 130, 246, 0.15)",
            )
        )
        style_figure(cross_fig, theme, 430)
        cross_fig.update_layout(
            title=f"Cross-Section at {fixed_value:g}",
            xaxis_title=horizontal_label,
            yaxis_title="Z = f(x,y)",
        )
        st.plotly_chart(cross_fig, use_container_width=True)

st.caption("Built with Streamlit, NumPy and Plotly.")