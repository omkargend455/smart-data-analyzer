"""
app.py
------
Smart Data Analyzer with AI Insights
A Streamlit application for exploring CSV datasets and generating
AI-powered insights using the Google Gemini API.

Run with:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import time
import io

from ai_utils import get_ai_insights

# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG  (must be the very first Streamlit call)
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title = "Smart Data Analyzer",
    page_icon  = "📊",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)


# ══════════════════════════════════════════════════════════════════════════════
# CUSTOM CSS  – clean, professional dark-accented theme
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    """
    <style>
    /* ── Global ── */
    [data-testid="stAppViewContainer"] { background: #0f1117; }
    [data-testid="stSidebar"]          { background: #161b27; border-right: 1px solid #2a2f3e; }

    /* ── Typography ── */
    h1, h2, h3 { font-family: 'Segoe UI', sans-serif; }
    # h1 { background: linear-gradient(90deg, #4f9cf9, #a78bfa);
    #      -webkit-background-clip: text; 
    #      -webkit-text-fill-color: transparent; }
    h1 {
    color: #ffffff;
}
    /* ── Metric cards ── */
    [data-testid="metric-container"] {
        background    : #1e2333;
        border        : 1px solid #2d3450;
        border-radius : 10px;
        padding       : 12px 16px;
    }

    /* ── Expander header ── */
    [data-testid="stExpander"] summary {
        font-weight : 600;
        font-size   : 0.95rem;
        color       : #a5b4fc;
    }

    /* ── Divider ── */
    hr { border-color: #2a2f3e; margin: 0.8rem 0; }

    /* ── Sidebar text ── */
    .sidebar-label { font-size: 0.78rem; color: #8892b0; text-transform: uppercase;
                     letter-spacing: 0.08em; margin-bottom: 2px; }

    /* ── Badge-style pill ── */
    .pill {
        display: inline-block; padding: 2px 10px;
        border-radius: 999px; font-size: 0.75rem; font-weight: 600;
        background: #1e3a5f; color: #60a5fa; border: 1px solid #2563eb;
    }

    button {
    white-space: nowrap;
    }

    /* ── Badge-style pill ── */
    .pill {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        background: #1e3a5f;
        color: #60a5fa;
        border: 1px solid #2563eb;
    }

    div.stButton > button {
        background: linear-gradient(90deg, #4f9cf9, #a78bfa);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 10px 16px;
        font-weight: 600;
        transition: 0.2s ease;
    }

    div.stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(79, 156, 249, 0.3);
    }

    /* 🔷 Glassmorphism Card */
    .glass-card {
        background: rgba(17, 25, 40, 0.55);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);

        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.08);

        padding: 18px;
        margin-bottom: 16px;

        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.25);
        transition: 0.25s ease;
    }

    .glass-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 12px 40px rgba(79, 156, 249, 0.15);
    }

    /* 🔷 Skeleton Loader */
    .skeleton {
        background: linear-gradient(
            90deg,
            #1e2333 25%,
            #2a2f3e 50%,
            #1e2333 75%
        );
        background-size: 200% 100%;
        animation: shimmer 1.4s infinite;       

        border-radius: 10px;
        height: 16px;
        margin-bottom: 10px;
    }

    @keyframes shimmer {
        0% { background-position: 200% 0; }
        100% { background-position: -200% 0; }
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def load_csv(file_bytes: bytes, file_name: str) -> pd.DataFrame:
    """Read CSV bytes into a DataFrame (cached per unique upload)."""
    return pd.read_csv(io.BytesIO(file_bytes))


def reset_session() -> None:
    """Wipe session state keys created by this app (safe reset)."""
    keys_to_clear = ["df", "ai_insights", "file_name"]
    for key in keys_to_clear:
        st.session_state.pop(key, None)


def get_numeric_cols(df: pd.DataFrame) -> list[str]:
    """Return list of numeric column names."""
    return df.select_dtypes(include="number").columns.tolist()


def get_all_cols(df: pd.DataFrame) -> list[str]:
    return df.columns.tolist()


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

def render_sidebar(df: pd.DataFrame) -> dict:
    """
    Renders sidebar controls and returns a dict of user selections.
    Returns None if df is not yet loaded.
    """
    with st.sidebar:
        st.markdown("## ⚙️ Controls")
        st.markdown("---")

        # ── Visualization Controls ────────────────────────────────────────────
        st.markdown('<p class="sidebar-label">📊 Visualization</p>', unsafe_allow_html=True)

        numeric_cols = get_numeric_cols(df)
        all_cols     = get_all_cols(df)

        if not numeric_cols:
            st.warning("No numeric columns found for charts.")
            viz_col       = None
            chart_type    = None
        else:
            viz_col    = st.selectbox("Column to visualize", numeric_cols, key="viz_col")
            chart_type = st.selectbox(
                "Chart type",
                ["Histogram", "Line", "Bar"],
                key="chart_type",
            )

        st.markdown("---")

        # ── Filtering Controls ────────────────────────────────────────────────
        st.markdown('<p class="sidebar-label">🔍 Data Filter</p>', unsafe_allow_html=True)

        filter_col = st.selectbox("Filter by column", ["— None —"] + all_cols, key="filter_col")
        filter_val = None

        if filter_col != "— None —":
            unique_vals = df[filter_col].dropna().unique().tolist()
            if len(unique_vals) <= 100:                          # Dropdown for low-cardinality
                filter_val = st.selectbox("Select value", unique_vals, key="filter_val")
            else:                                                # Free-text for high-cardinality
                filter_val = st.text_input("Enter value", key="filter_val_text")

        st.markdown("---")

        # ── Reset Button ──────────────────────────────────────────────────────
        if st.button("🗑️ Reset / Upload New File", use_container_width=True):
            reset_session()
            st.rerun()

    return {
        "viz_col"   : viz_col,
        "chart_type": chart_type,
        "filter_col": filter_col if filter_col != "— None —" else None,
        "filter_val": filter_val,
    }


# ══════════════════════════════════════════════════════════════════════════════
# SECTION RENDERERS
# ══════════════════════════════════════════════════════════════════════════════

def render_data_preview(df: pd.DataFrame) -> None:
    """Show dataset head and descriptive statistics."""
    with st.expander("🗂️ Data Preview", expanded=True):
        col1, col2 = st.columns([3, 2])

        with col1:
            st.markdown("**First 10 rows**")
            st.dataframe(df.head(10), use_container_width=True)

        with col2:
            st.markdown("**Descriptive Statistics**")
            st.dataframe(df.describe().round(3), use_container_width=True)


def render_filtered_data(df: pd.DataFrame, filter_col: str | None, filter_val) -> pd.DataFrame:
    """Apply filter and return filtered dataframe; renders result table."""
    if filter_col and filter_val is not None and filter_val != "":
        # Cast filter value to column dtype for safe comparison
        try:
            typed_val = type(df[filter_col].dropna().iloc[0])(filter_val)
        except (ValueError, IndexError):
            typed_val = filter_val

        filtered_df = df[df[filter_col] == typed_val].reset_index(drop=True)
    else:
        filtered_df = df.copy()

    # Show filter summary
    with st.expander("🔍 Filtered Data View", expanded=bool(filter_col)):
        if filter_col and filter_val is not None:
            st.markdown(
                f'Showing rows where <span class="pill">{filter_col}</span> = '
                f'<span class="pill">{filter_val}</span> '
                f'— **{len(filtered_df):,}** of **{len(df):,}** rows',
                unsafe_allow_html=True,
            )
        else:
            st.caption(f"No filter applied — showing all **{len(df):,}** rows.")

        st.dataframe(filtered_df, use_container_width=True, height=250)

    return filtered_df

def render_chart(df: pd.DataFrame, viz_col: str | None, chart_type: str | None) -> None:
    if not viz_col or not chart_type:
        return

    with st.expander("📈 Chart Visualization", expanded=True):
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)

        series = df[viz_col].dropna()

        if chart_type == "Histogram":
            fig = px.histogram(
                df,
                x=viz_col,
                nbins=30,
                title=f"Histogram — {viz_col}",
            )

        elif chart_type == "Line":
            fig = px.line(
                df,
                y=viz_col,
                title=f"Line Chart — {viz_col}",
            )

        elif chart_type == "Bar":
            counts = series.value_counts().head(20).reset_index()
            counts.columns = [viz_col, "count"]

            fig = px.bar(
                counts,
                x=viz_col,
                y="count",
                title=f"Bar Chart — {viz_col} (Top 20)",
            )

        # 🎨 Dark theme + animation feel
        fig.update_layout(
            template="plotly_dark",
            margin=dict(l=20, r=20, t=40, b=20),
            height=350,
        )

        st.plotly_chart(fig, use_container_width=True)

        st.markdown('</div>', unsafe_allow_html=True)

def render_heatmap(df: pd.DataFrame) -> None:
    """Render a Seaborn correlation heatmap for numeric columns."""
    numeric_cols = get_numeric_cols(df)

    with st.expander("🌡️ Correlation Heatmap", expanded=False):
        if len(numeric_cols) < 2:
            st.info("Need at least 2 numeric columns to compute correlations.")
            return

        corr = df[numeric_cols].corr().round(2)

        fig, ax = plt.subplots(figsize=(max(6, len(numeric_cols)), max(4, len(numeric_cols) - 1)))
        fig.patch.set_facecolor("#161b27")

        sns.heatmap(
            corr,
            annot      = True,
            fmt        = ".2f",
            cmap       = "coolwarm",
            linewidths = 0.5,
            linecolor  = "#161b27",
            ax         = ax,
            annot_kws  = {"size": 9, "color": "white"},
        )

        ax.set_facecolor("#1e2333")
        ax.tick_params(colors="#8892b0", labelsize=9)
        ax.set_title("Correlation Matrix", color="#c9d1d9", pad=12)

        # Fix colorbar text color
        cbar = ax.collections[0].colorbar
        cbar.ax.yaxis.set_tick_params(color="#8892b0")
        plt.setp(cbar.ax.yaxis.get_ticklabels(), color="#8892b0")

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


def render_ai_insights(df: pd.DataFrame) -> None:
    """Fetch and display AI insights from Groq; supports refresh."""
    st.markdown("## 🤖 AI Insights")
    st.caption("Powered by Google Gemini · gemini-3.1-flash-lite-preview")

    # ── Step 1: Try reading from secrets.toml ─────────────────────────────────
    api_key = ""
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass  # Will fall through to manual input below

    # ── Step 2: Persist a manually-entered key in session state ───────────────
    # This survives reruns without re-typing
    if api_key:
        # Secrets worked — store it so the input box stays hidden
        st.session_state["gemini_api_key"] = api_key
    else:
        # Secrets failed — show a password input as reliable fallback
        st.markdown(
            '<p style="color:#f59e0b; font-size:0.82rem; margin-bottom:4px;">'
            '⚠️ Key not found in secrets.toml — paste it below:</p>',
            unsafe_allow_html=True,
        )
        entered_key = st.text_input(
            "Gemini API Key",
            type        = "password",
            placeholder = "AIza...",
            key         = "gemini_key_input",
            label_visibility = "collapsed",
        )
        if entered_key:
            st.session_state["gemini_api_key"] = entered_key

    # ── Step 3: Resolve final key from session state ──────────────────────────
    api_key = st.session_state.get("gemini_api_key", "")

    if not api_key:
        st.info("Enter your Gemini API key above to enable AI insights.")
        return

    # ── Step 4: Action buttons ────────────────────────────────────────────────
    col_btn1, col_btn2 = st.columns(2, gap="medium")

    generate_btn = col_btn1.button("✨ Generate", use_container_width=True)
    refresh_btn  = col_btn2.button("🔄 Refresh", use_container_width=True)

    should_call_api = generate_btn or refresh_btn

    if should_call_api:
        st.session_state.pop("ai_insights", None)   # Force fresh response
        placeholder = st.empty()

        # Show skeleton loader while waiting
        with placeholder.container():
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown('<div class="skeleton"></div>' * 6, unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        # Single API call — skeleton replaced once result is ready
        result = get_ai_insights(df, api_key, sample_rows=20)
        placeholder.empty()

        if result["success"]:
            st.session_state["ai_insights"] = result["insights"]
        else:
            st.error(result["error"])

    # ── Step 5: Display insights ──────────────────────────────────────────────        

    if "ai_insights" in st.session_state:
        st.markdown(
            f"""
            <div class="glass-card">
            {st.session_state["ai_insights"].replace(chr(10), "<br>")}
            </div>
            """,
            unsafe_allow_html=True,
        )

    elif not should_call_api:
        st.info("Click **✨ Generate Insights** to run AI analysis on your dataset.")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:

    # ── Header ─────────────────────────────────────────────────────────────────
    st.markdown("# 📊 Smart Data Analyzer")
    st.markdown(
        "Upload a CSV, explore your data, visualize trends, and unlock AI-powered insights — all in one place.",
    )
    st.markdown("---")

    # ── File Upload ────────────────────────────────────────────────────────────
    if "df" not in st.session_state:
        uploaded = st.file_uploader(
            "Drop your CSV file here",
            type     = ["csv"],
            help     = "Supports standard comma-separated CSV files.",
        )

        if uploaded is not None:
            progress = st.progress(0)

            for i in range(100):
                progress.progress(i + 1)
                time.sleep(0.01)
            df = load_csv(uploaded.read(), uploaded.name)
            progress.empty()
            st.session_state["df"]        = df
            st.session_state["file_name"] = uploaded.name
            st.rerun()            # Trigger full re-render with data available

        else:
            # Landing state – no file yet
            st.markdown(
                """
                <div style="text-align:center; padding: 60px 20px; color: #4a5568;">
                    <div style="font-size: 4rem;">📂</div>
                    <p style="font-size: 1.1rem; margin-top: 12px;">
                        No file uploaded yet.<br>Use the uploader above to get started.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            return

    # ── Data is loaded – pull from session ────────────────────────────────────
    df        = st.session_state["df"]
    file_name = st.session_state.get("file_name", "dataset.csv")

    # ── Sidebar ────────────────────────────────────────────────────────────────
    controls = render_sidebar(df)

    # ── Top Metrics Bar ────────────────────────────────────────────────────────
    numeric_cols = get_numeric_cols(df)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("📄 File",     file_name[:28] + ("…" if len(file_name) > 28 else ""))
    m2.metric("🔢 Rows",     f"{df.shape[0]:,}")
    m3.metric("📐 Columns",  df.shape[1])
    m4.metric("🔢 Numeric",  len(numeric_cols))

    st.markdown("---")

    # ── Main Content: Two-column layout ───────────────────────────────────────
    left_col, right_col = st.columns([3, 2], gap="large")

    with left_col:
        render_data_preview(df)
        filtered_df = render_filtered_data(df, controls["filter_col"], controls["filter_val"])
        render_chart(filtered_df, controls["viz_col"], controls["chart_type"])

    with right_col:
        render_heatmap(df)
        st.markdown("")           # breathing room
        render_ai_insights(df)


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    main()