"""
ai_utils.py
-----------
Handles all AI-related logic for the Smart Data Analyzer.
Communicates with the Google Gemini API to generate data insights.

Token-budget strategy (free tier safe):
  - Send only 5 sample rows (not 20) to stay well under TPM limits.
  - Send only numeric column stats instead of raw rows for wide datasets.
  - Keep prompt under ~500 tokens total.
"""

from google import genai


# ── Constants ──────────────────────────────────────────────────────────────────
GEMINI_MODEL  = "gemini-3.1-flash-lite-preview"   # Correct API string (requires -preview suffix)
SAMPLE_ROWS   = 5     # Reduced from 20 — keeps prompt small for free tier
MAX_COLS_FULL = 10    # If dataset has >10 cols, send stats summary instead of raw rows


# ── Prompt Builder ─────────────────────────────────────────────────────────────
def _build_prompt(df) -> str:
    """
    Builds a compact, token-efficient prompt.
    For wide datasets (>MAX_COLS_FULL columns), sends describe() stats
    instead of raw rows to avoid hitting TPM limits on the free tier.

    Args:
        df: Full pandas DataFrame.

    Returns:
        A compact prompt string ready to send to Gemini.
    """
    rows, cols   = df.shape
    columns_str  = ", ".join(df.columns.tolist())
    numeric_cols = df.select_dtypes(include="number").columns.tolist()

    # ── Choose data representation based on width ──────────────────────────────
    if cols > MAX_COLS_FULL:
        # Wide dataset — use describe() stats to save tokens
        stats_str   = df[numeric_cols].describe().round(2).to_string() if numeric_cols else "No numeric columns."
        data_section = f"Descriptive statistics (numeric columns):\n{stats_str}"
    else:
        # Narrow dataset — send a small sample of raw rows
        sample_str  = df.head(SAMPLE_ROWS).to_string(index=False)
        data_section = f"Sample rows ({SAMPLE_ROWS} of {rows}):\n{sample_str}"

    return f"""You are a concise data analyst. Dataset info:
- Rows: {rows} | Columns: {cols}
- Column names: {columns_str}

{data_section}

Provide a SHORT structured analysis:

## Key Insights
3 bullet points about distributions, ranges, or dominant values.

## Patterns & Trends
2 bullet points on visible patterns or correlations.

## Suggestions
2 bullet points on next analysis steps or cleaning actions.

## Data Quality Notes
1-2 bullet points on potential quality issues.

Be concise. Use bullet points only."""


# ── Core Gemini Function ────────────────────────────────────────────────────────
def get_ai_summary(data_sample: str, api_key: str) -> str:
    """
    Sends a prompt string to the Gemini API and returns AI-generated insights.

    Args:
        data_sample : Pre-built prompt string.
        api_key     : Gemini API key (read from st.secrets in app.py).

    Returns:
        AI-generated insights as plain text, or a user-friendly error string.
    """
    try:
        client   = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model    = GEMINI_MODEL,
            contents = data_sample,
        )
        return response.text

    except Exception as e:
        error_msg = str(e).lower()
        # Log full error to help with debugging
        print(f"[ai_utils] Gemini API error: {e}")

        if "api_key" in error_msg or "401" in error_msg or "invalid" in error_msg:
            return "⚠️ AI service error: Invalid API key. Please check your GEMINI_API_KEY."
        elif "429" in error_msg or "quota" in error_msg or "resource_exhausted" in error_msg:
            return "⚠️ AI service error: Free tier quota exceeded. Wait 1 minute and try again."
        elif "not found" in error_msg or "404" in error_msg:
            return "⚠️ AI service error: Model not found. The model name may be incorrect."
        elif "timeout" in error_msg:
            return "⚠️ AI service error: Request timed out. Please try again."
        elif "connect" in error_msg or "network" in error_msg:
            return "⚠️ AI service error: Connection failed. Check your internet connection."
        else:
            return f"⚠️ AI service error: {str(e)}"


# ── Backward-Compatible Wrapper ─────────────────────────────────────────────────
def get_ai_insights(df, api_key: str, sample_rows: int = 5) -> dict:
    """
    Wrapper that preserves the dict-based interface used by app.py.
    Builds a token-efficient prompt from the DataFrame and calls Gemini.

    Args:
        df         : pandas DataFrame to analyse.
        api_key    : Gemini API key.
        sample_rows: Unused (kept for signature compatibility — prompt
                     size is now controlled internally by _build_prompt).

    Returns:
        dict with keys:
            "success" (bool)  - whether the call succeeded.
            "insights" (str)  - the model's response text (on success).
            "error"   (str)   - error message string (on failure).
    """
    if df is None or df.empty:
        return {"success": False, "error": "DataFrame is empty or None."}

    # Build compact, free-tier-safe prompt
    prompt = _build_prompt(df)

    # Call Gemini and interpret the result
    result = get_ai_summary(data_sample=prompt, api_key=api_key)

    if result.startswith("⚠️ AI service error"):
        return {"success": False, "error": result}

    return {"success": True, "insights": result}