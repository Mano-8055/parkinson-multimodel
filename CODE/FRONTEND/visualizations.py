"""
visualizations.py
-----------------
Chart and diagram rendering for the NeuroDetect AI dashboard.
Uses Plotly for interactive charts. No inference logic lives here.
"""

from __future__ import annotations

import numpy as np
import streamlit as st

try:
    import plotly.graph_objects as go
    _PLOTLY_OK = True
except ImportError:
    _PLOTLY_OK = False

# ── Design tokens (mirrors CSS custom properties) ─────────────────────────────
_NAVY   = "#172554"
_BLUE   = "#2563EB"
_TEAL   = "#0F766E"
_PURPLE = "#7C3AED"
_TEXT   = "#172033"
_MUTED  = "#52627A"
_BG     = "#F5F7FB"
_BORDER = "#DCE3ED"
_WHITE  = "#FFFFFF"

_FONT   = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"

_LAYOUT_BASE = dict(
    paper_bgcolor=_WHITE,
    plot_bgcolor=_BG,
    font=dict(family=_FONT, color=_TEXT, size=12),
    hoverlabel=dict(bgcolor=_WHITE, bordercolor=_BORDER, font_size=12,
                    font_family=_FONT),
)


# ══════════════════════════════════════════════════════════════════════════════
# GAIT SIGNAL CHART
# ══════════════════════════════════════════════════════════════════════════════

def plot_gait_signal(
    values:      np.ndarray,
    filename:    str = "",
    seq_len:     int = 1024,
    max_display: int = 6000,
) -> None:
    """Interactive line chart of raw gait signal values (display-only, not model input)."""
    if not _PLOTLY_OK:
        st.warning("Plotly is not installed (`pip install plotly`).")
        return
    if values is None or len(values) == 0:
        st.info("No gait data available to plot.")
        return

    n_total      = len(values)
    display_vals = values[:max_display]
    n_display    = len(display_vals)
    truncated    = n_total > max_display
    sample_idx   = np.arange(n_display)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=sample_idx,
        y=display_vals,
        mode="lines",
        name="Gait signal",
        line=dict(color=_BLUE, width=1.2),
        hovertemplate="Sample %{x}<br>Value: %{y:.4f}<extra></extra>",
    ))

    # Model cutoff reference line
    if n_total >= seq_len and seq_len <= n_display:
        fig.add_vline(
            x=seq_len - 1,
            line_dash="dash",
            line_color="#D97706",
            line_width=1.5,
            annotation_text=f"Model input cutoff (sample {seq_len})",
            annotation_position="top right",
            annotation_font_size=11,
            annotation_font_color="#92400E",
        )

    # Padding region
    if n_total < seq_len:
        fig.add_vrect(
            x0=n_total - 1,
            x1=min(seq_len - 1, n_display - 1),
            fillcolor=_BORDER,
            opacity=0.3,
            line_width=0,
            annotation_text="Zero-padding region",
            annotation_position="inside top left",
            annotation_font_size=11,
            annotation_font_color=_MUTED,
        )

    title_txt = f"Gait Signal — {filename}" if filename else "Gait Signal"
    if truncated:
        title_txt += f"  (first {max_display:,} of {n_total:,} values shown)"

    fig.update_layout(
        **_LAYOUT_BASE,
        title=dict(text=title_txt, font=dict(size=13, color=_NAVY, family=_FONT), x=0),
        xaxis=dict(
            title="Sample Index",
            showgrid=True, gridcolor=_BORDER, zeroline=False,
            title_font=dict(size=12, color=_MUTED),
            tickfont=dict(size=11, color=_MUTED),
        ),
        yaxis=dict(
            title="Signal Value (raw)",
            showgrid=True, gridcolor=_BORDER,
            zeroline=True, zerolinecolor=_BORDER, zerolinewidth=1,
            title_font=dict(size=12, color=_MUTED),
            tickfont=dict(size=11, color=_MUTED),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="right", x=1, font=dict(size=11)),
        height=320,
        margin=dict(l=52, r=20, t=44, b=52),
    )

    st.plotly_chart(fig, use_container_width=True)

    # Summary stats
    finite_vals = display_vals[np.isfinite(display_vals)]
    if len(finite_vals) > 0:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total samples", f"{n_total:,}")
        c2.metric("Model uses",    f"{min(n_total, seq_len):,}")
        c3.metric("Min / Max",     f"{finite_vals.min():.3f} / {finite_vals.max():.3f}")
        c4.metric("Std deviation", f"{finite_vals.std():.4f}")


# ══════════════════════════════════════════════════════════════════════════════
# PROBABILITY GAUGE
# ══════════════════════════════════════════════════════════════════════════════

def plot_probability_gauge(
    probability: float,
    title:       str,
    color:       str = _BLUE,
) -> None:
    """Semi-circular gauge for a single probability value."""
    if not _PLOTLY_OK:
        st.markdown(
            f"<div style='font-size:1.5rem;font-weight:700;color:{_NAVY};"
            f"text-align:center;padding:1rem 0;'>{probability*100:.1f}%"
            f"<div style='font-size:.8rem;color:{_MUTED};font-weight:400;"
            f"margin-top:.25rem;'>{title}</div></div>",
            unsafe_allow_html=True,
        )
        return

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability * 100,
        number=dict(
            suffix="%",
            font=dict(size=28, color=_NAVY, family=_FONT),
        ),
        title=dict(text=title, font=dict(size=12, color=_MUTED, family=_FONT)),
        gauge=dict(
            axis=dict(
                range=[0, 100],
                tickwidth=1,
                tickcolor=_BORDER,
                tickfont=dict(size=10, color=_MUTED),
                nticks=6,
            ),
            bar=dict(color=color, thickness=0.28),
            bgcolor=_WHITE,
            borderwidth=1,
            bordercolor=_BORDER,
            steps=[
                dict(range=[0,  50],  color="#ECFDF3"),
                dict(range=[50, 75],  color="#FFF7ED"),
                dict(range=[75, 100], color="#FEF2F2"),
            ],
            threshold=dict(
                line=dict(color="#DC2626", width=2),
                thickness=0.75,
                value=50,
            ),
        ),
    ))
    fig.update_layout(
        paper_bgcolor=_WHITE,
        # Use a fixed height that is tall enough to show gauge + number
        height=260,
        margin=dict(l=16, r=16, t=32, b=8),
        font=dict(family=_FONT),
    )
    st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# MODALITY COMPARISON BAR CHART
# ══════════════════════════════════════════════════════════════════════════════

def plot_modality_comparison(
    p_img:   float | None,
    p_gait:  float | None,
    p_final: float | None,
) -> None:
    """Horizontal bar chart comparing available modality probabilities."""
    if not _PLOTLY_OK:
        _bar_fallback(p_img, p_gait, p_final)
        return

    labels, values, bar_colors = [], [], []
    if p_img is not None:
        labels.append("Handwriting Model")
        values.append(round(p_img * 100, 2))
        bar_colors.append(_BLUE)
    if p_gait is not None:
        labels.append("Gait Model")
        values.append(round(p_gait * 100, 2))
        bar_colors.append(_TEAL)
    if p_final is not None and (p_img is not None or p_gait is not None):
        labels.append("Final Fusion")
        values.append(round(p_final * 100, 2))
        bar_colors.append(_PURPLE)

    if not labels:
        # Empty state — do NOT leave a blank gap
        st.markdown(
            _empty_state(
                "No results yet",
                "Run an assessment on the New Assessment page to see "
                "probability comparisons here.",
                "bar_chart",
            ),
            unsafe_allow_html=True,
        )
        return

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        marker=dict(color=bar_colors, line=dict(width=0)),
        text=[f"  {v:.1f}%" for v in values],
        textposition="outside",
        textfont=dict(size=13, color=_NAVY, family=_FONT),
        hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
        width=0.45,
    ))

    # Decision threshold line
    fig.add_vline(
        x=50,
        line_dash="dash",
        line_color=_MUTED,
        line_width=1.5,
        annotation_text="50% threshold",
        annotation_position="top",
        annotation_font_size=11,
        annotation_font_color=_MUTED,
    )

    n = len(labels)
    fig.update_layout(
        **_LAYOUT_BASE,
        title=dict(
            text="Probability Comparison by Modality",
            font=dict(size=13, color=_NAVY, family=_FONT), x=0,
        ),
        xaxis=dict(
            range=[0, 120],
            title="Parkinson's Probability (%)",
            showgrid=True, gridcolor=_BORDER,
            title_font=dict(size=12, color=_MUTED),
            tickfont=dict(size=11, color=_MUTED),
        ),
        yaxis=dict(
            showgrid=False,
            tickfont=dict(size=12, color=_TEXT),
        ),
        height=max(200, 76 * n + 80),
        margin=dict(l=16, r=20, t=44, b=52),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)


def _bar_fallback(p_img, p_gait, p_final):
    from components import banner
    banner("Install Plotly to view charts: pip install plotly", "info")


# ══════════════════════════════════════════════════════════════════════════════
# FUSION FLOW DIAGRAM
# ══════════════════════════════════════════════════════════════════════════════

def render_fusion_diagram(
    p_img:   float | None,
    p_gait:  float | None,
    p_final: float | None,
    source:  str,
) -> None:
    """HTML flow diagram showing actual inference probabilities."""
    _render_fusion_html(p_img, p_gait, p_final, source)


def _render_fusion_html(
    p_img:   float | None,
    p_gait:  float | None,
    p_final: float | None,
    source:  str,
) -> None:
    def _pct(p):
        return f"{p * 100:.1f}%" if p is not None else "—"

    hw_avail   = p_img  is not None
    gait_avail = p_gait is not None
    fuse_avail = hw_avail and gait_avail

    hw_c   = _BLUE   if hw_avail   else _BORDER
    gait_c = _TEAL   if gait_avail else _BORDER
    fuse_c = _PURPLE if fuse_avail else _BORDER
    out_c  = _NAVY   if p_final is not None else _BORDER

    # Sub-text colour: #52627A on white = 5.9:1 ✓
    sub_c  = _MUTED

    if p_final is not None:
        diag_text  = "Parkinson's" if p_final >= 0.5 else "Healthy"
        diag_color = "#991B1B"    if p_final >= 0.5 else "#166534"
    else:
        diag_text  = "—"
        diag_color = _MUTED

    def _node(label, value, color, sub="", val_color=""):
        vc = val_color or color
        return (
            f'<div class="fn-node" style="border-color:{color};">'
            f'<span class="fn-label">{label}</span>'
            f'<span class="fn-val" style="color:{vc};">{value}</span>'
            + (f'<span class="fn-sub">{sub}</span>' if sub else '')
            + '</div>'
        )

    def _missing(label):
        return (
            f'<div class="fn-missing">'
            f'<span class="fn-label">{label}</span>'
            f'<span class="fn-val">Not provided</span>'
            f'</div>'
        )

    def _arrow(color=_BORDER):
        return (
            f'<span style="font-size:1.2rem;color:{color};'
            f'padding:0 .35rem;vertical-align:middle;font-weight:600;">&#8594;</span>'
        )

    hw_node   = (_node("Handwriting Input", "Provided",       hw_c,   "PNG / JPEG")
                 if hw_avail else _missing("Handwriting Input"))
    hw_model  = (_node("Image Model",       _pct(p_img),      hw_c,   "ConvNeXtBase + MHA")
                 if hw_avail else _missing("Image Model"))
    gait_node = (_node("Gait Input",        "Provided",       gait_c, ".txt VGRF")
                 if gait_avail else _missing("Gait Input"))
    gait_mdl  = (_node("Gait Model",        _pct(p_gait),     gait_c, "1D CNN + MHA")
                 if gait_avail else _missing("Gait Model"))
    fuse_val  = _pct(p_final) if fuse_avail else ("—" if not fuse_avail else _pct(p_final))
    fuse_node = _node("Meta Fusion",  fuse_val, fuse_c, "Logistic Regression")
    out_node  = (
        f'<div class="fn-node" style="border-color:{out_c};">'
        f'<span class="fn-label">Final Output</span>'
        f'<span class="fn-val" style="color:{diag_color};font-size:1.1rem;">{diag_text}</span>'
        f'<span class="fn-sub">{_pct(p_final)}</span>'
        f'</div>'
    )

    single_note = ""
    if not fuse_avail and p_final is not None:
        single_note = (
            "<div style='margin-top:.5rem;font-size:var(--text-xs);"
            "color:var(--c-text-secondary);'>"
            "Single-modality assessment — meta-fusion bypassed.</div>"
        )

    html = f"""
<div style="overflow-x:auto;padding:.5rem 0;">
  <div style="display:flex;align-items:center;flex-wrap:wrap;
              gap:.2rem;margin-bottom:.6rem;">
    {hw_node}{_arrow(hw_c)}{hw_model}{_arrow(fuse_c)}
    {fuse_node}{_arrow(out_c)}{out_node}
  </div>
  <div style="display:flex;align-items:center;flex-wrap:wrap;gap:.2rem;">
    {gait_node}{_arrow(gait_c)}{gait_mdl}
    <span style="min-width:110px;display:inline-block;"></span>
  </div>
  <div style="margin-top:.5rem;font-size:var(--text-xs);
              color:var(--c-text-secondary);">
    <strong>Assessment type:</strong> {source}
    {"&nbsp;&middot;&nbsp;Both modalities combined via meta-classifier." if fuse_avail else ""}
  </div>
  {single_note}
</div>"""
    st.markdown(html, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# EMPTY STATE HELPER
# ══════════════════════════════════════════════════════════════════════════════

def _empty_state(heading: str, body: str, icon_name: str = "info") -> str:
    """Return an HTML empty-state card string."""
    # Import icon function from components without circular import
    try:
        from components import icon as _icon
        ico = _icon(icon_name, 28, _BORDER)
    except Exception:
        ico = ""
    return (
        f'<div style="text-align:center;padding:2rem 1rem;background:var(--c-surface);'
        f'border:1px solid var(--c-border);border-radius:var(--radius);'
        f'margin-bottom:1rem;">'
        f'{ico}'
        f'<div style="font-size:.9rem;font-weight:600;color:var(--c-text);'
        f'margin-top:.75rem;">{heading}</div>'
        f'<div style="font-size:var(--text-sm);color:var(--c-text-secondary);'
        f'margin-top:.35rem;max-width:360px;margin-left:auto;margin-right:auto;">'
        f'{body}</div></div>'
    )


def empty_state(heading: str, body: str, icon_name: str = "info") -> None:
    """Render an empty-state card via st.markdown."""
    st.markdown(_empty_state(heading, body, icon_name), unsafe_allow_html=True)
