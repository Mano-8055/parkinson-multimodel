"""
components.py
-------------
Reusable UI components for the NeuroDetect AI clinical dashboard.

Design system: light clinical theme with CSS custom properties.
Icons: inline SVG (Lucide-derived strokes, 20×20 viewBox).
No emojis. All foreground/background combinations target WCAG AA.
"""

from __future__ import annotations
import streamlit as st


# ══════════════════════════════════════════════════════════════════════════════
# INLINE SVG ICON LIBRARY
# Each icon is a self-contained <svg> string, 20×20, currentColor stroke.
# Usage: ICONS["brain"]  →  '<svg …>…</svg>'
# ══════════════════════════════════════════════════════════════════════════════

def _svg(paths: str, size: int = 20, extra_attrs: str = "") -> str:
    """Wrap path data in a standardised SVG shell."""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
        f'aria-hidden="true" {extra_attrs}>{paths}</svg>'
    )


ICONS: dict[str, str] = {
    # ── Navigation ─────────────────────────────────────────────────────────
    "file_text": _svg(
        '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>'
        '<polyline points="14 2 14 8 20 8"/>'
        '<line x1="16" y1="13" x2="8" y2="13"/>'
        '<line x1="16" y1="17" x2="8" y2="17"/>'
        '<polyline points="10 9 9 9 8 9"/>'
    ),
    "info": _svg(
        '<circle cx="12" cy="12" r="10"/>'
        '<line x1="12" y1="16" x2="12" y2="12"/>'
        '<line x1="12" y1="8"  x2="12.01" y2="8"/>'
    ),
    "logout": _svg(
        '<path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4"/>'
        '<polyline points="16 17 21 12 16 7"/>'
        '<line x1="21" y1="12" x2="9" y2="12"/>'
    ),
    # ── Modalities ─────────────────────────────────────────────────────────
    "brain": _svg(
        '<path d="M9.5 2A2.5 2.5 0 0 1 12 4.5v15a2.5 2.5 0 0 1-4.96.44A2.5 2.5 0 0 1 4.5 17v-.5A2.5 2.5 0 0 1 2 14v-4a2.5 2.5 0 0 1 2.5-2.5A2.5 2.5 0 0 1 7 5a2.5 2.5 0 0 1 2.5-3z"/>'
        '<path d="M14.5 2A2.5 2.5 0 0 0 12 4.5v15a2.5 2.5 0 0 0 4.96.44A2.5 2.5 0 0 0 19.5 17v-.5A2.5 2.5 0 0 0 22 14v-4a2.5 2.5 0 0 0-2.5-2.5A2.5 2.5 0 0 0 17 5a2.5 2.5 0 0 0-2.5-3z"/>'
    ),
    "pen_line": _svg(
        '<path d="M12 20h9"/>'
        '<path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z"/>'
    ),
    "footprints": _svg(
        '<path d="M4 16v-2.38C4 11.5 2.97 10.43 3 8c.03-2.72 1.49-6 4.5-6C9.37 2 10 3.8 10 5.5c0 3.11-2 5.66-2 8.68V16a2 2 0 1 1-4 0z"/>'
        '<path d="M20 20v-2.38c0-2.12 1.03-3.19 1-5.62-.03-2.72-1.49-6-4.5-6C14.63 6 14 7.8 14 9.5c0 3.11 2 5.66 2 8.68V20a2 2 0 1 0 4 0z"/>'
        '<path d="M16 17h4"/><path d="M4 13h4"/>'
    ),
    "git_merge": _svg(
        '<circle cx="18" cy="18" r="3"/>'
        '<circle cx="6"  cy="6"  r="3"/>'
        '<path d="M6 21V9a9 9 0 0 0 9 9"/>'
    ),
    "target": _svg(
        '<circle cx="12" cy="12" r="10"/>'
        '<circle cx="12" cy="12" r="6"/>'
        '<circle cx="12" cy="12" r="2"/>'
    ),
    # ── Actions ─────────────────────────────────────────────────────────────
    "download": _svg(
        '<polyline points="8 17 12 21 16 17"/>'
        '<line x1="12" y1="12" x2="12" y2="21"/>'
        '<path d="M20.88 18.09A5 5 0 0 0 18 9h-1.26A8 8 0 1 0 3 16.29"/>'
    ),
    "rotate_ccw": _svg(
        '<polyline points="1 4 1 10 7 10"/>'
        '<path d="M3.51 15a9 9 0 1 0 .49-3.61"/>'
    ),
    # ── Status ─────────────────────────────────────────────────────────────
    "shield_check": _svg(
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
        '<polyline points="9 12 11 14 15 10"/>'
    ),
    "circle_check": _svg(
        '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/>'
        '<polyline points="22 4 12 14.01 9 11.01"/>'
    ),
    "triangle_alert": _svg(
        '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>'
        '<line x1="12" y1="9"  x2="12" y2="13"/>'
        '<line x1="12" y1="17" x2="12.01" y2="17"/>'
    ),
    "circle_x": _svg(
        '<circle cx="12" cy="12" r="10"/>'
        '<line x1="15" y1="9"  x2="9"  y2="15"/>'
        '<line x1="9"  y1="9"  x2="15" y2="15"/>'
    ),
    # ── Misc ────────────────────────────────────────────────────────────────
    "image_icon": _svg(
        '<rect x="3" y="3" width="18" height="18" rx="2"/>'
        '<circle cx="8.5" cy="8.5" r="1.5"/>'
        '<polyline points="21 15 16 10 5 21"/>'
    ),
    "activity": _svg(
        '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>'
    ),
    "layers": _svg(
        '<polygon points="12 2 2 7 12 12 22 7 12 2"/>'
        '<polyline points="2 17 12 22 22 17"/>'
        '<polyline points="2 12 12 17 22 12"/>'
    ),
    "stethoscope": _svg(
        '<path d="M4.8 2.3A.3.3 0 1 0 5 2H4a2 2 0 0 0-2 2v5a6 6 0 0 0 6 6 6 6 0 0 0 6-6V4a2 2 0 0 0-2-2h-1a.2.2 0 1 0 .3.3"/>'
        '<path d="M8 15v1a6 6 0 0 0 6 6v0a6 6 0 0 0 6-6v-4"/>'
        '<circle cx="20" cy="10" r="2"/>'
    ),
}


def icon(name: str, size: int = 16, color: str = "currentColor",
         cls: str = "", style: str = "") -> str:
    """
    Return an inline SVG string with explicit colour and size.
    Replaces currentColor with the given color value.
    """
    raw = ICONS.get(name, ICONS["info"])
    # Apply size and color overrides
    sized = raw.replace(f'width="20"', f'width="{size}"')
    sized = sized.replace(f'height="20"', f'height="{size}"')
    if color != "currentColor":
        sized = sized.replace('stroke="currentColor"', f'stroke="{color}"')
    if cls:
        sized = sized.replace("<svg ", f'<svg class="{cls}" ')
    if style:
        sized = sized.replace("<svg ", f'<svg style="{style}" ')
    return sized


# ══════════════════════════════════════════════════════════════════════════════
# GLOBAL CSS  — design tokens + component styles
# ══════════════════════════════════════════════════════════════════════════════

def inject_global_css() -> None:
    """Inject the full clinical dashboard CSS once per page load."""
    st.markdown(
        """
<style>
/* ── Design tokens ────────────────────────────────────────────────────────── */
:root {
  /* Brand */
  --c-navy:          #172554;
  --c-blue:          #2563EB;
  --c-blue-hover:    #1D4ED8;
  --c-teal:          #0F766E;
  /* Backgrounds */
  --c-bg:            #F5F7FB;
  --c-surface:       #FFFFFF;
  /* Text */
  --c-text:          #172033;
  --c-text-secondary:#52627A;
  /* Borders */
  --c-border:        #DCE3ED;
  /* Semantic — success */
  --c-success-bg:    #ECFDF3;
  --c-success-text:  #166534;
  --c-success-border:#86EFAC;
  /* Semantic — warning */
  --c-warn-bg:       #FFF7ED;
  --c-warn-text:     #9A3412;
  --c-warn-border:   #FDBA74;
  /* Semantic — error */
  --c-error-bg:      #FEF2F2;
  --c-error-text:    #991B1B;
  --c-error-border:  #FECACA;
  /* Semantic — info */
  --c-info-bg:       #EFF6FF;
  --c-info-text:     #1D4ED8;
  --c-info-border:   #BFDBFE;
  /* Geometry */
  --radius-sm:       6px;
  --radius:          10px;
  --radius-lg:       14px;
  --shadow-sm:       0 1px 2px rgba(0,0,0,.05), 0 1px 3px rgba(0,0,0,.06);
  --shadow-md:       0 4px 10px rgba(0,0,0,.08);
  /* Type scale */
  --font-stack:      'Inter', -apple-system, BlinkMacSystemFont,
                     'Segoe UI', system-ui, sans-serif;
  --text-xs:         0.72rem;
  --text-sm:         0.813rem;
  --text-base:       0.9rem;
  --text-lg:         1.05rem;
  --text-xl:         1.2rem;
  --text-2xl:        1.5rem;
  --text-3xl:        2rem;
}

/* ── Google Fonts ─────────────────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ── App chrome ───────────────────────────────────────────────────────────── */
.stApp { background: var(--c-bg); }

/* Scoped font — avoid the [class*='css'] overreach that clobbers
   Streamlit-native widget text in dark mode.
   Exclude spans inside the file-uploader button: in Streamlit 1.63 the
   upload button label renders as a <span style="display:contents"> and
   applying an extra font-family there can misplace the text. */
.stApp, .stApp p, .stApp li, .stApp label,
.stApp span:not([data-testid^="stBaseButton"] span),
[data-testid="stSidebar"] {
  font-family: var(--font-stack) !important;
}

/* ── Sidebar ──────────────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
  background: var(--c-surface) !important;
  border-right: 1px solid var(--c-border);
}
[data-testid="stSidebar"] .stRadio label {
  font-size: var(--text-sm);
  font-weight: 500;
  color: var(--c-navy) !important;
}
/* Active radio selection indicator */
[data-testid="stSidebar"] .stRadio [data-testid="stMarkdownContainer"] {
  color: var(--c-navy);
}

/* ── Page headings ────────────────────────────────────────────────────────── */
.stApp h1 { font-size: 1.875rem; font-weight: 700; color: var(--c-navy); letter-spacing: -.025em; }
.stApp h2 { font-size: 1.5rem;   font-weight: 600; color: var(--c-navy); letter-spacing: -.02em;  }
.stApp h3 { font-size: 1.125rem; font-weight: 600; color: var(--c-navy); letter-spacing: -.01em;  }
.stApp h4 { font-size: 1rem;     font-weight: 600; color: var(--c-navy); }

/* ── Cards ────────────────────────────────────────────────────────────────── */
.cd-card {
  background: var(--c-surface);
  border: 1px solid var(--c-border);
  border-radius: var(--radius);
  padding: 1.25rem 1.5rem;
  box-shadow: var(--shadow-sm);
  margin-bottom: 1rem;
  transition: box-shadow .2s ease;
}
.cd-card:hover { box-shadow: var(--shadow-md); }

/* ── Section divider ──────────────────────────────────────────────────────── */
.cd-divider {
  border: none;
  border-top: 1px solid var(--c-border);
  margin: 1.25rem 0;
}

/* ── Status / alert banners (custom) ─────────────────────────────────────── */
.cd-banner {
  display: flex;
  align-items: flex-start;
  gap: .625rem;
  padding: .75rem 1rem;
  border-radius: var(--radius-sm);
  border: 1px solid;
  font-size: var(--text-sm);
  line-height: 1.55;
  margin-bottom: .75rem;
}
.cd-banner svg { flex-shrink: 0; margin-top: .05rem; }
.cd-banner.info    { background: var(--c-info-bg);    color: var(--c-info-text);    border-color: var(--c-info-border);    }
.cd-banner.success { background: var(--c-success-bg); color: var(--c-success-text); border-color: var(--c-success-border); }
.cd-banner.warning { background: var(--c-warn-bg);    color: var(--c-warn-text);    border-color: var(--c-warn-border);    }
.cd-banner.error   { background: var(--c-error-bg);   color: var(--c-error-text);   border-color: var(--c-error-border);   }

/* ── Disclaimer box ───────────────────────────────────────────────────────── */
.cd-disclaimer {
  display: flex;
  align-items: flex-start;
  gap: .625rem;
  background: var(--c-info-bg);
  border: 1px solid var(--c-info-border);
  border-left: 4px solid var(--c-blue);
  border-radius: var(--radius-sm);
  padding: .875rem 1rem;
  font-size: var(--text-sm);
  color: var(--c-info-text);
  line-height: 1.6;
  margin-top: .75rem;
}
.cd-disclaimer svg { flex-shrink: 0; margin-top: .1rem; }

/* ── Metric cards ─────────────────────────────────────────────────────────── */
.metric-card {
  background: var(--c-surface);
  border: 1px solid var(--c-border);
  border-radius: var(--radius);
  padding: 1.25rem 1.25rem 1rem;
  box-shadow: var(--shadow-sm);
  position: relative;
  overflow: hidden;
  animation: card-enter .35s ease both;
  transition: box-shadow .2s ease, transform .2s ease;
}
.metric-card:hover {
  box-shadow: var(--shadow-md);
  transform: translateY(-1px);
}
/* Top accent stripe */
.metric-card::before {
  content: '';
  position: absolute;
  top: 0; left: 0; right: 0;
  height: 3px;
  border-radius: var(--radius) var(--radius) 0 0;
}
.metric-card.type-image::before      { background: var(--c-blue);  }
.metric-card.type-gait::before       { background: var(--c-teal);  }
.metric-card.type-fusion::before     { background: var(--c-navy);  }
.metric-card.type-confidence::before { background: #7C3AED;        }

.mc-icon  {
  display: flex;
  align-items: center;
  justify-content: center;
  width: 2.25rem;
  height: 2.25rem;
  border-radius: var(--radius-sm);
  margin-bottom: .75rem;
}
.metric-card.type-image      .mc-icon { background: #DBEAFE; color: var(--c-blue);  }
.metric-card.type-gait       .mc-icon { background: #CCFBF1; color: var(--c-teal);  }
.metric-card.type-fusion     .mc-icon { background: #E0E7FF; color: var(--c-navy);  }
.metric-card.type-confidence .mc-icon { background: #EDE9FE; color: #7C3AED;        }

.mc-title {
  font-size: var(--text-xs);
  font-weight: 600;
  letter-spacing: .06em;
  text-transform: uppercase;
  color: var(--c-text-secondary);
  margin-bottom: .2rem;
}
.mc-value {
  font-size: 2.25rem;
  font-weight: 700;
  line-height: 1;
  color: var(--c-navy);
  margin-bottom: .5rem;
}
.mc-value span { font-size: 1rem; font-weight: 400; color: var(--c-text-secondary); }
.mc-label {
  font-size: var(--text-xs);
  color: var(--c-text-secondary);
  line-height: 1.5;
  margin-bottom: .75rem;
}

/* ── Progress bar ─────────────────────────────────────────────────────────── */
.cd-progress-wrap {
  background: var(--c-border);
  border-radius: 9999px;
  height: 6px;
  overflow: hidden;
  margin-bottom: .625rem;
}
.cd-progress-bar {
  height: 100%;
  border-radius: 9999px;
  animation: bar-grow .7s cubic-bezier(.25,.46,.45,.94) both;
  transform-origin: left center;
}

/* ── Status badges ────────────────────────────────────────────────────────── */
.status-badge {
  display: inline-flex;
  align-items: center;
  gap: .3rem;
  padding: .2rem .65rem;
  border-radius: 9999px;
  font-size: var(--text-xs);
  font-weight: 600;
  letter-spacing: .04em;
  text-transform: uppercase;
  border: 1px solid;
}
/* Parkinson's: #FEF2F2 bg, #991B1B text — contrast 5.3:1  ✓ */
.status-badge.parkinson { background: var(--c-error-bg);   color: var(--c-error-text);   border-color: var(--c-error-border);   }
/* Healthy:    #ECFDF3 bg, #166534 text — contrast 5.8:1  ✓ */
.status-badge.healthy   { background: var(--c-success-bg); color: var(--c-success-text); border-color: var(--c-success-border); }
/* Uncertain:  #FFF7ED bg, #9A3412 text — contrast 4.8:1  ✓ */
.status-badge.uncertain { background: var(--c-warn-bg);    color: var(--c-warn-text);    border-color: var(--c-warn-border);    }

/* ── Architecture diagram boxes ───────────────────────────────────────────── */
.arch-box {
  background: var(--c-surface);
  border: 1.5px solid var(--c-border);
  border-radius: var(--radius-sm);
  padding: .6rem 1rem;
  text-align: center;
  font-size: var(--text-sm);
  font-weight: 600;
  color: var(--c-navy);
  display: inline-block;
  min-width: 130px;
  box-shadow: var(--shadow-sm);
  line-height: 1.4;
}
.arch-box small { font-weight: 400; color: var(--c-text-secondary); }
.arch-box.hl-blue { border-color: var(--c-blue); background: var(--c-info-bg);    color: var(--c-blue);  }
.arch-box.hl-teal { border-color: var(--c-teal); background: #F0FDFA;             color: var(--c-teal);  }
.arch-box.hl-fuse { border-color: #7C3AED;       background: #F5F3FF;             color: #5B21B6;        }
.arch-arrow {
  font-size: 1rem;
  color: var(--c-text-secondary);
  padding: 0 .3rem;
  vertical-align: middle;
  font-weight: 500;
}

/* ── File uploader — light-theme override ─────────────────────────────────── */
/*
 * Streamlit 1.63 actual DOM (verified from compiled JS):
 *
 *   [data-testid="stFileUploader"]                ← outer wrapper div
 *     [data-testid="stFileUploaderDropzone"]       ← <section> drop-zone
 *       <input data-testid="stFileUploaderDropzoneInput"> ← hidden file input
 *       <span>                                     ← W: button wrapper span (no testid)
 *         <button data-testid="stBaseButton-secondary">
 *           <span> [material icon] </span>
 *           <span style="display:contents">        ← label span (display:contents)
 *             "Upload"
 *           </span>
 *         </button>
 *       </span>
 *       [data-testid="stFileUploaderDropzoneInstructions"] ← <div>
 *         <div>
 *           <small> "200MB per file · PNG, JPG…" </small>
 *         </div>
 *
 * WHY THE BUTTON WAS BROKEN:
 *   The old selectors used `> section > button` (direct child combinator).
 *   In Streamlit 1.63 the button is NOT a direct child of <section> — it is
 *   wrapped in an extra <span> (rendered by a React Fragment child), so the
 *   `>` combinator never matched.  The button received NO custom styling and
 *   fell back to the dark/broken Streamlit default.
 *
 *   The helper-text selector `section > small` also missed because <small>
 *   lives inside [data-testid="stFileUploaderDropzoneInstructions"] > div.
 *
 * FIX: use descendant selectors scoped to the uploader testid.
 *   Button: [data-testid="stFileUploader"] [data-testid^="stBaseButton"]
 *   Helper: [data-testid="stFileUploaderDropzoneInstructions"] small
 *   No pseudo-elements, no content injection, no span overrides inside the button.
 */

/* 1 ── Outer wrapper */
[data-testid="stFileUploader"] {
  border-radius: var(--radius) !important;
  background: transparent !important;
}

/* 2 ── Drop-zone <section> */
[data-testid="stFileUploaderDropzone"] {
  background: var(--c-surface) !important;
  border: 1.5px dashed var(--c-border) !important;
  border-radius: var(--radius) !important;
  padding: .75rem 1rem !important;
  transition: border-color .18s ease, background .18s ease !important;
  min-height: unset !important;
}
[data-testid="stFileUploaderDropzone"]:hover {
  border-color: var(--c-blue) !important;
  background: var(--c-info-bg) !important;
}

/* 3 ── Upload button — target by testid so the selector survives DOM nesting.
        data-testid="stBaseButton-secondary" is the value Streamlit 1.63 sets.
        The ^= prefix-match catches any secondary variant without hardcoding. */
[data-testid="stFileUploader"] [data-testid^="stBaseButton-secondary"] {
  background: var(--c-blue) !important;
  color: #FFFFFF !important;
  border: none !important;
  border-radius: var(--radius-sm) !important;
  font-size: var(--text-sm) !important;
  font-weight: 600 !important;
  padding: .35rem .9rem !important;
  cursor: pointer !important;
  transition: background .15s ease !important;
  display: inline-flex !important;
  align-items: center !important;
  gap: .3rem !important;
  white-space: nowrap !important;
}
[data-testid="stFileUploader"] [data-testid^="stBaseButton-secondary"]:hover {
  background: var(--c-blue-hover) !important;
}
[data-testid="stFileUploader"] [data-testid^="stBaseButton-secondary"]:focus-visible {
  outline: 2px solid var(--c-blue) !important;
  outline-offset: 2px !important;
}

/* 4 ── Helper text ("200MB per file · PNG, JPG…")
        Scope to the instructions testid so we never accidentally hit
        other <small> elements on the page. */
[data-testid="stFileUploaderDropzoneInstructions"] small {
  color: var(--c-text-secondary) !important;
  font-size: var(--text-xs) !important;
  display: block !important;
  margin-top: .3rem !important;
}

/* 5 ── Uploaded file name chip */
[data-testid="stFileUploaderFileName"] {
  color: var(--c-text) !important;
  font-size: var(--text-xs) !important;
}
[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] {
  background: var(--c-surface) !important;
  border: 1px solid var(--c-border) !important;
  border-radius: var(--radius-sm) !important;
}

/* 6 ── Delete (×) button on the chip — isolated by its own testid */
[data-testid="stFileUploaderDeleteBtn"] button {
  color: var(--c-text-secondary) !important;
  background: transparent !important;
  border: none !important;
  padding: .1rem .3rem !important;
}
[data-testid="stFileUploaderDeleteBtn"] button:hover {
  color: var(--c-error-text) !important;
  background: var(--c-error-bg) !important;
  border-radius: 4px !important;
}

/* ── Buttons ──────────────────────────────────────────────────────────────── */
/* Primary button: #2563EB bg, #FFFFFF text — 4.6:1 ✓ */
.stButton > button[kind="primary"] {
  background: var(--c-blue) !important;
  color: #FFFFFF !important;
  border: none !important;
  border-radius: var(--radius-sm) !important;
  font-weight: 600 !important;
  font-size: var(--text-base) !important;
  padding: .55rem 1.5rem !important;
  transition: background .15s ease, transform .15s ease, box-shadow .15s ease !important;
}
.stButton > button[kind="primary"]:hover {
  background: var(--c-blue-hover) !important;
  transform: translateY(-1px);
  box-shadow: 0 4px 12px rgba(37,99,235,.3) !important;
}
.stButton > button[kind="primary"]:focus-visible {
  outline: 2px solid var(--c-blue) !important;
  outline-offset: 2px !important;
}
.stButton > button[kind="primary"]:active { transform: translateY(0) !important; }

/* Secondary buttons (plain): navy text on white border */
.stButton > button:not([kind="primary"]) {
  background: var(--c-surface) !important;
  color: var(--c-navy) !important;
  border: 1px solid var(--c-border) !important;
  border-radius: var(--radius-sm) !important;
  font-weight: 500 !important;
  font-size: var(--text-sm) !important;
  transition: background .15s ease, border-color .15s ease !important;
}
.stButton > button:not([kind="primary"]):hover {
  background: var(--c-bg) !important;
  border-color: var(--c-blue) !important;
  color: var(--c-blue) !important;
}
.stButton > button:not([kind="primary"]):focus-visible {
  outline: 2px solid var(--c-blue) !important;
  outline-offset: 2px !important;
}

/* Disabled: muted but legible — #52627A text on #F5F7FB bg ~4.7:1 ✓ */
.stButton > button:disabled,
.stButton > button[disabled] {
  background: var(--c-bg) !important;
  color: var(--c-text-secondary) !important;
  border: 1px solid var(--c-border) !important;
  opacity: .65 !important;
  cursor: not-allowed !important;
  transform: none !important;
  box-shadow: none !important;
}

/* ── Download button ──────────────────────────────────────────────────────── */
[data-testid="stDownloadButton"] > button {
  background: var(--c-navy) !important;
  color: #FFFFFF !important;
  border: none !important;
  border-radius: var(--radius-sm) !important;
  font-weight: 600 !important;
  padding: .6rem 1.5rem !important;
  transition: background .15s ease !important;
}
[data-testid="stDownloadButton"] > button:hover {
  background: var(--c-blue) !important;
}

/* ── Tabs ─────────────────────────────────────────────────────────────────── */
[data-baseweb="tab-list"] {
  gap: .15rem;
  border-bottom: 2px solid var(--c-border);
}
[data-baseweb="tab"] {
  font-weight: 500;
  font-size: var(--text-sm);
  color: var(--c-text-secondary) !important;
  padding: .6rem 1rem;
}
[aria-selected="true"][data-baseweb="tab"] {
  color: var(--c-blue) !important;
  border-bottom: 2px solid var(--c-blue);
}

/* ── Expander ─────────────────────────────────────────────────────────────── */
[data-testid="stExpander"] {
  border: 1px solid var(--c-border) !important;
  border-radius: var(--radius) !important;
  background: var(--c-surface) !important;
}

/* ── Streamlit native alert overrides (keep readable) ─────────────────────── */
/* Warning: Streamlit uses yellow — override to our warning palette */
[data-testid="stAlert"][data-baseweb="notification"][kind="warning"],
div[data-testid="stAlert"] > div[role="alert"] {
  border-radius: var(--radius-sm) !important;
}

/* ── Metric widget (st.metric) ────────────────────────────────────────────── */
[data-testid="stMetric"] label { color: var(--c-text-secondary) !important; font-size: var(--text-xs) !important; }
[data-testid="stMetricValue"]  { color: var(--c-navy)           !important; font-size: 1.25rem !important; font-weight: 600 !important; }

/* ── Caption ──────────────────────────────────────────────────────────────── */
.stApp .stCaption, [data-testid="stCaptionContainer"] {
  color: var(--c-text-secondary) !important;
  font-size: var(--text-xs) !important;
}

/* ── Code / inline code ───────────────────────────────────────────────────── */
.stApp code {
  background: var(--c-bg);
  color: var(--c-navy);
  padding: .1em .3em;
  border-radius: 3px;
  font-size: .85em;
}

/* ── Dataframe table ──────────────────────────────────────────────────────── */
[data-testid="stDataFrame"] { border-radius: var(--radius) !important; }

/* ── Responsive ───────────────────────────────────────────────────────────── */
@media (max-width: 768px) {
  .mc-value { font-size: 1.75rem; }
  .cd-card  { padding: 1rem; }
}

/* ── Keyframe animations ──────────────────────────────────────────────────── */
@keyframes card-enter {
  from { opacity: 0; transform: translateY(8px); }
  to   { opacity: 1; transform: translateY(0);   }
}
@keyframes bar-grow {
  from { transform: scaleX(0); }
  to   { transform: scaleX(1); }
}
@media (prefers-reduced-motion: reduce) {
  .metric-card, .cd-progress-bar { animation: none !important; transition: none !important; }
}

/* ── Fusion diagram node ──────────────────────────────────────────────────── */
.fn-node {
  display: inline-flex;
  flex-direction: column;
  align-items: center;
  background: var(--c-surface);
  border: 2px solid;
  border-radius: var(--radius-sm);
  padding: .55rem .9rem;
  min-width: 110px;
  text-align: center;
  box-shadow: var(--shadow-sm);
  vertical-align: middle;
}
.fn-node .fn-label {
  font-size: .65rem;
  font-weight: 600;
  letter-spacing: .06em;
  text-transform: uppercase;
  color: var(--c-text-secondary);
  margin-bottom: .15rem;
}
/* Sub-text gets a legible colour: #52627A on white = 5.9:1 ✓ */
.fn-node .fn-sub {
  font-size: .68rem;
  color: var(--c-text-secondary);
  margin-top: .1rem;
}
.fn-node .fn-val {
  font-size: 1.05rem;
  font-weight: 700;
  margin: .1rem 0;
}
.fn-missing {
  display: inline-flex;
  flex-direction: column;
  align-items: center;
  background: var(--c-bg);
  border: 1.5px dashed var(--c-border);
  border-radius: var(--radius-sm);
  padding: .55rem .9rem;
  min-width: 110px;
  text-align: center;
  vertical-align: middle;
}
.fn-missing .fn-label { font-size: .65rem; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: var(--c-text-secondary); }
.fn-missing .fn-val   { font-size: .8rem;  color: var(--c-border); margin-top: .2rem; }
</style>
""",
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# BANNER HELPERS (replace st.success / st.warning / st.error / st.info)
# ══════════════════════════════════════════════════════════════════════════════

def banner(message: str, kind: str = "info", bold_prefix: str = "") -> None:
    """
    Render a styled banner that always has adequate contrast.
    kind: 'info' | 'success' | 'warning' | 'error'
    """
    _icon_map = {
        "info":    icon("info",           16, "currentColor"),
        "success": icon("circle_check",   16, "currentColor"),
        "warning": icon("triangle_alert", 16, "currentColor"),
        "error":   icon("circle_x",       16, "currentColor"),
    }
    ico = _icon_map.get(kind, _icon_map["info"])
    prefix_html = f"<strong>{bold_prefix}</strong> " if bold_prefix else ""
    st.markdown(
        f'<div class="cd-banner {kind}">{ico}<span>{prefix_html}{message}</span></div>',
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE HEADER
# ══════════════════════════════════════════════════════════════════════════════

def page_header(title: str, subtitle: str = "") -> None:
    sub_html = (
        f"<p style='margin:.25rem 0 0;color:var(--c-text-secondary);"
        f"font-size:var(--text-base);'>{subtitle}</p>"
        if subtitle else ""
    )
    st.markdown(
        f"""
<div class="cd-card" style="margin-bottom:1.25rem;padding:1.375rem 1.75rem;
     border-left:4px solid var(--c-blue);">
  <h2 style="margin:0;color:var(--c-navy);font-size:1.5rem;
             font-weight:700;letter-spacing:-.02em;">{title}</h2>
  {sub_html}
</div>""",
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# DISCLAIMER
# ══════════════════════════════════════════════════════════════════════════════

def render_disclaimer(compact: bool = False) -> None:
    ico = icon("shield_check", 16, "currentColor")
    if compact:
        st.markdown(
            f'<div class="cd-disclaimer">{ico}'
            f'<span><strong>Research tool only.</strong> This system is not validated '
            f'for clinical diagnosis. Outputs should not replace professional medical '
            f'judgment.</span></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="cd-disclaimer">{ico}'
            f'<span><strong>Clinical Decision-Support Disclaimer —</strong> '
            f'This application is a research prototype developed for academic purposes. '
            f'It has not been validated for clinical use and is not a certified medical '
            f'device. Model probability scores are not equivalent to medical risk '
            f'probabilities and should not be interpreted as a diagnosis. All outputs '
            f'must be reviewed by a qualified healthcare professional before informing '
            f'any clinical decision.</span></div>',
            unsafe_allow_html=True,
        )


# ══════════════════════════════════════════════════════════════════════════════
# METRIC CARDS
# ══════════════════════════════════════════════════════════════════════════════

def _progress_color(card_type: str) -> str:
    return {
        "image":      "var(--c-blue)",
        "gait":       "var(--c-teal)",
        "fusion":     "var(--c-navy)",
        "confidence": "#7C3AED",
    }.get(card_type, "var(--c-blue)")


def _status_badge(diagnosis: str) -> str:
    d = diagnosis.strip().lower()
    if "parkinson" in d:
        cls  = "parkinson"
        ico  = icon("circle_x",     12, "currentColor",
                    style="vertical-align:middle;margin-right:.2rem;")
    elif "healthy" in d or "control" in d:
        cls  = "healthy"
        ico  = icon("circle_check", 12, "currentColor",
                    style="vertical-align:middle;margin-right:.2rem;")
    else:
        cls  = "uncertain"
        ico  = icon("triangle_alert", 12, "currentColor",
                    style="vertical-align:middle;margin-right:.2rem;")
    return f'<span class="status-badge {cls}">{ico}{diagnosis}</span>'


def metric_card_probability(
    title:       str,
    probability: float,
    card_type:   str = "image",
    icon_name:   str = "activity",
    description: str = "",
    diagnosis:   str | None = None,
    delay:       str = "0s",
) -> None:
    pct        = probability * 100
    bar_clr    = _progress_color(card_type)
    badge_html = _status_badge(diagnosis) if diagnosis else ""
    ico_html   = icon(icon_name, 18, "currentColor")

    st.markdown(
        f"""
<div class="metric-card type-{card_type}" style="animation-delay:{delay};">
  <div class="mc-icon">{ico_html}</div>
  <div class="mc-title">{title}</div>
  <div class="mc-value">{pct:.1f}<span>%</span></div>
  <div class="cd-progress-wrap">
    <div class="cd-progress-bar"
         style="width:{pct:.1f}%;background:{bar_clr};animation-delay:{delay};">
    </div>
  </div>
  <div class="mc-label">{description}</div>
  {badge_html}
</div>""",
        unsafe_allow_html=True,
    )


def metric_card_confidence(confidence: float, delay: str = "0.3s") -> None:
    metric_card_probability(
        title="Model Confidence",
        probability=confidence,
        card_type="confidence",
        icon_name="target",
        description=(
            "Distance of the probability from the 0.5 decision boundary. "
            "Higher values indicate a more decisive model output. "
            "This is not a calibrated clinical certainty measure."
        ),
        delay=delay,
    )


# ══════════════════════════════════════════════════════════════════════════════
# RESULT SUMMARY
# ══════════════════════════════════════════════════════════════════════════════

def render_result_summary(
    diagnosis:  str,
    p_final:    float,
    confidence: float,
    source:     str,
) -> None:
    is_pk       = "parkinson" in diagnosis.lower()
    bdr_color   = "var(--c-error-text)"   if is_pk else "var(--c-success-text)"
    bg_color    = "var(--c-error-bg)"     if is_pk else "var(--c-success-bg)"
    text_color  = "var(--c-error-text)"   if is_pk else "var(--c-success-text)"
    ico         = (icon("triangle_alert", 22, "currentColor")
                   if is_pk else icon("circle_check", 22, "currentColor"))

    st.markdown(
        f"""
<div class="cd-card" style="border-left:5px solid {bdr_color};
     background:{bg_color};margin-bottom:1.25rem;">
  <div style="display:flex;align-items:center;gap:.75rem;margin-bottom:.5rem;
              color:{text_color};">
    {ico}
    <div>
      <div style="font-size:var(--text-xs);font-weight:600;letter-spacing:.08em;
                  text-transform:uppercase;opacity:.75;">Final Assessment</div>
      <div style="font-size:1.375rem;font-weight:700;">{diagnosis}</div>
    </div>
  </div>
  <div style="display:flex;flex-wrap:wrap;gap:1.25rem;
              font-size:var(--text-sm);color:{text_color};">
    <div><strong>Probability&nbsp;</strong>{p_final*100:.1f}%</div>
    <div><strong>Confidence&nbsp;</strong>{confidence*100:.1f}%</div>
    <div><strong>Source&nbsp;</strong>{source}</div>
  </div>
  <div style="margin-top:.625rem;font-size:var(--text-xs);
              color:{text_color};opacity:.8;">
    Model probability is not equivalent to a clinical diagnosis probability.
    All results require review by a qualified clinician.
  </div>
</div>""",
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR HEADER
# ══════════════════════════════════════════════════════════════════════════════

def render_sidebar_header() -> None:
    brain_ico = icon("brain", 22, "var(--c-blue)",
                     style="display:inline;vertical-align:middle;margin-right:.4rem;")
    st.sidebar.markdown(
        f"""
<div style="padding:.75rem 0 1rem 0;border-bottom:1px solid var(--c-border);
            margin-bottom:1rem;">
  <div style="font-size:1.05rem;font-weight:700;color:var(--c-navy);
              letter-spacing:-.01em;display:flex;align-items:center;gap:.4rem;">
    {brain_ico}NeuroDetect AI
  </div>
  <div style="font-size:var(--text-xs);color:var(--c-text-secondary);
              margin-top:.25rem;padding-left:.1rem;">
    Parkinson's Disease Detection
  </div>
</div>""",
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# INFO CARD
# ══════════════════════════════════════════════════════════════════════════════

def info_card(title: str, body: str, icon_name: str = "info") -> None:
    ico = icon(icon_name, 16, "var(--c-blue)",
               style="display:inline;vertical-align:middle;margin-right:.35rem;")
    st.markdown(
        f"""
<div class="cd-card">
  <div style="font-size:var(--text-xs);font-weight:600;letter-spacing:.07em;
              text-transform:uppercase;color:var(--c-text-secondary);
              margin-bottom:.5rem;display:flex;align-items:center;">
    {ico}{title}
  </div>
  <div style="font-size:var(--text-sm);line-height:1.7;color:var(--c-text);">
    {body}
  </div>
</div>""",
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# ARCHITECTURE DIAGRAM
# ══════════════════════════════════════════════════════════════════════════════

def render_architecture_diagram() -> None:
    pen  = icon("pen_line",   14, "#2563EB")
    foot = icon("footprints", 14, "#0F766E")
    mrg  = icon("git_merge",  14, "#5B21B6")
    tgt  = icon("target",     14, "#172554")
    act  = icon("activity",   14, "#2563EB")
    lyr  = icon("layers",     14, "#0F766E")

    st.markdown(
        f"""
<div class="cd-card" style="overflow-x:auto;">
  <div style="font-size:var(--text-xs);font-weight:600;letter-spacing:.07em;
              text-transform:uppercase;color:var(--c-text-secondary);margin-bottom:1rem;">
    System Architecture
  </div>

  <!-- Row 1 — Handwriting -->
  <div style="display:flex;align-items:center;gap:.4rem;flex-wrap:wrap;margin-bottom:.6rem;">
    <span class="arch-box hl-blue">{pen}&nbsp;Handwriting Input<br>
      <small>Image (PNG / JPG)</small></span>
    <span class="arch-arrow">&#8594;</span>
    <span class="arch-box hl-blue">{act}&nbsp;ConvNeXtBase<br>
      <small>Feature Extraction</small></span>
    <span class="arch-arrow">&#8594;</span>
    <span class="arch-box hl-blue">MHA &times;3<br>
      <small>Transformer Blocks</small></span>
    <span class="arch-arrow">&#8594;</span>
    <span class="arch-box" style="border-color:var(--c-blue);">p&#8336;<sub>img</sub><br>
      <small style="color:var(--c-text-secondary);">Sigmoid</small></span>
  </div>

  <!-- Vertical connector -->
  <div style="margin:.1rem 0 .1rem 19rem;display:inline-flex;
              flex-direction:column;align-items:center;">
    <div style="width:1.5px;height:20px;background:var(--c-border);"></div>
    <div style="font-size:.9rem;color:var(--c-text-secondary);line-height:1;">&#8595;</div>
  </div>

  <!-- Fusion row -->
  <div style="display:flex;align-items:center;gap:.4rem;flex-wrap:wrap;
              margin-bottom:.6rem;margin-left:19.5rem;">
    <span class="arch-arrow">&#8594;</span>
    <span class="arch-box hl-fuse">{mrg}&nbsp;Meta Fusion<br>
      <small>Logistic Regression</small></span>
    <span class="arch-arrow">&#8594;</span>
    <span class="arch-box hl-fuse">{tgt}&nbsp;Final Prediction<br>
      <small>Class + Probability</small></span>
  </div>

  <!-- Row 2 — Gait -->
  <div style="display:flex;align-items:center;gap:.4rem;flex-wrap:wrap;">
    <span class="arch-box hl-teal">{foot}&nbsp;Gait Input<br>
      <small>Text file (VGRF)</small></span>
    <span class="arch-arrow">&#8594;</span>
    <span class="arch-box hl-teal">{lyr}&nbsp;1D CNN<br>
      <small>Temporal Features</small></span>
    <span class="arch-arrow">&#8594;</span>
    <span class="arch-box hl-teal">MHA &times;1<br>
      <small>Transformer Block</small></span>
    <span class="arch-arrow">&#8594;</span>
    <span class="arch-box" style="border-color:var(--c-teal);">p&#8336;<sub>gait</sub><br>
      <small style="color:var(--c-text-secondary);">Sigmoid</small></span>
  </div>
</div>""",
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# LOGIN PAGE
# ══════════════════════════════════════════════════════════════════════════════

def render_login_page():
    brain_ico = icon("brain", 40, "var(--c-blue)")
    st.markdown(
        f"""
<div style="max-width:420px;margin:3rem auto 0 auto;text-align:center;">
  <div style="display:inline-flex;align-items:center;justify-content:center;
              width:4rem;height:4rem;background:var(--c-info-bg);
              border-radius:50%;margin-bottom:1rem;border:1px solid var(--c-info-border);">
    {brain_ico}
  </div>
  <h2 style="margin:.25rem 0 .2rem;color:var(--c-navy);font-size:1.5rem;">
    NeuroDetect AI
  </h2>
  <p style="color:var(--c-text-secondary);font-size:var(--text-sm);margin:0;">
    Parkinson's Disease Detection Platform
  </p>
</div>""",
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown(
            '<div class="cd-card" style="padding:1.75rem;margin-top:1.25rem;">',
            unsafe_allow_html=True,
        )
        st.markdown(
            "<p style='font-size:var(--text-sm);color:var(--c-text-secondary);"
            "margin-bottom:1rem;text-align:center;'>Sign in to access the dashboard</p>",
            unsafe_allow_html=True,
        )
        username = st.text_input("Username", key="login_username",
                                 placeholder="Enter username")
        password = st.text_input("Password", type="password",
                                 key="login_password",
                                 placeholder="Enter password")
        login_clicked = st.button("Sign In", use_container_width=True,
                                  key="login_btn", type="primary")
        st.markdown("</div>", unsafe_allow_html=True)
        render_disclaimer(compact=True)

    return username, password, login_clicked


# ══════════════════════════════════════════════════════════════════════════════
# IMAGE VIEWER
# ══════════════════════════════════════════════════════════════════════════════

def render_image_viewer(uploaded_file, rotation: int = 0, zoom: float = 1.0) -> None:
    """Display handwriting image with metadata. Transformations are display-only."""
    import io as _io
    from PIL import Image as _Image

    uploaded_file.seek(0)
    raw = uploaded_file.read()
    uploaded_file.seek(0)

    img = _Image.open(_io.BytesIO(raw)).convert("RGB")
    w, h = img.size

    if rotation != 0:
        img = img.rotate(-rotation, expand=True)

    file_kb   = len(raw) / 1024
    file_icon = icon("image_icon", 13, "var(--c-text-secondary)",
                     style="vertical-align:middle;margin-right:.25rem;")
    dim_icon  = icon("layers",     13, "var(--c-text-secondary)",
                     style="vertical-align:middle;margin-right:.25rem;")
    kb_icon   = icon("file_text",  13, "var(--c-text-secondary)",
                     style="vertical-align:middle;margin-right:.25rem;")

    st.markdown(
        f"""
<div style="display:flex;flex-wrap:wrap;gap:.875rem;margin-bottom:.75rem;
            font-size:var(--text-xs);color:var(--c-text-secondary);">
  <span>{file_icon}<strong style="color:var(--c-text);">{uploaded_file.name}</strong></span>
  <span>{dim_icon}{w} &times; {h} px</span>
  <span>{kb_icon}{file_kb:.1f} KB &nbsp;·&nbsp; RGB</span>
</div>""",
        unsafe_allow_html=True,
    )

    display_w = min(int(400 * zoom), 900)
    st.image(img, width=display_w,
             caption="Display copy only — original bytes are always used for inference.")
