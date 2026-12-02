"""Shared SafeVision Design System tokens, Stitch mascot SVG & QSS (EPIC 2 / US 2.1+)."""

from __future__ import annotations

import sys


def ui_font_family() -> str:
    if sys.platform == "darwin":
        return "Helvetica Neue"
    if sys.platform == "win32":
        return "Segoe UI"
    return "DejaVu Sans"


# Exact SafeVision friendly shield mascot SVG from Stitch screen 0012bd8e.
SHIELD_MASCOT_SVG: bytes = b"""
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 84" width="96" height="84">
  <defs>
    <linearGradient id="badgeBg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#f0f3ff"/>
      <stop offset="100%" stop-color="#c3fce4"/>
    </linearGradient>
  </defs>
  <rect x="12" y="6" width="72" height="72" rx="22" fill="url(#badgeBg)"
        stroke="#6cf8bb" stroke-opacity="0.45" stroke-width="1.2"/>
  <g transform="translate(23, 17) scale(1.04)">
    <path d="M24 4C13.5 4 8 8.5 8 18.5C8 30 16 39.5 24 44C32 39.5 40 30 40 18.5C40 8.5 34.5 4 24 4Z"
          fill="#006c49" fill-opacity="0.12"/>
    <path d="M24 6.5C15 6.5 10.5 10.5 10.5 19.5C10.5 29.5 17.5 37.8 24 41.7C30.5 37.8 37.5 29.5 37.5 19.5C37.5 10.5 33 6.5 24 6.5Z"
          fill="none" stroke="#006c49" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
    <circle cx="19" cy="20" r="2" fill="#006c49"/>
    <circle cx="29" cy="20" r="2" fill="#006c49"/>
    <ellipse cx="15.5" cy="23.5" rx="2.2" ry="1.3" fill="#ffb690" fill-opacity="0.7"/>
    <ellipse cx="32.5" cy="23.5" rx="2.2" ry="1.3" fill="#ffb690" fill-opacity="0.7"/>
    <path d="M18.5 25C20.5 28 23.5 28.5 24 28.5C24.5 28.5 27.5 28 29.5 25"
          fill="none" stroke="#006c49" stroke-width="2.5" stroke-linecap="round"/>
  </g>
  <path d="M86 6 Q86 12 92 12 Q86 12 86 18 Q86 12 80 12 Q86 12 86 6 Z" fill="#93ccff"/>
  <circle cx="8" cy="68" r="4" fill="#4edea3" fill-opacity="0.85"/>
</svg>
""".strip()


def build_modal_qss() -> str:
    """Centralized SafeVision QSS stylesheet reusable across US 2.1–2.4 & US 4.1."""
    font = ui_font_family()
    return f"""
    QWidget {{
        font-family: '{font}';
    }}
    QFrame#calmingCard {{
        background-color: rgba(255, 255, 255, 248);
        border-radius: 34px;
        border: 1.5px solid rgba(216, 227, 251, 230);
    }}
    QLabel#modalTitle {{
        color: #111c2d;
        font-size: 25px;
        font-weight: 700;
    }}
    QLabel#modalSubtitle {{
        color: #3f4850;
        font-size: 14px;
    }}
    QLabel#categoryPill {{
        background-color: #e7eeff;
        color: #006194;
        border: 1px solid #cce5ff;
        border-radius: 13px;
        padding: 5px 16px;
        font-size: 12px;
        font-weight: 600;
    }}
    QLabel#repeatNotice {{
        background-color: #fff7ed;
        color: #9a3412;
        border: 1.5px solid #fed7aa;
        border-radius: 14px;
        padding: 10px 14px;
        font-size: 12.5px;
        font-weight: 600;
    }}
    QFrame#breathingBox {{
        background-color: #f0f3ff;
        border-radius: 24px;
        border: 1px solid #e1e9ff;
    }}
    QLabel#timerHint {{
        color: #3f4850;
        font-size: 12px;
        font-weight: 600;
    }}
    QLabel#timerValue {{
        color: #111c2d;
        font-size: 12px;
        font-weight: 700;
    }}
    QProgressBar#calmProgress {{
        background-color: #d8e3fb;
        border: none;
        border-radius: 5px;
        max-height: 10px;
        min-height: 10px;
    }}
    QProgressBar#calmProgress::chunk {{
        border-radius: 5px;
        background: qlineargradient(
            x1:0, y1:0, x2:1, y2:0,
            stop:0 #006c49, stop:1 #007bb9
        );
    }}
    QPushButton#primaryQuitBtn {{
        background-color: #006c49;
        color: #ffffff;
        border: none;
        border-radius: 16px;
        padding: 12px 18px;
        font-size: 15px;
        font-weight: 700;
    }}
    QPushButton#primaryQuitBtn:hover {{ background-color: #005236; }}
    QPushButton#primaryQuitBtn:pressed {{ background-color: #003e28; }}
    QPushButton#parentUnlockBtn {{
        background-color: #006194;
        color: #ffffff;
        border: none;
        border-radius: 16px;
        padding: 12px 22px;
        font-size: 15px;
        font-weight: 700;
    }}
    QPushButton#parentUnlockBtn:hover {{ background-color: #004b73; }}
    QPushButton#parentUnlockBtn:pressed {{ background-color: #003654; }}
    QPushButton#graceBtn {{
        background-color: #e7eeff;
        color: #004b73;
        border: 1.5px solid #93ccff;
        border-radius: 16px;
        padding: 12px 18px;
        font-size: 15px;
        font-weight: 700;
    }}
    QPushButton#graceBtn:hover {{ background-color: #d8e3fb; }}
    QPushButton#graceBtn:pressed {{ background-color: #cce5ff; }}
    QPushButton#graceBtn:disabled {{
        background-color: #eef2f6;
        color: #8b95a5;
        border: 1.5px solid #d5dde7;
    }}
    QPushButton#parentPinBtn {{
        background-color: transparent;
        color: #3f4850;
        border: none;
        border-radius: 12px;
        padding: 8px 16px;
        font-size: 13px;
        font-weight: 600;
    }}
    QPushButton#parentPinBtn:hover {{
        background-color: #f0f3ff;
        color: #006194;
    }}
    QPushButton#backBtn {{
        background-color: #006194;
        color: #ffffff;
        border: none;
        border-radius: 14px;
        padding: 10px 24px;
        font-size: 14px;
        font-weight: 700;
    }}
    QPushButton#backBtn:hover {{ background-color: #007bb9; }}
    QLabel#watermark {{
        color: #707881;
        font-size: 11px;
        font-weight: 600;
        padding-top: 6px;
    }}
    QLabel#graceBadgeLabel {{
        background-color: rgba(255, 255, 255, 242);
        color: #006c49;
        border: 1.5px solid #6cf8bb;
        border-radius: 18px;
        padding: 8px 16px;
        font-size: 13px;
        font-weight: 700;
    }}
    QLabel#pinDots {{
        background-color: #f0f3ff;
        color: #111c2d;
        border: 1.5px solid #d8e3fb;
        border-radius: 16px;
        padding: 10px 20px;
        font-size: 24px;
        font-weight: 700;
        letter-spacing: 8px;
    }}
    QLabel#pinFeedback {{
        color: #9a3412;
        background-color: #fff7ed;
        border: 1px solid #fed7aa;
        border-radius: 12px;
        padding: 6px 12px;
        font-size: 12px;
        font-weight: 600;
    }}
    QPushButton#pinKeyBtn {{
        background-color: #f0f3ff;
        color: #111c2d;
        border: 1.5px solid #d8e3fb;
        border-radius: 16px;
        font-size: 19px;
        font-weight: 700;
    }}
    QPushButton#pinKeyBtn:hover {{ background-color: #dee8ff; }}
    QPushButton#pinKeyBtn:pressed {{ background-color: #cce5ff; }}
    QPushButton#pinKeyBtn:disabled {{
        background-color: #eef2f6;
        color: #9aa4b2;
        border-color: #dce3ec;
    }}
    QPushButton#pinConfirmBtn {{
        background-color: #006c49;
        color: #ffffff;
        border: none;
        border-radius: 16px;
        font-size: 18px;
        font-weight: 700;
    }}
    QPushButton#pinConfirmBtn:hover {{ background-color: #005236; }}
    QPushButton#pinConfirmBtn:disabled {{
        background-color: #cbd5e1;
        color: #ffffff;
    }}
    QFrame#bypassBadgeFrame {{
        background-color: rgba(255, 255, 255, 244);
        border: 1.5px solid #93ccff;
        border-radius: 20px;
    }}
    QLabel#bypassBadgeText {{
        color: #004b73;
        font-size: 13px;
        font-weight: 700;
    }}
    QPushButton#bypassReactivateBtn {{
        background-color: #006c49;
        color: #ffffff;
        border: none;
        border-radius: 12px;
        padding: 5px 12px;
        font-size: 12px;
        font-weight: 700;
    }}
    QPushButton#bypassReactivateBtn:hover {{ background-color: #005236; }}
    """
