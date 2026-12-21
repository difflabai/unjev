"""Visual themes and verified system font resolution for MineOS."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from PIL import ImageFont

RGB = tuple[int, int, int]


@dataclass(frozen=True)
class ThemePalette:
    name: str
    desktop_bg: RGB
    desktop_grid: RGB
    window_shadow: RGB
    window_bg: RGB
    window_border: RGB
    bevel_light: RGB
    bevel_dark: RGB
    title_bg: RGB
    title_text: RGB
    close_bg: RGB
    close_fg: RGB
    text_primary: RGB
    text_muted: RGB
    banner_bg: RGB
    banner_border: RGB
    banner_text: RGB
    input_bg: RGB
    input_border: RGB
    input_focus_border: RGB
    input_focus_glow: RGB
    input_text: RGB
    caret_color: RGB
    btn_primary_bg: RGB
    btn_primary_fg: RGB
    btn_secondary_bg: RGB
    btn_secondary_fg: RGB
    btn_danger_bg: RGB
    btn_danger_fg: RGB
    btn_border: RGB
    checkbox_bg: RGB
    checkbox_border: RGB
    checkbox_check: RGB
    # Minesweeper colors
    ms_frame_bg: RGB
    ms_hidden_bg: RGB
    ms_hidden_light: RGB
    ms_hidden_dark: RGB
    ms_revealed_bg: RGB
    ms_revealed_border: RGB
    ms_flag_pole: RGB
    ms_flag_cloth: RGB
    ms_mine_fill: RGB
    ms_mine_boom_bg: RGB
    ms_clue_colors: dict[int, RGB]
    # Status banner colors
    success_bg: RGB
    success_fg: RGB
    error_bg: RGB
    error_fg: RGB


THEMES: dict[str, ThemePalette] = {
    # --- 4 Training / In-Dist Themes ---
    "win95_classic": ThemePalette(
        name="win95_classic",
        desktop_bg=(0, 128, 128),
        desktop_grid=(0, 118, 118),
        window_shadow=(18, 52, 52),
        window_bg=(198, 198, 198),
        window_border=(64, 64, 64),
        bevel_light=(248, 248, 248),
        bevel_dark=(122, 122, 122),
        title_bg=(0, 0, 138),
        title_text=(255, 255, 255),
        close_bg=(198, 198, 198),
        close_fg=(20, 20, 20),
        text_primary=(16, 16, 16),
        text_muted=(72, 72, 72),
        banner_bg=(222, 222, 222),
        banner_border=(128, 128, 128),
        banner_text=(18, 18, 18),
        input_bg=(255, 255, 255),
        input_border=(112, 112, 112),
        input_focus_border=(0, 88, 220),
        input_focus_glow=(120, 182, 255),
        input_text=(10, 10, 10),
        caret_color=(0, 72, 210),
        btn_primary_bg=(0, 88, 196),
        btn_primary_fg=(255, 255, 255),
        btn_secondary_bg=(214, 214, 214),
        btn_secondary_fg=(16, 16, 16),
        btn_danger_bg=(188, 42, 42),
        btn_danger_fg=(255, 255, 255),
        btn_border=(64, 64, 64),
        checkbox_bg=(255, 255, 255),
        checkbox_border=(80, 80, 80),
        checkbox_check=(0, 132, 60),
        ms_frame_bg=(156, 156, 156),
        ms_hidden_bg=(196, 196, 196),
        ms_hidden_light=(246, 246, 246),
        ms_hidden_dark=(118, 118, 118),
        ms_revealed_bg=(224, 224, 224),
        ms_revealed_border=(150, 150, 150),
        ms_flag_pole=(20, 20, 20),
        ms_flag_cloth=(220, 24, 24),
        ms_mine_fill=(20, 20, 20),
        ms_mine_boom_bg=(235, 64, 64),
        ms_clue_colors={
            1: (0, 32, 214),
            2: (0, 128, 24),
            3: (212, 24, 24),
            4: (18, 18, 128),
            5: (136, 16, 16),
            6: (0, 128, 128),
            7: (16, 16, 16),
            8: (96, 96, 96),
        },
        success_bg=(22, 138, 62),
        success_fg=(255, 255, 255),
        error_bg=(196, 30, 30),
        error_fg=(255, 255, 255),
    ),
    "light_modern": ThemePalette(
        name="light_modern",
        desktop_bg=(226, 232, 240),
        desktop_grid=(216, 223, 232),
        window_shadow=(165, 175, 190),
        window_bg=(250, 251, 253),
        window_border=(180, 190, 204),
        bevel_light=(255, 255, 255),
        bevel_dark=(196, 204, 216),
        title_bg=(37, 99, 235),
        title_text=(255, 255, 255),
        close_bg=(239, 68, 68),
        close_fg=(255, 255, 255),
        text_primary=(15, 23, 42),
        text_muted=(71, 85, 105),
        banner_bg=(239, 246, 255),
        banner_border=(191, 219, 254),
        banner_text=(30, 58, 138),
        input_bg=(255, 255, 255),
        input_border=(148, 163, 184),
        input_focus_border=(37, 99, 235),
        input_focus_glow=(147, 197, 253),
        input_text=(15, 23, 42),
        caret_color=(37, 99, 235),
        btn_primary_bg=(37, 99, 235),
        btn_primary_fg=(255, 255, 255),
        btn_secondary_bg=(226, 232, 240),
        btn_secondary_fg=(15, 23, 42),
        btn_danger_bg=(220, 38, 38),
        btn_danger_fg=(255, 255, 255),
        btn_border=(148, 163, 184),
        checkbox_bg=(255, 255, 255),
        checkbox_border=(100, 116, 139),
        checkbox_check=(22, 163, 74),
        ms_frame_bg=(203, 213, 225),
        ms_hidden_bg=(186, 200, 218),
        ms_hidden_light=(235, 242, 250),
        ms_hidden_dark=(120, 136, 158),
        ms_revealed_bg=(244, 247, 251),
        ms_revealed_border=(198, 208, 222),
        ms_flag_pole=(30, 41, 59),
        ms_flag_cloth=(239, 68, 68),
        ms_mine_fill=(15, 23, 42),
        ms_mine_boom_bg=(248, 113, 113),
        ms_clue_colors={
            1: (29, 78, 216),
            2: (21, 128, 61),
            3: (220, 38, 38),
            4: (91, 33, 182),
            5: (153, 27, 27),
            6: (15, 118, 110),
            7: (15, 23, 42),
            8: (71, 85, 105),
        },
        success_bg=(22, 163, 74),
        success_fg=(255, 255, 255),
        error_bg=(220, 38, 38),
        error_fg=(255, 255, 255),
    ),
    "cool_slate": ThemePalette(
        name="cool_slate",
        desktop_bg=(196, 210, 222),
        desktop_grid=(186, 201, 214),
        window_shadow=(130, 146, 162),
        window_bg=(236, 242, 248),
        window_border=(112, 134, 156),
        bevel_light=(248, 252, 255),
        bevel_dark=(148, 166, 184),
        title_bg=(44, 82, 114),
        title_text=(255, 255, 255),
        close_bg=(196, 68, 76),
        close_fg=(255, 255, 255),
        text_primary=(22, 34, 48),
        text_muted=(76, 94, 112),
        banner_bg=(219, 232, 244),
        banner_border=(150, 174, 198),
        banner_text=(24, 52, 78),
        input_bg=(255, 255, 255),
        input_border=(124, 146, 168),
        input_focus_border=(14, 116, 144),
        input_focus_glow=(125, 211, 252),
        input_text=(18, 30, 42),
        caret_color=(14, 116, 144),
        btn_primary_bg=(14, 116, 144),
        btn_primary_fg=(255, 255, 255),
        btn_secondary_bg=(210, 222, 234),
        btn_secondary_fg=(22, 34, 48),
        btn_danger_bg=(185, 56, 62),
        btn_danger_fg=(255, 255, 255),
        btn_border=(116, 138, 160),
        checkbox_bg=(255, 255, 255),
        checkbox_border=(86, 108, 130),
        checkbox_check=(15, 138, 92),
        ms_frame_bg=(176, 194, 210),
        ms_hidden_bg=(168, 188, 206),
        ms_hidden_light=(224, 236, 246),
        ms_hidden_dark=(104, 126, 146),
        ms_revealed_bg=(238, 245, 250),
        ms_revealed_border=(172, 190, 206),
        ms_flag_pole=(24, 38, 52),
        ms_flag_cloth=(222, 54, 62),
        ms_mine_fill=(20, 32, 46),
        ms_mine_boom_bg=(236, 86, 92),
        ms_clue_colors={
            1: (18, 88, 196),
            2: (16, 126, 76),
            3: (206, 42, 52),
            4: (82, 46, 168),
            5: (146, 32, 44),
            6: (12, 124, 132),
            7: (22, 34, 48),
            8: (80, 96, 112),
        },
        success_bg=(15, 138, 92),
        success_fg=(255, 255, 255),
        error_bg=(196, 46, 54),
        error_fg=(255, 255, 255),
    ),
    "warm_paper": ThemePalette(
        name="warm_paper",
        desktop_bg=(235, 224, 206),
        desktop_grid=(226, 214, 194),
        window_shadow=(172, 158, 138),
        window_bg=(252, 248, 240),
        window_border=(168, 148, 122),
        bevel_light=(255, 253, 248),
        bevel_dark=(186, 168, 144),
        title_bg=(146, 64, 14),
        title_text=(255, 251, 244),
        close_bg=(194, 65, 12),
        close_fg=(255, 255, 255),
        text_primary=(44, 32, 20),
        text_muted=(108, 88, 66),
        banner_bg=(248, 236, 214),
        banner_border=(212, 184, 144),
        banner_text=(92, 44, 12),
        input_bg=(255, 254, 250),
        input_border=(168, 146, 118),
        input_focus_border=(194, 65, 12),
        input_focus_glow=(253, 186, 116),
        input_text=(38, 26, 14),
        caret_color=(194, 65, 12),
        btn_primary_bg=(180, 83, 9),
        btn_primary_fg=(255, 255, 255),
        btn_secondary_bg=(236, 224, 204),
        btn_secondary_fg=(44, 32, 20),
        btn_danger_bg=(185, 28, 28),
        btn_danger_fg=(255, 255, 255),
        btn_border=(156, 134, 108),
        checkbox_bg=(255, 254, 250),
        checkbox_border=(128, 106, 82),
        checkbox_check=(21, 128, 61),
        ms_frame_bg=(214, 198, 174),
        ms_hidden_bg=(212, 194, 168),
        ms_hidden_light=(248, 240, 226),
        ms_hidden_dark=(142, 122, 96),
        ms_revealed_bg=(250, 245, 234),
        ms_revealed_border=(204, 186, 160),
        ms_flag_pole=(52, 36, 22),
        ms_flag_cloth=(216, 40, 32),
        ms_mine_fill=(40, 26, 16),
        ms_mine_boom_bg=(236, 92, 76),
        ms_clue_colors={
            1: (28, 78, 204),
            2: (22, 124, 48),
            3: (204, 36, 28),
            4: (106, 36, 152),
            5: (146, 28, 20),
            6: (14, 116, 112),
            7: (44, 32, 20),
            8: (102, 86, 70),
        },
        success_bg=(22, 134, 64),
        success_fg=(255, 255, 255),
        error_bg=(192, 32, 32),
        error_fg=(255, 255, 255),
    ),
    # --- 2 Strictly Held-Out OOD Visual Themes ---
    "dark_neon": ThemePalette(
        name="dark_neon",
        desktop_bg=(12, 16, 28),
        desktop_grid=(20, 28, 46),
        window_shadow=(4, 6, 12),
        window_bg=(24, 30, 46),
        window_border=(72, 92, 132),
        bevel_light=(56, 72, 108),
        bevel_dark=(12, 16, 26),
        title_bg=(16, 132, 168),
        title_text=(244, 252, 255),
        close_bg=(224, 52, 96),
        close_fg=(255, 255, 255),
        text_primary=(232, 240, 252),
        text_muted=(154, 172, 204),
        banner_bg=(32, 42, 66),
        banner_border=(68, 92, 136),
        banner_text=(156, 236, 255),
        input_bg=(15, 20, 34),
        input_border=(76, 96, 136),
        input_focus_border=(34, 211, 238),
        input_focus_glow=(14, 116, 144),
        input_text=(244, 250, 255),
        caret_color=(34, 211, 238),
        btn_primary_bg=(14, 165, 204),
        btn_primary_fg=(10, 18, 28),
        btn_secondary_bg=(46, 58, 86),
        btn_secondary_fg=(232, 240, 252),
        btn_danger_bg=(224, 52, 96),
        btn_danger_fg=(255, 255, 255),
        btn_border=(88, 112, 156),
        checkbox_bg=(15, 20, 34),
        checkbox_border=(96, 122, 168),
        checkbox_check=(52, 211, 153),
        ms_frame_bg=(16, 22, 36),
        ms_hidden_bg=(52, 66, 98),
        ms_hidden_light=(86, 108, 152),
        ms_hidden_dark=(22, 30, 48),
        ms_revealed_bg=(28, 36, 54),
        ms_revealed_border=(54, 68, 98),
        ms_flag_pole=(232, 240, 252),
        ms_flag_cloth=(255, 76, 112),
        ms_mine_fill=(242, 246, 255),
        ms_mine_boom_bg=(220, 38, 72),
        ms_clue_colors={
            1: (96, 196, 255),
            2: (74, 232, 148),
            3: (255, 108, 124),
            4: (196, 146, 255),
            5: (255, 186, 86),
            6: (56, 236, 226),
            7: (244, 248, 255),
            8: (176, 190, 214),
        },
        success_bg=(16, 185, 129),
        success_fg=(8, 24, 18),
        error_bg=(225, 29, 72),
        error_fg=(255, 255, 255),
    ),
    "retro_amber": ThemePalette(
        name="retro_amber",
        desktop_bg=(26, 20, 12),
        desktop_grid=(36, 28, 16),
        window_shadow=(8, 6, 4),
        window_bg=(40, 32, 18),
        window_border=(168, 122, 44),
        bevel_light=(126, 92, 34),
        bevel_dark=(18, 14, 8),
        title_bg=(186, 118, 16),
        title_text=(24, 16, 6),
        close_bg=(196, 58, 32),
        close_fg=(255, 246, 226),
        text_primary=(255, 216, 128),
        text_muted=(206, 162, 82),
        banner_bg=(56, 44, 22),
        banner_border=(156, 114, 42),
        banner_text=(255, 224, 138),
        input_bg=(22, 18, 10),
        input_border=(156, 114, 42),
        input_focus_border=(255, 196, 46),
        input_focus_glow=(168, 114, 18),
        input_text=(255, 232, 164),
        caret_color=(255, 196, 46),
        btn_primary_bg=(218, 140, 22),
        btn_primary_fg=(24, 16, 6),
        btn_secondary_bg=(68, 54, 28),
        btn_secondary_fg=(255, 220, 138),
        btn_danger_bg=(196, 58, 32),
        btn_danger_fg=(255, 244, 224),
        btn_border=(172, 126, 48),
        checkbox_bg=(22, 18, 10),
        checkbox_border=(182, 134, 52),
        checkbox_check=(134, 239, 106),
        ms_frame_bg=(26, 20, 10),
        ms_hidden_bg=(82, 64, 32),
        ms_hidden_light=(138, 108, 52),
        ms_hidden_dark=(34, 26, 12),
        ms_revealed_bg=(46, 36, 20),
        ms_revealed_border=(98, 76, 38),
        ms_flag_pole=(255, 224, 148),
        ms_flag_cloth=(255, 84, 56),
        ms_mine_fill=(255, 228, 164),
        ms_mine_boom_bg=(206, 52, 32),
        ms_clue_colors={
            1: (120, 212, 255),
            2: (134, 242, 112),
            3: (255, 106, 86),
            4: (255, 198, 76),
            5: (242, 142, 255),
            6: (108, 244, 212),
            7: (255, 232, 172),
            8: (196, 168, 118),
        },
        success_bg=(62, 168, 68),
        success_fg=(14, 24, 12),
        error_bg=(204, 48, 34),
        error_fg=(255, 244, 228),
    ),
}

# Verified system font paths on this machine
FONT_PATHS: dict[str, tuple[str, str]] = {
    # (regular_path, bold_path)
    "OpenSans": (
        "/usr/share/fonts/open-sans/OpenSans-Regular.ttf",
        "/usr/share/fonts/open-sans/OpenSans-Bold.ttf",
    ),
    "LiberationSans": (
        "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Regular.ttf",
        "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Bold.ttf",
    ),
    "Carlito": (
        "/usr/share/fonts/google-carlito-fonts/Carlito-Regular.ttf",
        "/usr/share/fonts/google-carlito-fonts/Carlito-Bold.ttf",
    ),
    "Cantarell": (
        "/usr/share/fonts/abattis-cantarell-fonts/Cantarell-Regular.otf",
        "/usr/share/fonts/abattis-cantarell-fonts/Cantarell-Bold.otf",
    ),
    "AdwaitaSans": (
        "/usr/share/fonts/adwaita-sans-fonts/AdwaitaSans-Regular.ttf",
        "/usr/share/fonts/adwaita-sans-fonts/AdwaitaSans-Regular.ttf",
    ),
    "LiberationMono": (
        "/usr/share/fonts/liberation-mono-fonts/LiberationMono-Regular.ttf",
        "/usr/share/fonts/liberation-mono-fonts/LiberationMono-Regular.ttf",
    ),
}


@lru_cache(maxsize=256)
def load_font(font_name: str, size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a verified TrueType/OpenType system font with safe fallback."""
    pair = FONT_PATHS.get(font_name, FONT_PATHS["OpenSans"])
    path = pair[1] if bold else pair[0]
    if os.path.exists(path):
        return ImageFont.truetype(path, size=size)
    # Fallback to any existing font from FONT_PATHS
    for reg, bld in FONT_PATHS.values():
        cand = bld if bold else reg
        if os.path.exists(cand):
            return ImageFont.truetype(cand, size=size)
    return ImageFont.load_default()
