"""Render a browser-equivalent AR demo video from the Floor 3 source walk.

The output is a normal MP4: the floor chevrons and turn guidance are painted
into the video frames, so opening the file by itself still shows AR.
"""
from pathlib import Path
import math
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import localization_config as lc
from core import navigation as nav
from core.smoothing import create_smoother
from services.floor_service import initialize_system, set_active_floor
from services.state import state
from services.video_processor import _ar_world, _sticky_route, _sticky_turn
from ar_render_chevrons import render_payload


TURN_FAR = 70.0
FONT_TH = r"C:\Windows\Fonts\tahomabd.ttf"
FONT_EN = r"C:\Windows\Fonts\segoeui.ttf"


def _font(path, size):
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def draw_current_instruction_card(frame, next_turn):
    """Draw the current liquid-glass guidance card into a video frame."""
    h, w = frame.shape[:2]
    scale = h / 540.0
    thai_size = max(42, round(24 * scale))
    english_size = max(24, round(15 * scale))
    thai_font = _font(FONT_TH, thai_size)
    english_font = _font(FONT_EN, english_size)
    turning = bool(next_turn and next_turn.get("dist", float("inf")) < TURN_FAR)
    if turning:
        thai = "เลี้ยวขวา" if next_turn.get("dir", 0) > 0 else "เลี้ยวซ้าย"
        english = "TURN RIGHT" if next_turn.get("dir", 0) > 0 else "TURN LEFT"
    else:
        thai = "ตรงไป"
        english = "GO STRAIGHT"

    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")
    draw = ImageDraw.Draw(image)
    top = round(h * 0.05)
    thai_box = draw.textbbox((0, 0), thai, font=thai_font)
    english_box = draw.textbbox((0, 0), english, font=english_font)
    thai_w = thai_box[2] - thai_box[0]
    english_w = english_box[2] - english_box[0]
    thai_h = thai_box[3] - thai_box[1]
    english_h = english_box[3] - english_box[1]
    pad_x = round(28 * scale)
    pad_y = round(16 * scale)
    gap = round(5 * scale)
    card_w = max(thai_w, english_w) + (pad_x * 2)
    card_h = thai_h + english_h + gap + (pad_y * 2)
    left = max(0, round((w - card_w) / 2))
    right = min(w, left + card_w)
    bottom = min(h, top + card_h)
    box = (left, top, right, bottom)
    radius = round(24 * scale)

    # Frost the video behind the card, then add a translucent white glass layer.
    card_mask = Image.new("L", (w, h), 0)
    mask_draw = ImageDraw.Draw(card_mask)
    mask_draw.rounded_rectangle(box, radius=radius, fill=235)
    crop = image.crop(box)
    crop = crop.filter(ImageFilter.GaussianBlur(radius=max(5, round(9 * scale))))
    image.paste(crop, (left, top), card_mask.crop(box))

    shadow_pad = max(8, round(12 * scale))
    shadow_left = max(0, left - shadow_pad)
    shadow_top = max(0, top - shadow_pad)
    shadow_right = min(w, right + shadow_pad)
    shadow_bottom = min(h, bottom + shadow_pad + round(6 * scale))
    shadow = Image.new("RGBA", (shadow_right - shadow_left, shadow_bottom - shadow_top), (0, 0, 0, 0))
    shadow_draw = ImageDraw.Draw(shadow)
    shadow_box = (
        left - shadow_left,
        top - shadow_top + round(4 * scale),
        right - shadow_left,
        bottom - shadow_top + round(4 * scale),
    )
    shadow_draw.rounded_rectangle(shadow_box, radius=radius, fill=(0, 0, 0, 45))
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=max(3, round(5 * scale))))
    image.alpha_composite(shadow, (shadow_left, shadow_top))
    glass = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    glass_draw = ImageDraw.Draw(glass)
    glass_draw.rounded_rectangle(box, radius=radius, fill=(255, 255, 255, 38), outline=(255, 255, 255, 115), width=max(1, round(1.5 * scale)))
    glass_draw.line((left + radius, top + 1, right - radius, top + 1), fill=(255, 255, 255, 120), width=max(1, round(scale)))
    image = Image.alpha_composite(image, glass)

    draw = ImageDraw.Draw(image)
    thai_y = top + pad_y
    english_y = thai_y + thai_h + gap
    draw.text(((w - thai_w) / 2, thai_y), thai, font=thai_font, fill=(104, 255, 170, 255))
    draw.text(((w - english_w) / 2, english_y), english, font=english_font, fill=(180, 255, 210, 235))
    frame[:] = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)


SOURCE = Path(os.getenv("AR_DEMO_SOURCE", r"D:\video\mp4\floor3_2.mp4"))
OUTPUT = Path(os.getenv("AR_DEMO_OUTPUT", "_ar_chevrons/floor3_2_ar_demo.mp4"))
FLOOR = os.getenv("AR_DEMO_FLOOR", "floor3")
DESTINATION = os.getenv("AR_DEMO_DESTINATION", "320")

# The source is 60 fps. Localize at the same 1.5-second cadence used by the
# live app, then paint the latest AR state onto the intervening output frames.
LOCALIZE_EVERY_S = 1.5
OUTPUT_FPS = 12.0
OUTPUT_EVERY_SOURCE_FRAMES = 5
OUTPUT_START_S = 9.0  # after the smoother has a stable first AR fix
RANDOM_ACCESS = os.getenv("AR_DEMO_RANDOM_ACCESS", "0") == "1"


class _DemoSession:
    active_turn = None
    route_cache = None


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)

    print("initializing localization...", flush=True)
    initialize_system()
    set_active_floor(FLOOR)
    loc = state.localizer
    smoother = create_smoother(lc.SMOOTHER_CONFIG["position"])
    session = _DemoSession()

    cap = cv2.VideoCapture(str(SOURCE))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {SOURCE}")
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    localize_every = max(1, round(source_fps * LOCALIZE_EVERY_S))
    start_frame = max(0, round(source_fps * OUTPUT_START_S))
    if RANDOM_ACCESS:
        start_frame -= start_frame % OUTPUT_EVERY_SOURCE_FRAMES
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    writer = None
    current_payload = None
    current_turn = None
    current_state = "navigating"
    written = 0
    frame_idx = 0

    read_step = OUTPUT_EVERY_SOURCE_FRAMES if RANDOM_ACCESS else 1
    while frame_idx < total_frames:
        if RANDOM_ACCESS:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            if RANDOM_ACCESS:
                frame_idx += read_step
                continue
            break

        if frame_idx % localize_every == 0:
            timestamp = frame_idx / source_fps
            result, xy = loc.localize(frame)
            x = y = None
            if result.get("success") and xy is not None:
                smooth = smoother.update(
                    float(xy[0]),
                    float(xy[1]),
                    timestamp,
                    int(result.get("num_inliers", 0) or 0),
                    measured_heading=result.get("heading"),
                )
                if len(smooth) >= 2 and smooth[0] is not None:
                    x, y = smooth[0], smooth[1]

            if x is not None:
                route = _sticky_route(session, FLOOR, x, y, DESTINATION, FLOOR)
                path = route["path_coords"] if route else []
                next_turn = nav.next_turn_info(x, y, path) if path else None
                current_turn = _sticky_turn(session, x, y, next_turn) if path else None
                current_payload = _ar_world(
                    loc,
                    FLOOR,
                    result.get("pose"),
                    x,
                    y,
                    path,
                    int(result.get("num_inliers", 0) or 0),
                    image_size=(frame.shape[1], frame.shape[0]),
                    reproj_error=result.get("median_reproj_error"),
                )
                current_state = "navigating"
                print(
                    f"frame={frame_idx}/{total_frames} pos=({x:.0f},{y:.0f}) "
                    f"ar={'yes' if current_payload else 'cue-only'}",
                    flush=True,
                )

        if frame_idx >= start_frame and (frame_idx - start_frame) % OUTPUT_EVERY_SOURCE_FRAMES == 0:
            vis = render_payload(frame, current_payload)
            draw_current_instruction_card(vis, current_turn)

            if writer is None:
                height, width = vis.shape[:2]
                writer = cv2.VideoWriter(
                    str(OUTPUT),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    OUTPUT_FPS,
                    (width, height),
                )
                if not writer.isOpened():
                    raise RuntimeError(f"Cannot create {OUTPUT}")
            writer.write(vis)
            written += 1

        frame_idx += read_step

    cap.release()
    if writer is not None:
        writer.release()
    if written == 0:
        raise RuntimeError("No output frames were written")
    print(f"DONE: {OUTPUT} ({written} frames @ {OUTPUT_FPS:g} fps)", flush=True)


if __name__ == "__main__":
    main()
