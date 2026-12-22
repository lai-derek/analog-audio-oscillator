"""Render the model inputs and the resulting circuit estimate for one photo."""

from typing import Any

from PIL import Image, ImageDraw, ImageFont


def render_photo_report(working: Image.Image, prediction: dict[str, Any], estimate: dict[str, Any]) -> Image.Image:
    canvas = Image.new("RGB", (1176, 560), "#101820")
    draw = ImageDraw.Draw(canvas)
    ink, muted, mint, gold = "#f3f7fb", "#b0c1cf", "#69edd2", "#ffc366"

    def label(x, y, text, size, color=ink, anchor="lm"):
        draw.text((x, y), text, fill=color, font=ImageFont.load_default(size=size), anchor=anchor)

    label(32, 42, "Stage 1   /   Locate controls", 23)
    label(404, 42, "Stage 2   /   Read crops", 23)
    label(778, 42, "Circuit model", 23)
    for x in (372, 745):
        draw.line((x, 30, x, 526), "#32434e", 2)

    # Project the actual crop windows back onto the locator's input.
    board = working.copy()
    marks = ImageDraw.Draw(board)
    dial = prediction["pot_window"]
    for window in (dial, *prediction["switch_windows"]):
        first = window.crop_to_working((0, 0))
        last = window.crop_to_working((window.out_size, window.out_size))
        marks.rectangle([first, last], outline=gold if window is dial else mint, width=5)
    cx, cy = dial.crop_to_working((dial.out_size / 2, dial.out_size / 2))
    marks.circle((cx, cy), 7, fill=gold, outline="black", width=2)
    canvas.paste(board.resize((306, 408), Image.Resampling.LANCZOS), (32, 84))
    label(185, 519, f"Board rotation   {prediction['board_rotation_deg']:+.2f}°", 21, muted, "mm")

    # Show the same RGB patches that were passed into the dial and switch CNNs.
    canvas.paste(Image.fromarray(prediction["pot_patch"]).resize((210, 210)), (404, 84))
    center, tip = [
        tuple(shift + value * 210 / dial.out_size for shift, value in zip((404, 84), dial.working_to_crop(point)))
        for point in (prediction["pot_center_xy"], prediction["pot_tip_xy"])
    ]
    draw.line([center, tip], fill="#101820", width=7)
    draw.line([center, tip], fill=gold, width=3)
    for point in (center, tip):
        draw.circle(point, 5, fill=gold, outline="#101820", width=2)
    label(630, 165, "Dial", 21, muted)
    label(630, 204, f"{estimate['input']['angle_deg']:.1f}°", 28, gold)
    for x, side, patch, state in zip((404, 566), ("Left", "Right"), prediction["switch_patches"], prediction["switch_states"]):
        canvas.paste(Image.fromarray(patch).resize((146, 146)), (x, 333))
        label(x + 73, 516, f"{side}   {'ON' if state else 'OFF'}", 22, mint, "mm")

    resistance = estimate["resistance_ohm"]
    frequency = estimate["frequency_hz"]
    low, high = resistance["bound"]
    f_low, f_high = frequency["combined"]
    label(778, 109, "Timing resistance", 23, muted)
    label(778, 172, f"{resistance['nominal']:,.0f} ohms", 44)
    label(778, 224, f"Range   {low:,.0f} to {high:,.0f} ohms", 22, muted)
    draw.line((778, 267, 1141, 267), "#32434e", 2)
    label(778, 315, "Predicted frequency", 23, muted)
    label(778, 393, f"{frequency['nominal']:.0f} Hz", 65, mint)
    label(778, 458, f"Range   {f_low:.0f} to {f_high:.0f} Hz", 23)
    simulator = estimate["table"]["simulator"]
    label(778, 518, "LTspice simulation" if simulator == "ltspice" else f"Simulation: {simulator}", 20, muted)
    return canvas
