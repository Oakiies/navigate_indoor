import math


def normalize_heading_deg(angle: float) -> float:
    return float(angle % 360.0)


def blend_heading_deg(prev_heading: float, target_heading: float, alpha: float) -> float:
    """Circular heading blend in degrees."""
    delta = ((float(target_heading) - float(prev_heading) + 180.0) % 360.0) - 180.0
    return normalize_heading_deg(float(prev_heading) + float(alpha) * delta)


def calculate_direction(from_x: float, from_y: float, to_x: float, to_y: float) -> float:
    """Return bearing angle in degrees (0=East, 90=South) from one point to another."""
    dx = to_x - from_x
    dy = to_y - from_y
    angle = math.degrees(math.atan2(dy, dx))
    print(f"DEBUG: Calc Direction: ({from_x:.0f},{from_y:.0f})->({to_x:.0f},{to_y:.0f}) dx={dx:.1f} dy={dy:.1f} ang={angle:.1f}")
    return angle
