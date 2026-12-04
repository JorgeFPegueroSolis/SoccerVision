"""2D soccer pitch drawn in real dimensions (105 x 68 m). Coordinates are meters,
(0, 0) = top-left corner, x along the length, y along the width."""
import cv2
import numpy as np

PITCH_LENGTH = 105   # meters
PITCH_WIDTH = 68


def to_px(x, y, scale, margin):
    """Pitch meters -> image pixels."""
    return int((x + margin) * scale), int((y + margin) * scale)


def draw_pitch(scale=10, margin=5):
    """Black 2D pitch with white lines. scale = pixels per meter."""
    L, W = PITCH_LENGTH, PITCH_WIDTH
    img = np.zeros((int((W + 2 * margin) * scale), int((L + 2 * margin) * scale), 3), np.uint8)
    white, t = (255, 255, 255), 2
    p = lambda x, y: to_px(x, y, scale, margin)

    cv2.rectangle(img, p(0, 0), p(L, W), white, t)                     # outer lines
    cv2.line(img, p(L / 2, 0), p(L / 2, W), white, t)                  # halfway line
    cv2.circle(img, p(L / 2, W / 2), int(9.15 * scale), white, t)      # center circle
    cv2.circle(img, p(L / 2, W / 2), 3, white, -1)                     # center spot

    arc = np.degrees(np.arccos(5.5 / 9.15))                            # penalty arc half-angle
    for x0, d in [(0, 1), (L, -1)]:                                    # left side, right side
        cv2.rectangle(img, p(x0, W / 2 - 20.16), p(x0 + d * 16.5, W / 2 + 20.16), white, t)  # penalty box
        cv2.rectangle(img, p(x0, W / 2 - 9.16), p(x0 + d * 5.5, W / 2 + 9.16), white, t)     # goal box
        cv2.circle(img, p(x0 + d * 11, W / 2), 3, white, -1)                                  # penalty spot
        start = -arc if d == 1 else 180 - arc
        cv2.ellipse(img, p(x0 + d * 11, W / 2), (int(9.15 * scale),) * 2, 0,
                    start, start + 2 * arc, white, t)                                         # penalty arc
    return img
