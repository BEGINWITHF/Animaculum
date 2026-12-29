"""Generate the two screens' referent images (no text, no letters).

Same compositions and RGB palette as core/habitat.py `_tv_image` and
`_phone_image`, drawn at 4x with anti-aliasing for a 3D screen.
"""
import os
import cv2
import numpy as np


def rgb(c):
    return (int(c[2]), int(c[1]), int(c[0]))  # cv2 is BGR


def tv_image():
    w, h = 640, 360
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = rgb((170, 152, 120))               # warm wall
    cv2.rectangle(img, (0, h - 96), (w, h), rgb((82, 61, 44)), -1)  # table
    # soft table shadow under the ball
    cv2.ellipse(img, (344, h - 98), (74, 13), 0, 0, 360,
                rgb((58, 43, 31)), -1, cv2.LINE_AA)
    # red ball: radius 17/90 * h, resting on the table
    cx, cy, r = 330, h - 96 - 74, 68
    cv2.circle(img, (cx, cy), r, rgb((215, 52, 38)), -1, cv2.LINE_AA)
    cv2.circle(img, (cx - 22, cy - 24), 17, rgb((255, 130, 120)), -1,
               cv2.LINE_AA)
    # subtle screen inner vignette/edge
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), rgb((18, 18, 20)), 8)
    return img


def phone_image():
    w, h = 360, 640
    img = np.zeros((h, w, 3), np.uint8)
    img[: h // 2] = rgb((155, 190, 225))        # sky
    img[h // 2:] = rgb((72, 120, 62))           # ground
    # gentle horizon hill so the outdoor view is readable at a distance
    cv2.ellipse(img, (260, h // 2 + 18), (150, 42), 0, 0, 360,
                rgb((88, 138, 74)), -1, cv2.LINE_AA)
    cv2.rectangle(img, (64, 288), (104, 484), rgb((86, 62, 38)), -1)
    cv2.circle(img, (84, 248), 80, rgb((54, 112, 54)), -1, cv2.LINE_AA)
    cv2.circle(img, (60, 222), 32, rgb((76, 142, 72)), -1, cv2.LINE_AA)
    cv2.circle(img, (112, 230), 26, rgb((44, 94, 46)), -1, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), rgb((12, 12, 16)), 8)
    return img


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, "textures")
    os.makedirs(out, exist_ok=True)
    cv2.imwrite(os.path.join(out, "tv_screen.png"), tv_image())
    cv2.imwrite(os.path.join(out, "phone_screen.png"), phone_image())
    print("wrote", out)


if __name__ == "__main__":
    main()
