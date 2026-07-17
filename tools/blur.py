
import argparse
import os

import cv2
import numpy as np


def motion_blur_angle(img, size=25, angle=30):
    kernel = np.zeros((size, size))
    kernel[size // 2, :] = np.ones(size)

    M = cv2.getRotationMatrix2D(
        (size / 2 - 0.5, size / 2 - 0.5),
        angle,
        1.0
    )

    kernel = cv2.warpAffine(
        kernel,
        M,
        (size, size)
    )

    kernel /= kernel.sum()

    return cv2.filter2D(img, -1, kernel)


def main():
    parser = argparse.ArgumentParser(description="Apply motion blur to an image")
    parser.add_argument("image", help="Path to the input image")
    parser.add_argument("-o", "--output", help="Path to save the blurred image (default: <name>_blur<ext>)")
    parser.add_argument("--size", type=int, default=25, help="Kernel size (default: 25)")
    parser.add_argument("--angle", type=float, default=30, help="Blur angle in degrees (default: 30)")
    args = parser.parse_args()

    output = args.output
    if output is None:
        root, ext = os.path.splitext(args.image)
        output = f"{root}_blur{ext}"

    img = cv2.imread(args.image)
    blurred = motion_blur_angle(img, size=args.size, angle=args.angle)
    cv2.imwrite(output, blurred)


if __name__ == "__main__":
    main()
