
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


img = cv2.imread("reference/hosokawa.png")

blurred = motion_blur_angle(img, size=25, angle=30)

cv2.imwrite("reference/hosokawa_blur.png", blurred)
