import cv2
import numpy as np
from scipy import signal    # For signal.gaussian function

from myImageFilter import myImageFilter

def myEdgeFilter(img0, sigma):
    # 1. Gaussian smoothing
    hsize = int(2 * np.ceil(3 * sigma) + 1)
    gauss_1d = signal.windows.gaussian(hsize, std=sigma)
    gauss_2d = np.outer(gauss_1d, gauss_1d)
    gauss_2d /= gauss_2d.sum()
    img_smooth = myImageFilter(img0, gauss_2d)

    # 2. Compute gradients using Sobel filters
    sobel_x = np.array([[-1, 0, 1],
                        [-2, 0, 2],
                        [-1, 0, 1]])
    sobel_y = np.array([[-1, -2, -1],
                        [ 0,  0,  0],
                        [ 1,  2,  1]])
    grad_x = myImageFilter(img_smooth, sobel_x)
    grad_y = myImageFilter(img_smooth, sobel_y)

    # 3. Compute edge magnitude and orientation
    magnitude = np.hypot(grad_x, grad_y)
    angle = np.arctan2(grad_y, grad_x) * (180.0 / np.pi)
    angle[angle < 0] += 180  # Map angles to [0, 180)

    # 4. Non-maximum suppression
    img1 = non_maximum_suppression(magnitude, angle)

    return img1

# --- OpenCV version for convenience/testing ---
def myEdgeFilter_cv(img0, sigma):
    """
    Edge filter using OpenCV for convenience/testing.
    Args:
        img0: Input grayscale image (2D numpy array)
        sigma: Standard deviation for Gaussian blur
    Returns:
        img1: Edge magnitude image (same shape as img0)
    """
    ksize = int(2 * np.ceil(3 * sigma) + 1)
    img_smooth = cv2.GaussianBlur(img0.astype(np.float32), (ksize, ksize), sigmaX=sigma, borderType=cv2.BORDER_REPLICATE)
    grad_x = cv2.Sobel(img_smooth, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE)
    grad_y = cv2.Sobel(img_smooth, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE)
    magnitude = cv2.magnitude(grad_x, grad_y)
    return magnitude

def non_maximum_suppression(magnitude, angle):
    """Thin edges by suppressing non-maximum pixels."""
    H, W = magnitude.shape
    output = np.zeros((H, W), dtype=np.float64)
    angle = angle % 180

    # Quantize angles to 4 directions
    for i in range(1, H-1):
        for j in range(1, W-1):
            q = 255
            r = 255
            # Angle 0
            if (0 <= angle[i,j] < 22.5) or (157.5 <= angle[i,j] <= 180):
                q = magnitude[i, j+1]
                r = magnitude[i, j-1]
            # Angle 45
            elif (22.5 <= angle[i,j] < 67.5):
                q = magnitude[i-1, j+1]
                r = magnitude[i+1, j-1]
            # Angle 90
            elif (67.5 <= angle[i,j] < 112.5):
                q = magnitude[i-1, j]
                r = magnitude[i+1, j]
            # Angle 135
            elif (112.5 <= angle[i,j] < 157.5):
                q = magnitude[i-1, j-1]
                r = magnitude[i+1, j+1]
            if (magnitude[i,j] >= q) and (magnitude[i,j] >= r):
                output[i,j] = magnitude[i,j]
    return output


