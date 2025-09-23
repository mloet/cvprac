import numpy as np
import cv2  # For cv2.dilate function

import numpy as np
from scipy.ndimage import maximum_filter

def myHoughLines(H, nLines):
    # YOUR CODE HERE
    """
    Find the nLines highest peaks in the Hough accumulator using non-maximum suppression.
    Args:
        img_hough: Hough accumulator (2D numpy array)
        nLines: number of lines to return
    Returns:
        rhos: array of rho indices (row indices in accumulator)
        thetas: array of theta indices (col indices in accumulator)
    """
    # Non-maximum suppression
    neighborhood_size = 5
    data_max = maximum_filter(H, size=neighborhood_size, mode='constant')
    maxima = (H == data_max)
    # Get coordinates of local maxima
    peak_coords = np.argwhere(maxima)
    # Sort by accumulator value (descending)
    peak_values = H[peak_coords[:,0], peak_coords[:,1]]
    sorted_idx = np.argsort(-peak_values)
    peak_coords = peak_coords[sorted_idx]
    # Take top nLines
    rhos = peak_coords[:nLines, 0] if len(peak_coords) > 0 else np.array([])
    thetas = peak_coords[:nLines, 1] if len(peak_coords) > 0 else np.array([])
    return rhos, thetas