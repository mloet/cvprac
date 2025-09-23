import numpy as np

import numpy as np

def myHoughTransform(Im, rhoRes, thetaRes):
    # YOUR CODE HERE
    """
    Compute the Hough transform accumulator for a binary edge image.
    Args:
        img_threshold: binary edge image (2D numpy array)
        rhoRes: distance resolution (pixels)
        thetaRes: angular resolution (radians)
    Returns:
        img_hough: Hough accumulator (2D numpy array)
        rhoScale: array of rho values
        thetaScale: array of theta values
    """
    H, W = Im.shape
    # Rho max is the diagonal length
    diag_len = int(np.ceil(np.sqrt(H**2 + W**2)))
    rhos = np.arange(0, diag_len + 1, rhoRes)
    thetas = np.arange(0, 2 * np.pi, thetaRes)
    img_hough = np.zeros((len(rhos), len(thetas)), dtype=np.float64)

    # Get edge (y, x) coordinates
    y_idxs, x_idxs = np.nonzero(Im)
    for i in range(len(x_idxs)):
        x = x_idxs[i]
        y = y_idxs[i]
        for t_idx, theta in enumerate(thetas):
            rho = x * np.cos(theta) + y * np.sin(theta)
            if rho < 0:
                continue  # skip negative rho
            r_idx = int(np.round(rho / rhoRes))
            if r_idx < len(rhos):
                img_hough[r_idx, t_idx] += 1
    return img_hough, rhos, thetas