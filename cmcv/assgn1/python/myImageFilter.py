import numpy as np

import cv2

def myImageFilter(img0, h):
    """
    Convolves an image with a given convolution filter using vectorized operations.
    
    Args:
        img0: Input grayscale image (2D numpy array)
        h: Convolution filter (2D numpy array, odd-sized dimensions)
    
    Returns:
        img1: Convolved image of the same size as img0
    """
    # Get dimensions
    img_height, img_width = img0.shape
    filter_height, filter_width = h.shape
    
    # Calculate padding needed (half the filter size)
    pad_h = filter_height // 2
    pad_w = filter_width // 2
    
    # Pad the image using 'edge' mode (nearest pixel values)
    # This handles boundary cases by replicating edge pixels
    img_padded = np.pad(img0, ((pad_h, pad_h), (pad_w, pad_w)), mode='edge')
    
    # Initialize output image
    img1 = np.zeros_like(img0, dtype=np.float64)
    
    # Flip the filter for convolution (convolution = correlation with flipped filter)
    h_flipped = np.flip(h)
    
    # Vectorized convolution using only 2 nested loops
    # Loop over filter positions
    for i in range(filter_height):
        for j in range(filter_width):
            # Extract the region of the padded image that corresponds to this filter position
            # This is vectorized - we extract the entire 2D region at once
            img_region = img_padded[i:i+img_height, j:j+img_width]
            
            # Multiply the entire region by the corresponding filter coefficient
            # and add to the output (this is vectorized multiplication and addition)
            img1 += h_flipped[i, j] * img_region
    
    return img1

# --- OpenCV version for convenience/testing ---
def myImageFilter_cv(img0, h):
    """
    Convolve an image with a filter using OpenCV's filter2D.
    Args:
        img0: Input grayscale image (2D numpy array)
        h: Convolution filter (2D numpy array)
    Returns:
        img1: Convolved image of the same size as img0
    """
    img0_cv = img0.astype(np.float32)
    h_cv = h.astype(np.float32)
    img1 = cv2.filter2D(img0_cv, ddepth=-1, kernel=h_cv, borderType=cv2.BORDER_REPLICATE)
    return img1
