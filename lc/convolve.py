
def convolve_naive(img, kernel, padding=0, stride=1):
    h, w = len(img), len(img[0])
    k = len(kernel)

    # Pad the image
    padded_h = h + 2 * padding
    padded_w = w + 2 * padding
    padded = [[0] * padded_w for _ in range(padded_h)]
    for i in range(h):
        for j in range(w):
            padded[i + padding][j + padding] = img[i][j]

    # Output dimensions
    out_h = (padded_h - k) // stride + 1
    out_w = (padded_w - k) // stride + 1
    out = [[0] * out_w for _ in range(out_h)]

    for i in range(out_h):
        for j in range(out_w):
            s = 0
            for u in range(k):
                for v in range(k):
                    s += padded[i * stride + u][j * stride + v] * kernel[u][v]
            out[i][j] = s
    return out


def convolve(img, kernel, padding=1, stride=1):
    
import numpy as np

def convolve_numpy(img, kernel):
    img = np.array(img, dtype=float)
    kernel = np.array(kernel, dtype=float)
    k = kernel.shape[0]
    pad = k // 2
    padded = np.pad(img, pad, mode='constant')
    out = np.zeros_like(img)

    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            region = padded[i:i+k, j:j+k]
            out[i, j] = np.sum(region * kernel)
    return out


import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

def convolve_fast(img, kernel):
    img = np.array(img, dtype=float)
    kernel = np.array(kernel, dtype=float)
    k = kernel.shape[0]
    pad = k // 2

    padded = np.pad(img, pad, mode='constant')
    windows = sliding_window_view(padded, (k, k))  # shape: (H, W, k, k)
    return np.tensordot(windows, kernel, axes=((2,3), (0,1)))


# Simple Conv2D class for single-channel input/output
import random

class Conv2D:
    def __init__(self, kernel_size, stride=1, padding=0):
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        # Initialize kernel weights and bias
        self.kernel = [[random.uniform(-0.1, 0.1) for _ in range(kernel_size)] for _ in range(kernel_size)]
        self.bias = random.uniform(-0.1, 0.1)
        # Gradients
        self.zero_grad()

    def forward(self, img):
        self.last_input = img  # Save for backward
        out = convolve_naive(img, self.kernel, padding=self.padding, stride=self.stride)
        # Add bias to each output element
        out_biased = [[val + self.bias for val in row] for row in out]
        self.last_output_shape = (len(out_biased), len(out_biased[0]))
        return out_biased

    def backward(self, grad_output, learning_rate=None):
        # grad_output: shape (out_h, out_w)
        img = self.last_input
        k = self.kernel_size
        stride = self.stride
        padding = self.padding
        h, w = len(img), len(img[0])
        out_h, out_w = len(grad_output), len(grad_output[0])

        # Gradients w.r.t. kernel and bias
        grad_kernel = [[0] * k for _ in range(k)]
        grad_bias = 0
        for i in range(out_h):
            for j in range(out_w):
                grad_bias += grad_output[i][j]
                for u in range(k):
                    for v in range(k):
                        x = i * stride + u - padding
                        y = j * stride + v - padding
                        if 0 <= x < h and 0 <= y < w:
                            grad_kernel[u][v] += img[x][y] * grad_output[i][j]

        self.grad_kernel = grad_kernel
        self.grad_bias = grad_bias

        # Gradient w.r.t. input (for chaining)
        grad_input = [[0 for _ in range(w)] for _ in range(h)]
        for i in range(h):
            for j in range(w):
                s = 0
                for u in range(k):
                    for v in range(k):
                        # Find all output positions (i_out, j_out) that use input (i, j)
                        i_out = (i + padding - u)
                        j_out = (j + padding - v)
                        if i_out % stride == 0 and j_out % stride == 0:
                            i_out //= stride
                            j_out //= stride
                            if 0 <= i_out < out_h and 0 <= j_out < out_w:
                                s += self.kernel[u][v] * grad_output[i_out][j_out]
                grad_input[i][j] = s

        # Update weights if learning_rate is given
        if learning_rate is not None:
            for u in range(k):
                for v in range(k):
                    self.kernel[u][v] -= learning_rate * grad_kernel[u][v]
            self.bias -= learning_rate * grad_bias

        return grad_input

    def zero_grad(self):
        k = self.kernel_size
        self.grad_kernel = [[0] * k for _ in range(k)]
        self.grad_bias = 0

    def step(self, learning_rate):
        k = self.kernel_size
        for u in range(k):
            for v in range(k):
                self.kernel[u][v] -= learning_rate * self.grad_kernel[u][v]
        self.bias -= learning_rate * self.grad_bias


def transform_image(img, matrix, output_shape=None):
    """
    Applies a 2D affine transformation to an image using a 3x3 matrix.

    Args:
        img: 2D numpy array (H, W)
        matrix: 3x3 numpy array (affine transformation matrix)
        output_shape: (H_out, W_out), if None, uses input shape

    Returns:
        Transformed image as a 2D numpy array
    """
    h, w = img.shape
    if output_shape is None:
        out_h, out_w = h, w
    else:
        out_h, out_w = output_shape

    # Inverse matrix for backward mapping
    inv_matrix = np.linalg.inv(matrix)

    out_img = np.zeros((out_h, out_w), dtype=img.dtype)
    for i in range(out_h):
        for j in range(out_w):
            # Homogeneous coordinates
            src = np.array([j, i, 1])
            x, y, _ = inv_matrix @ src
            x, y = int(round(x)), int(round(y))
            if 0 <= y < h and 0 <= x < w:
                out_img[i, j] = img[y, x]
    return out_img

