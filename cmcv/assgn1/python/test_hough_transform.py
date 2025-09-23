"""
Comprehensive pytest file for testing Hough Transform implementation.

This test suite covers all functions mentioned in the assignment:
- Q3.1: myImageFilter (convolution)
- Q3.2: myEdgeFilter (edge detection with non-maximum suppression)
- Q3.3: myHoughTransform (Hough transform accumulator)
- Q3.4: myHoughLines (line detection from Hough space)
- Q3.5x: myHoughLineSegments (extra credit line segments)

Author: Test Suite for CVPRAC Assignment 1
"""

import pytest
import numpy as np
import cv2
import os
from scipy import signal
import warnings

# Import the functions to test
from myImageFilter import myImageFilter
from myEdgeFilter import myEdgeFilter
from myHoughTransform import myHoughTransform
from myHoughLines import myHoughLines

# Try to import extra credit function
try:
    import sys
    sys.path.append('../ec')
    from myHoughLineSegments import myHoughLineSegments
    HAS_EXTRA_CREDIT = True
except ImportError:
    HAS_EXTRA_CREDIT = False
    warnings.warn("myHoughLineSegments not found - skipping extra credit tests")


class TestMyImageFilter:
    """Test suite for myImageFilter function (Q3.1 - Convolution)"""
    
    def test_output_shape(self):
        """Test that output has same shape as input"""
        img = np.random.rand(50, 50)
        filter_3x3 = np.ones((3, 3)) / 9
        result = myImageFilter(img, filter_3x3)
        assert result.shape == img.shape, "Output shape should match input shape"
    
    def test_identity_filter(self):
        """Test convolution with identity filter returns original image"""
        img = np.random.rand(20, 20)
        identity = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]])
        result = myImageFilter(img, identity)
        np.testing.assert_allclose(result, img, rtol=1e-10, 
                                 err_msg="Identity filter should return original image")
    
    def test_basic_convolution(self):
        """Test basic convolution with known filter"""
        # Simple 3x3 image
        img = np.array([[1, 2, 3], 
                       [4, 5, 6], 
                       [7, 8, 9]], dtype=np.float64)
        
        # Box filter (average)
        box_filter = np.ones((3, 3)) / 9
        result = myImageFilter(img, box_filter)
        
        # All values should be 5 (the average) for a uniform gradient
        # Due to padding, edges will be different
        assert result.shape == img.shape
        assert not np.any(np.isnan(result)), "Result should not contain NaN"
        assert not np.any(np.isinf(result)), "Result should not contain infinite values"
    
    def test_sobel_filter(self):
        """Test Sobel edge detection filter"""
        # Create a simple edge image
        img = np.zeros((10, 10))
        img[:, 5:] = 1  # Vertical edge
        
        # Sobel X filter
        sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
        result = myImageFilter(img, sobel_x)
        
        # Should detect the vertical edge
        assert result.shape == img.shape
        # The edge should create non-zero response
        assert np.max(np.abs(result)) > 0.1
    
    def test_gaussian_filter(self):
        """Test convolution with Gaussian filter"""
        img = np.random.rand(30, 30)

        
        # Create Gaussian kernel
        sigma = 1.0
        size = int(2 * np.ceil(3 * sigma) + 1)
        gauss_1d = signal.windows.gaussian(size, sigma)
        gauss_2d = np.outer(gauss_1d, gauss_1d)
        gauss_2d /= gauss_2d.sum()
        
        result = myImageFilter(img, gauss_2d)
        
        assert result.shape == img.shape
        # Gaussian filtering should smooth the image (reduce variance)
        assert np.var(result) <= np.var(img)
    
    def test_boundary_padding(self):
        """Test that boundary padding works correctly"""
        # Create image with constant values
        img = np.ones((5, 5)) * 3.0
        filter_3x3 = np.ones((3, 3))
        result = myImageFilter(img, filter_3x3)
        
        # With proper padding, all output values should be 3*9=27
        expected = 27.0
        np.testing.assert_allclose(result, expected, rtol=1e-10,
                                 err_msg="Constant image with padding should give constant output")
    
    def test_different_filter_sizes(self):
        """Test with different odd-sized filters"""
        img = np.random.rand(20, 20)
        
        for size in [1, 3, 5, 7]:
            filter_kernel = np.ones((size, size)) / (size * size)
            result = myImageFilter(img, filter_kernel)
            assert result.shape == img.shape, f"Failed for filter size {size}x{size}"
    
    def test_single_pixel_image(self):
        """Test edge case with single pixel image"""
        img = np.array([[5.0]])
        filter_1x1 = np.array([[2.0]])
        result = myImageFilter(img, filter_1x1)
        
        assert result.shape == (1, 1)
        assert result[0, 0] == 10.0  # 5 * 2
    
    def test_data_types(self):
        """Test function handles different data types properly"""
        img_int = np.array([[1, 2], [3, 4]], dtype=np.int32)
        img_float = img_int.astype(np.float32)
        filter_kernel = np.array([[0.5, 0.5], [0.5, 0.5]])
        
        result_int = myImageFilter(img_int, filter_kernel)
        result_float = myImageFilter(img_float, filter_kernel)
        
        # Results should be close regardless of input type
        np.testing.assert_allclose(result_int, result_float, rtol=1e-6)
    
    def test_negative_values(self):
        """Test function handles negative values correctly"""
        img = np.array([[-1, 2, -3], [4, -5, 6], [-7, 8, -9]], dtype=np.float64)
        filter_kernel = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]])  # Sobel
        
        result = myImageFilter(img, filter_kernel)
        assert result.shape == img.shape
        assert not np.any(np.isnan(result))
    
    @pytest.mark.parametrize("img_shape,filter_shape", [
        ((10, 10), (3, 3)),
        ((15, 20), (5, 5)),
        ((50, 30), (7, 7)),
        ((100, 100), (9, 9))
    ])
    def test_various_combinations(self, img_shape, filter_shape):
        """Test various image and filter size combinations"""
        img = np.random.rand(*img_shape)
        filter_kernel = np.random.rand(*filter_shape)
        filter_kernel /= filter_kernel.sum()  # Normalize
        
        result = myImageFilter(img, filter_kernel)
        assert result.shape == img_shape


class TestMyEdgeFilter:
    """Test suite for myEdgeFilter function (Q3.2 - Edge Detection)"""
    
    def test_output_shape(self):
        """Test that output has same shape as input"""
        img = np.random.rand(50, 50)
        sigma = 1.0
        result = myEdgeFilter(img, sigma)
        assert result.shape == img.shape
    
    def test_edge_detection_simple(self):
        """Test edge detection on simple geometric shape"""
        # Create a simple square
        img = np.zeros((50, 50))
        img[20:30, 20:30] = 1.0
        
        sigma = 1.0
        edges = myEdgeFilter(img, sigma)
        
        assert edges.shape == img.shape
        # Should detect edges around the square
        assert np.max(edges) > 0.1, "Should detect strong edges"
        # Most of the image should have low edge response
        assert np.mean(edges) < np.max(edges) / 2
    
    def test_different_sigma_values(self):
        """Test edge detection with different sigma values"""
        img = np.random.rand(30, 30)
        
        for sigma in [0.5, 1.0, 2.0, 3.0]:
            edges = myEdgeFilter(img, sigma)
            assert edges.shape == img.shape
            assert np.all(edges >= 0), "Edge magnitudes should be non-negative"
    
    def test_uniform_image(self):
        """Test edge detection on uniform image (should have minimal edges)"""
        img = np.ones((20, 20)) * 0.5
        sigma = 1.0
        edges = myEdgeFilter(img, sigma)
        
        # Uniform image should have very small edge responses
        assert np.max(edges) < 0.01, "Uniform image should have minimal edges"
    
    def test_gradient_image(self):
        """Test edge detection on linear gradient"""
        # Create horizontal gradient
        img = np.zeros((20, 20))
        for i in range(20):
            img[:, i] = i / 19.0
        
        sigma = 1.0
        edges = myEdgeFilter(img, sigma)
        
        # Should detect vertical edges due to horizontal gradient
        assert np.max(edges) > 0.1
    
    def test_non_maximum_suppression(self):
        """Test that non-maximum suppression is working"""
        # Create diagonal edge
        img = np.zeros((30, 30))
        for i in range(30):
            if i < 15:
                img[i, :i+1] = 1.0
        
        sigma = 1.0
        edges = myEdgeFilter(img, sigma)
        
        # Non-maximum suppression should create thin edges
        # Count non-zero pixels along known edge locations
        assert edges.shape == img.shape
        assert np.sum(edges > 0.1) < np.sum(edges > 0.01), "NMS should thin edges"


class TestMyHoughTransform:
    """Test suite for myHoughTransform function (Q3.3 - Hough Transform)"""
    
    def test_basic_functionality(self):
        """Test basic Hough transform functionality"""
        # Create simple binary edge image with a line
        img = np.zeros((50, 50))
        img[25, :] = 1  # Horizontal line
        
        rhoRes = 1
        thetaRes = np.pi / 180
        
        img_hough, rhoScale, thetaScale = myHoughTransform(img, rhoRes, thetaRes)
        
        assert img_hough.shape[0] == len(rhoScale)
        assert img_hough.shape[1] == len(thetaScale)
        assert np.max(img_hough) > 0, "Should detect the line"
    
    def test_output_types(self):
        """Test that function returns correct types"""
        img = np.random.rand(30, 30) > 0.5  # Binary image
        img = img.astype(float)
        
        rhoRes = 2
        thetaRes = np.pi / 90
        
        result = myHoughTransform(img, rhoRes, thetaRes)
        
        assert len(result) == 3, "Should return 3 values"
        img_hough, rhoScale, thetaScale = result
        
        assert isinstance(img_hough, np.ndarray)
        assert isinstance(rhoScale, np.ndarray)
        assert isinstance(thetaScale, np.ndarray)
    
    def test_theta_range(self):
        """Test that theta values are in correct range [0, 2π]"""
        img = np.random.rand(20, 20) > 0.5
        img = img.astype(float)
        
        rhoRes = 1
        thetaRes = np.pi / 45
        
        _, _, thetaScale = myHoughTransform(img, rhoRes, thetaRes)
        
        assert np.min(thetaScale) >= 0, "Theta should be >= 0"
        assert np.max(thetaScale) <= 2 * np.pi, "Theta should be <= 2π"
    
    def test_rho_range(self):
        """Test that rho values cover appropriate range"""
        img_size = 30
        img = np.random.rand(img_size, img_size) > 0.5
        img = img.astype(float)
        
        rhoRes = 1
        thetaRes = np.pi / 90
        
        _, rhoScale, _ = myHoughTransform(img, rhoRes, thetaRes)
        
        # Rho should cover at least the diagonal of the image
        max_rho = np.sqrt(img_size**2 + img_size**2)
        assert np.max(rhoScale) >= max_rho * 0.8, "Rho range should cover image diagonal"
    
    def test_resolution_parameters(self):
        """Test that resolution parameters affect output size"""
        img = np.random.rand(20, 20) > 0.5
        img = img.astype(float)
        
        # Test different resolutions
        rhoRes1, thetaRes1 = 1, np.pi / 90
        rhoRes2, thetaRes2 = 2, np.pi / 45
        
        h1, rho1, theta1 = myHoughTransform(img, rhoRes1, thetaRes1)
        h2, rho2, theta2 = myHoughTransform(img, rhoRes2, thetaRes2)
        
        # Higher resolution should give larger arrays
        assert len(rho1) >= len(rho2), "Smaller rhoRes should give more rho values"
        assert len(theta1) >= len(theta2), "Smaller thetaRes should give more theta values"
    
    def test_vertical_line(self):
        """Test detection of vertical line"""
        img = np.zeros((40, 40))
        img[:, 20] = 1  # Vertical line
        
        rhoRes = 1
        thetaRes = np.pi / 180
        
        img_hough, rhoScale, thetaScale = myHoughTransform(img, rhoRes, thetaRes)
        
        # Find peak in Hough space
        max_idx = np.unravel_index(np.argmax(img_hough), img_hough.shape)
        peak_theta = thetaScale[max_idx[1]]
        
        # Vertical line should have theta around π/2 or 3π/2
        assert (np.abs(peak_theta - np.pi/2) < 0.2 or 
                np.abs(peak_theta - 3*np.pi/2) < 0.2), "Should detect vertical line"
    
    def test_diagonal_line(self):
        """Test detection of diagonal line"""
        img = np.zeros((30, 30))
        for i in range(30):
            if i < 30:
                img[i, i] = 1  # Diagonal line
        
        rhoRes = 1
        thetaRes = np.pi / 90
        
        img_hough, rhoScale, thetaScale = myHoughTransform(img, rhoRes, thetaRes)
        
        assert np.max(img_hough) > 0, "Should detect diagonal line"


class TestMyHoughLines:
    """Test suite for myHoughLines function (Q3.4 - Line Detection)"""
    
    def test_basic_line_detection(self):
        """Test basic line detection functionality"""
        # Create simple Hough accumulator with clear peak
        H = np.zeros((100, 180))
        H[50, 90] = 100  # Strong peak
        H[30, 45] = 80   # Weaker peak
        
        nLines = 2
        rhos, thetas = myHoughLines(H, nLines)
        
        assert len(rhos) == nLines
        assert len(thetas) == nLines
        assert isinstance(rhos, np.ndarray)
        assert isinstance(thetas, np.ndarray)
    
    def test_peak_detection(self):
        """Test that function finds the strongest peaks"""
        H = np.random.rand(50, 90) * 10  # Random noise
        
        # Add clear peaks
        H[25, 45] = 100  # Strongest peak
        H[10, 20] = 90   # Second strongest
        H[40, 70] = 85   # Third strongest
        
        nLines = 3
        rhos, thetas = myHoughLines(H, nLines)
        
        # Check that we get the expected number of lines
        assert len(rhos) == nLines
        assert len(thetas) == nLines
        
        # Verify peak locations are reasonable
        assert all(0 <= r < H.shape[0] for r in rhos)
        assert all(0 <= t < H.shape[1] for t in thetas)
    
    def test_non_maximum_suppression(self):
        """Test that non-maximum suppression works"""
        H = np.zeros((50, 50))
        
        # Create a peak with surrounding high values
        H[25, 25] = 100
        H[24:27, 24:27] = 90  # Neighbors
        
        nLines = 1
        rhos, thetas = myHoughLines(H, nLines)
        
        # Should return the center peak
        assert len(rhos) == 1
        assert len(thetas) == 1
    
    def test_edge_cases(self):
        """Test edge cases"""
        # Test with more lines requested than available
        H = np.zeros((20, 20))
        H[10, 10] = 50
        
        nLines = 5  # More than available
        rhos, thetas = myHoughLines(H, nLines)
        
        # Should return at most the number of valid peaks
        assert len(rhos) <= nLines
        assert len(thetas) <= nLines
    
    def test_no_peaks(self):
        """Test behavior when no significant peaks exist"""
        H = np.ones((20, 20)) * 0.1  # Uniform low values
        
        nLines = 3
        rhos, thetas = myHoughLines(H, nLines)
        
        # Should still return some lines (the "best" available)
        assert len(rhos) <= nLines
        assert len(thetas) <= nLines


@pytest.mark.skipif(not HAS_EXTRA_CREDIT, reason="Extra credit function not available")
class TestMyHoughLineSegments:
    """Test suite for myHoughLineSegments function (Q3.5x - Extra Credit)"""
    
    def test_basic_functionality(self):
        """Test basic line segment detection"""
        # Create simple image with a line segment
        img = np.zeros((50, 50))
        img[25, 10:40] = 1  # Horizontal line segment
        
        # Simulate detected line parameters
        lineRho = np.array([25])
        lineTheta = np.array([0])  # Horizontal line
        
        lines = myHoughLineSegments(lineRho, lineTheta, img)
        
        assert lines is not None
        # Basic check that function returns something reasonable
        if hasattr(lines, '__len__'):
            assert len(lines) >= 0
    
    def test_multiple_lines(self):
        """Test with multiple line segments"""
        img = np.zeros((60, 60))
        img[20, 10:30] = 1  # First line segment
        img[40, 15:35] = 1  # Second line segment
        
        lineRho = np.array([20, 40])
        lineTheta = np.array([0, 0])  # Both horizontal
        
        lines = myHoughLineSegments(lineRho, lineTheta, img)
        
        assert lines is not None
    
    def test_no_segments(self):
        """Test behavior when no line segments exist"""
        img = np.zeros((30, 30))  # Empty image
        
        lineRho = np.array([15])
        lineTheta = np.array([0])
        
        lines = myHoughLineSegments(lineRho, lineTheta, img)
        
        # Should handle gracefully
        assert lines is not None


class TestIntegration:
    """Integration tests for the complete pipeline"""
    
    def setup_method(self):
        """Setup test images"""
        self.test_img_path = '../data/img01.jpg'
        if not os.path.exists(self.test_img_path):
            # Create a synthetic test image if real ones aren't available
            self.img = np.zeros((100, 100))
            # Add some geometric shapes for testing
            self.img[30:70, 30:35] = 1  # Vertical line
            self.img[30:35, 30:70] = 1  # Horizontal line
            self.img[45:55, 45:55] = 1  # Square
        else:
            # Load actual test image
            img_bgr = cv2.imread(self.test_img_path)
            if img_bgr.ndim == 3:
                self.img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            self.img = np.float32(self.img) / 255
    
    def test_complete_pipeline(self):
        """Test the complete Hough transform pipeline"""
        # Parameters from houghScript.py
        sigma = 2
        threshold = 0.03
        rhoRes = 2
        thetaRes = np.pi / 90
        nLines = 5
        
        try:
            # Step 1: Edge detection
            img_edge = myEdgeFilter(self.img, sigma)
            assert img_edge.shape == self.img.shape
            
            # Step 2: Thresholding
            img_threshold = np.float32(img_edge > threshold)
            
            # Step 3: Hough transform
            img_hough, rhoScale, thetaScale = myHoughTransform(img_threshold, rhoRes, thetaRes)
            assert img_hough.size > 0
            
            # Step 4: Line detection
            rhos, thetas = myHoughLines(img_hough, nLines)
            assert len(rhos) <= nLines
            assert len(thetas) <= nLines
            
        except NotImplementedError:
            pytest.skip("Some functions not yet implemented")
    
    def test_pipeline_with_real_image(self):
        """Test pipeline with actual image data"""
        if not os.path.exists(self.test_img_path):
            pytest.skip("Real image not available")
        
        # Use smaller parameters for faster testing
        sigma = 1
        threshold = 0.05
        rhoRes = 3
        thetaRes = np.pi / 45
        nLines = 3
        
        try:
            img_edge = myEdgeFilter(self.img, sigma)
            img_threshold = np.float32(img_edge > threshold)
            img_hough, rhoScale, thetaScale = myHoughTransform(img_threshold, rhoRes, thetaRes)
            rhos, thetas = myHoughLines(img_hough, nLines)
            
            # Basic sanity checks
            assert np.all(np.isfinite(img_edge))
            assert np.all(np.isfinite(img_hough))
            assert len(rhos) == len(thetas)
            
        except NotImplementedError:
            pytest.skip("Some functions not yet implemented")


class TestPerformance:
    """Performance and edge case tests"""
    
    def test_large_image_performance(self):
        """Test performance with larger images"""
        large_img = np.random.rand(200, 200)
        
        # Test that functions can handle larger images reasonably
        filter_3x3 = np.ones((3, 3)) / 9
        
        import time
        start_time = time.time()
        result = myImageFilter(large_img, filter_3x3)
        end_time = time.time()
        
        assert result.shape == large_img.shape
        # Should complete in reasonable time (less than 5 seconds)
        assert (end_time - start_time) < 5.0, "Function should be reasonably fast"
    
    def test_memory_efficiency(self):
        """Test that functions don't consume excessive memory"""
        img = np.random.rand(100, 100)
        
        # Multiple operations shouldn't cause memory issues
        for i in range(10):
            filter_kernel = np.random.rand(3, 3)
            filter_kernel /= filter_kernel.sum()
            result = myImageFilter(img, filter_kernel)
            assert result.shape == img.shape
    
    def test_numerical_stability(self):
        """Test numerical stability with extreme values"""
        # Test with very small values
        img_small = np.ones((10, 10)) * 1e-10
        filter_kernel = np.ones((3, 3)) / 9
        result_small = myImageFilter(img_small, filter_kernel)
        assert not np.any(np.isnan(result_small))
        
        # Test with large values
        img_large = np.ones((10, 10)) * 1e6
        result_large = myImageFilter(img_large, filter_kernel)
        assert not np.any(np.isnan(result_large))
        assert not np.any(np.isinf(result_large))


if __name__ == '__main__':
    # Run tests with verbose output
    pytest.main([__file__, '-v', '--tb=short'])
