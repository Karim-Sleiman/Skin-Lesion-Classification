import matplotlib.pyplot as plt
import numpy as np
import cv2

from scipy.stats import skew, kurtosis
import matplotlib.pyplot as plt
import numpy as np
import cv2
from scipy.stats import skew
from PIL import Image
from skimage.filters import gabor
from skimage.util import img_as_ubyte
from skimage.feature import local_binary_pattern, hog, graycomatrix, graycoprops
from skimage.feature import graycomatrix
from skimage.color import rgb2gray
from skimage.feature import local_binary_pattern
from skimage.filters import gabor_kernel
from skimage import data, filters, color
from skimage.transform import radon
import pywt
from skimage.transform import rescale

def Entropy(img):
    E = []
    for i in range(3):
        channel = img[:,:,i]
        n, bins = np.histogram(channel.ravel(), bins=256, range=[0, 256])
        e = 0
        total = channel.size
        for count in n:
            if count> 0:
                e += (count/total)*np.log2(count/total)
        E.append(-e)
    E = np.array(E).flatten()
    return E

def StdBGR(image):
    u, stddev = cv2.meanStdDev(image)
    stddev = np.array(stddev).flatten()
    return stddev

def contrast_entropy(img):
    contr_entr_features = []
    stds = StdBGR(img)
    entrs = Entropy(img)
    Add = stds + entrs
    Mult = stds * entrs
    contr_entr_features.append(entrs)
    contr_entr_features.append(stds)
    contr_entr_features.append(Add)
    contr_entr_features.append(Mult)   
    return np.array(contr_entr_features).flatten()

def calculate_kurtosis(img):
    B, G, R = cv2.split(img)

    kurtosis_B = kurtosis(B.ravel(), fisher=True)
    kurtosis_G = kurtosis(G.ravel(), fisher=True)
    kurtosis_R = kurtosis(R.ravel(), fisher=True)

    kurtosis_features = [kurtosis_B, kurtosis_G, kurtosis_R]
    
    return kurtosis_features # 3 feature vectors

def calculate_lbp(image, scales=[1.0, 0.5, 0.25], P=8, R=1):
    gray_image = rgb2gray(image)
    gray_image = img_as_ubyte(gray_image)
    multi_res_hist = []

    for scale in scales:
        scaled_image = rescale(gray_image, scale, anti_aliasing=True, mode='reflect')
        scaled_image = img_as_ubyte(scaled_image)
        lbp = local_binary_pattern(scaled_image, P=P, R=R, method='uniform')
        hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, P * (P - 1) + 3), density=True)
        hist /= (hist.sum() + 1e-6)
        multi_res_hist.extend(hist)

    return np.array(multi_res_hist)

def calculate_hog(image):
    image=rgb2gray(image)
    image = np.asarray(image)
    features = hog(image, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), transform_sqrt=True, block_norm="L2-Hys", visualize=False)
    return np.array(features)

def calculate_glcm(images):
    image = (images[0] * 255).astype(np.uint8)
    distances = [1]
    angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    features = []
    props = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']
    
    for angle in angles:
        glcm = graycomatrix(image, distances, [angle], symmetric=True, normed=True)
        for prop in props:
            feature = graycoprops(glcm, prop)
            features.extend(feature.flatten())
    
    return np.array(features)

def calculate_gabor(image):
    image = np.asarray(image)
    frequencies = [0.1, 0.2, 0.3, 0.4, 0.5]
    image_features = []
    for frequency in frequencies:
        filt_real, filt_imag = gabor(image[0], frequency)
        image_features.append(filt_real.mean())
        image_features.append(filt_real.var())
        image_features.append(filt_imag.mean())
        image_features.append(filt_imag.var())
    return np.array(image_features)

def color_features(image):
    # BGR mean
    blue_mean = np.mean(image[:, :, 0])
    green_mean = np.mean(image[:, :, 1])
    red_mean = np.mean(image[:, :, 2])
    
    # BGR std
    blue_std = np.std(image[:, :, 0])
    green_std = np.std(image[:, :, 1])
    red_std = np.std(image[:, :, 2])
    
    # BGR skewness
    blue_skew = skew(image[:, :, 0].ravel())
    green_skew = skew(image[:, :, 1].ravel())
    red_skew = skew(image[:, :, 2].ravel())
    
    # LAB mean
    lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_mean = np.mean(lab_image[:, :, 0])
    a_mean = np.mean(lab_image[:, :, 1])
    b_mean = np.mean(lab_image[:, :, 2])
    
    # LAB std
    l_std = np.std(lab_image[:, :, 0])
    a_std = np.std(lab_image[:, :, 1])
    b_std = np.std(lab_image[:, :, 2])
    
    # LAB skewness
    l_skew = skew(lab_image[:, :, 0].ravel())
    a_skew = skew(lab_image[:, :, 1].ravel())
    b_skew = skew(lab_image[:, :, 2].ravel())
    
    # HSV mean
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h_mean = np.mean(hsv_image[:, :, 0])
    s_mean = np.mean(hsv_image[:, :, 1])
    v_mean = np.mean(hsv_image[:, :, 2])
    
    # HSV std
    h_std = np.std(hsv_image[:, :, 0])
    s_std = np.std(hsv_image[:, :, 1])
    v_std = np.std(hsv_image[:, :, 2])
    
    # HSV skewness
    h_skew = skew(hsv_image[:, :, 0].ravel())
    s_skew = skew(hsv_image[:, :, 1].ravel())
    v_skew = skew(hsv_image[:, :, 2].ravel())
    
    # Chromacity
    chromacity = s_mean / (v_mean + 1e-6)
    
    return (blue_mean, green_mean, red_mean, blue_std, green_std, red_std, blue_skew, green_skew, red_skew, 
            l_mean, a_mean, b_mean, l_std, a_std, b_std, l_skew, a_skew, b_skew, 
            h_mean, s_mean, v_mean, h_std, s_std, v_std, h_skew, s_skew, v_skew, 
            chromacity)


def histogram_color_features(image):
    # Split the image into its three color channels (BGR in OpenCV)
    blue_channel, green_channel, red_channel = cv2.split(image)
    
    # Define the number of bins for the histograms
    bins = 256
    
    # Compute histograms for each channel
    blue_hist = cv2.calcHist([blue_channel], [0], None, [bins], [0, 256]).flatten()
    green_hist = cv2.calcHist([green_channel], [0], None, [bins], [0, 256]).flatten()
    red_hist = cv2.calcHist([red_channel], [0], None, [bins], [0, 256]).flatten()

    # Normalize histograms
    blue_hist /= np.sum(blue_hist)
    green_hist /= np.sum(green_hist)
    red_hist /= np.sum(red_hist)
    
    # Calculate statistical measures for each histogram
    def histogram_stats(hist):
        peak_position = np.argmax(hist)  # Position of the peak
        bin_count = hist[peak_position]  # Count at the peak position
        mean = np.mean(hist)
        var = np.var(hist)
        skewness = skew(hist)
        kurt = kurtosis(hist)
        return [peak_position, bin_count, mean, var, skewness, kurt]
    
    # Extract features from each channel's histogram
    blue_features = histogram_stats(blue_hist)
    green_features = histogram_stats(green_hist)
    red_features = histogram_stats(red_hist)
    
    # Concatenate all features into a single feature vector
    feature_vector = np.array(blue_features + green_features + red_features).flatten()
    
    return feature_vector

def dft_features(image):
    # Convert the image to grayscale
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Perform the Discrete Fourier Transform
    dft = np.fft.fft2(gray_image)
    dft_shift = np.fft.fftshift(dft)  # Shift zero frequency to center
    
    # Extract magnitude and phase
    magnitude = np.abs(dft_shift)
    phase = np.angle(dft_shift)
    
    # Calculate statistical features from the magnitude and phase
    magnitude_mean = np.mean(magnitude)
    magnitude_variance = np.var(magnitude)
    phase_mean = np.mean(phase)
    phase_variance = np.var(phase)
    
    return np.array([magnitude_mean, magnitude_variance, phase_mean, phase_variance])


def radon_features(image):

    angles=np.linspace(0., 180., max(image.shape), endpoint=False)
    
    # Convert to grayscale
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Compute Radon transform for a set of angles
    sinogram = radon(gray_image, theta=angles, circle=True)
    
    # Extract statistical features from the Radon transform (sinogram)
    radon_mean = np.mean(sinogram)
    radon_variance = np.var(sinogram)
    radon_skewness = skew(sinogram.ravel())
    radon_kurtosis = kurtosis(sinogram.ravel())
    
    return np.array([radon_mean, radon_variance, radon_skewness, radon_kurtosis])

def wavelet_features(image, wavelet='haar'):
    # Split the image into color channels
    blue_channel, green_channel, red_channel = cv2.split(image)
    
    def extract_wavelet_coeffs(channel):
        # Perform a single level 2D Discrete Wavelet Transform
        coeffs = pywt.dwt2(channel, wavelet)
        cA, (cH, cV, cD) = coeffs  # Approximation, Horizontal, Vertical, Diagonal

        # Calculate statistics for each set of coefficients
        features = []
        for coef in [cA, cH, cV, cD]:
            features.append(np.mean(coef))
            features.append(np.var(coef))
            features.append(skew(coef.ravel()))
            features.append(kurtosis(coef.ravel()))
        return features

    # Extract features from each color channel
    blue_features = extract_wavelet_coeffs(blue_channel)
    green_features = extract_wavelet_coeffs(green_channel)
    red_features = extract_wavelet_coeffs(red_channel)
    
    # Combine features from all channels
    wavelet_feature_vector = np.array(blue_features + green_features + red_features).flatten()
    
    return wavelet_feature_vector

