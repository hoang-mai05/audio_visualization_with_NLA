# This File Defines the implementation of Short-Time Fourier Transform 
import librosa
import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
import librosa.display as ld
import os

import IPython.display as ipd

def stft_fft(audio, window_size = None, hopsize= 512, window = 'hamming', fft_size = 512):
    """ For each time frame, extract a windowed segment of the signal, zero-pad 
        it, apply a window function, compute its Fourier transform, and store 
        the positive frequency components.

    Args: 
        audio:       sample audio utilized for testing (1D Array)
        window_size: length of our window
        hopesize:    number of samples between each successive Fast Fourier Transform
        window:      Type of Function that best reduces spectral leakage
        fft_size:    FFT Size
    Returns:
        2D Matrix  (N x F) where F is the number of frequency bins we have, N is the number of time steps

    """
    total_samples = audio.shape[0]

    if window_size == None:
        window_size = fft_size
    
    # If no Hopesize is specified, default to 75% overlap between successive frames! #
    if hopsize == None:
        hopsize = int(fft_size / 4)  
    
    # This creates w[n], n = 0,..., N - 1
    window_fn = sp.signal.get_window(window, Nx=window_size)
    start_index = 0 - hopsize
    end_index = window_size - hopsize

    stft = []

    # Sliding window loop (note that the function above is sliding the signal, but we obtain the same thing!)
    while start_index + hopsize <= total_samples - window_size:
        start_index += hopsize
        end_index += hopsize

        # x_window = x[n + mH] - Extract a local Frame
        x_window = audio[start_index:end_index]

        # Apply Window Function First
        windowed_segment = x_window * window_fn
        
        # Zero Pad Windowed Segment to match fft_size
        diff = fft_size - window_size
        if diff > 0:
            pad_left = diff // 2
            pad_right = diff - pad_left
            windowed_segment = np.pad(windowed_segment, (pad_left, pad_right))

        # FFT computation 
        """ The negative frequency half is a complex conjugate mirror of the positive half, 
            meaning no unique information is lost by discarding it, allowing for increased 
            computational efficiency and halved memory usage. Hence, fft_size / 2"""
        dft_window = np.fft.fft(windowed_segment)[:int(fft_size // 2) + 1]
        stft.append(dft_window)

    return np.array(stft).T