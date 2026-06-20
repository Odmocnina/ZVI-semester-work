# Image Filtering GUI

This project is a graphical desktop application written in Python that allows users to interactively apply various types of image filters. The application supports both **spatial** and **frequency** filtering and can process single images as well as image sequences. In the app there is a implmentation of image filters mine and from library for comparison.

Done for KIV/ZVI (Processing visual information) (2024/2025) ZCU/FAV.

@Author: Michael Hladky

## ✨ Main Features

* **Spatial Filtering**:
  * **Linear filters**: Define custom convolution matrices of any odd size (via a built-in matrix editor) and apply them with an adjustable divisor. Includes presets like Gaussian blur, Laplace filter, cross filter, and more.
  * **Nonlinear filters**: Apply statistical filters (Median, Minimum, Maximum, Mean, Mode) over a defined pixel neighborhood.
* **Frequency Filtering (FFT/DFT)**:
  * Implementation of Low-pass and High-pass filters.
  * Option to choose between highly optimized computation using the OpenCV library and a **custom manual implementation** of the Discrete/Fast Fourier Transform (ideal for understanding FFT principles).
* **Image Sequence**:
  * A tool for blending (averaging) multiple images into one, commonly used for noise reduction in photography.
* **Color Space Support**:
  * All operations can be toggled to apply either to grayscale images or independently to individual channels of full-color (RGB) images.
* **Easy Import / Export**:
  * Simple loading of JPG, PNG, and BMP formats with the ability to instantly download/save the resulting filtered image.

---

## ⚙️ Requirements and Dependencies

To run the application, you need Python 3 installed along with the following external libraries for image processing and mathematical operations:

```bash
pip install numpy opencv-python Pillow
```

## 🚀 How to Run

You can start the application simply by calling the main script from the command line:

```bash
python start.py
```

---

## 📂 Project Structure

The code is logically divided into several modules, separating the user interface logic from the actual mathematics:

* **`start.py`**
  The entry point of the application. Initializes the main GUI window and starts the event loop (`mainloop`).
* **`filter_gui.py`**
  The main user interface. Contains the `FilterGUI` class, which handles rendering controls, displaying original and edited images, switching contexts based on the selected domain, and passing arguments to filtering methods.
* **`matrix_editor.py`**
  A module for interactive design of convolution matrices. Opens a sub-window that allows the user to create a matrix of arbitrary size, enter custom weight values, or quickly choose from popular preset filters.
* **`image_filters.py`**
  The core of the image processing. Contains all mathematical and convolution functions, such as:
  * `matrix_filter_linear` / `matrix_filter_nonlinear` for the spatial domain.
  * `apply_frequency_filter_lib` and its derivatives for fast filtering via OpenCV.
  * `apply_frequency_filter_manual_fft` and manual functions `manual_fft2d` / `manual_dft2d` demonstrating the algorithm's functionality completely without external libraries.
  * `combine_picures` and sequential blending for the *Image sequence* mode.