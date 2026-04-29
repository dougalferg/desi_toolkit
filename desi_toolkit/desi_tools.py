# desi_toolkit/desi_tools.py

import numpy as np
import pyimzml
from pyimzml.ImzMLParser import ImzMLParser
from skimage.filters import threshold_otsu

import matplotlib.pyplot as plt
from skimage.transform import estimate_transform, warp, resize

import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage import segmentation
import tifffile
from tqdm import tqdm  # optional progress bar




def test_function_start():
    """
    checking to see if this works
    """
    print ("calling the function works")



def read_desi(txtfilename: str):

    # Read in the mass data
    mass = np.genfromtxt(
        txtfilename, delimiter="\t", skip_header=3, dtype=np.float32, max_rows=1
    )
    mass = mass[3:]

    # Read in the data block, including the x and y coordinates
    data = np.genfromtxt(txtfilename, delimiter="\t", skip_header=4, dtype=np.float32)

    # Determine the x and y coordinates (in micrometers?) and the number of pixels
    xpositions = data[:, 1]
    ypositions = data[:, 2]
    xpixels = np.unique(xpositions).shape[0]
    ypixels = np.unique(ypositions).shape[0]

    # Remove the x/y coordinates from the data block and convert to integers
    data = data[:, 3:-2]
    data.astype(np.int32)

    # Sort the data into increasing mass
    sorted = mass.argsort()
    mass = mass[sorted]
    data = data[:, sorted]
    data = tic_normalize(data)

    # Calculate the total ion spectrum
    totalspectrum = np.sum(data, 0)

    # Reshape the data into a hypercube
    data = data.reshape(ypixels, xpixels, -1)

    # Calculate the total ion image
    totalimage = np.sum(data, 2)

    # # Plot total ion spectrum and total ion image
    # plt.stem(mass,totalspectrum, markerfmt=" ")
    # plt.show()

    # plt.imshow(totalimage)
    # plt.show()
    
    dict_to_return = {'data': data,
                      'totalimage': totalimage, 
                      'xpositions': xpositions, 
                      'ypositions': ypositions, 
                      'xpixels': xpixels, 
                      'ypixels': ypixels,
                      'totalspectrum': totalspectrum,
                      'totalimage': totalimage,
                      'mass': mass      
        }
    
    return dict_to_return 



def tic_normalize(data_matrix):
    """
    Performs Total Ion Current (TIC) normalization on a 2D mass spectrometry array.
    Assumes rows are individual pixels (spectra) and columns are m/z intensities.
    """
    print("Applying TIC Normalization...")
    
    # 1. Calculate the total intensity sum (TIC) for each pixel.
    # keepdims=True keeps the result as a column vector so we can divide the 2D matrix by it.
    pixel_tics = np.nansum(data_matrix, axis=1, keepdims=True)
    
    # 2. Prevent division by zero for pixels that are completely blank/empty.
    # We temporarily change 0s to 1s. (0 divided by 1 is still 0, so the data remains correct).
    pixel_tics[pixel_tics == 0] = 1 
    
    # 3. Divide each pixel's spectrum by its TIC
    normalized_data = data_matrix / pixel_tics
    
    # 4. Scale the data back to a readable intensity range.
    # By multiplying by the median TIC of the whole image, your peak intensities 
    # remain in the 10^4 to 10^9 range rather than becoming fractions like 0.0001.
    valid_tics = pixel_tics[pixel_tics > 1]
    if len(valid_tics) > 0:
        median_tic = np.median(valid_tics)
        normalized_data = normalized_data * median_tic
        
    print("TIC Normalization complete.")
    return normalized_data






def get_ion_image(imz, coords, ref_mz, tol):
    # Precompute coordinate ranges
    x_max = max(c[0] for c in coords)
    y_max = max(c[1] for c in coords)
    ion_image = np.zeros((y_max, x_max), dtype=np.float32)

    # Vectorized loop (fast, no repeated attribute lookup)
    for idx, (x, y, _) in enumerate(tqdm(coords, desc=f"Extracting m/z {ref_mz}")):
        mzs, intensities = imz.getspectrum(idx)
        
        # Use np.searchsorted for efficient range lookup
        i1 = np.searchsorted(mzs, ref_mz - tol)
        i2 = np.searchsorted(mzs, ref_mz + tol)
        
        if i1 < i2:  # valid range found
            ion_image[y-1, x-1] = np.sum(intensities[i1:i2])
    
    return ion_image
    
  
# --- Step 3: Function to extract TIC-normalized + masked ion images ---
def get_norm_masked_images(imz, coords, mz_list, tol, mask):
    cube = np.zeros((len(mz_list), y_max, x_max))  # [n_mz, height, width]
    
    for idx, (x,y,_) in enumerate(coords):
        mzs, intensities = imz.getspectrum(idx)
        tic = intensities.sum()
        
        for i, mz_value in enumerate(mz_list):
            sel = (mzs > mz_value - tol) & (mzs < mz_value + tol)
            ion_intensity = intensities[sel].sum() if sel.any() else 0
            norm_intensity = ion_intensity / tic if tic > 0 else 0
            cube[i, y-1, x-1] = norm_intensity

    # Apply tissue mask to all images
    masked_cube = cube * mask[np.newaxis, :, :]
    return masked_cube




def pick_top_peaks(imz, num_peaks=1000):
    """
    Compute the average spectrum from an imzML file and pick the top N peaks.

    Parameters
    ----------
    imz : ImzMLParser object
        The loaded DESI dataset.
    num_peaks : int, optional (default=1000)
        Number of top peaks to select.

    Returns
    -------
    picked_mz : np.ndarray
        Array of m/z values for the top peaks (sorted by m/z).
    picked_int : np.ndarray
        Corresponding summed intensities for those peaks.
    """
    
    # --- Compute average spectrum across all pixels ---
    mz_dict = {}
    for idx in range(len(imz.coordinates)):
        mzs, intensities = imz.getspectrum(idx)
        for m, inten in zip(mzs, intensities):
            mz_dict[m] = mz_dict.get(m, 0) + inten

    # Convert to numpy arrays
    all_mz = np.array(list(mz_dict.keys()))
    all_int = np.array(list(mz_dict.values()))

    # --- Pick top N peaks ---
    top_idx = np.argsort(all_int)[-num_peaks:]   # indices of top peaks
    picked_mz = all_mz[top_idx]
    picked_int = all_int[top_idx]

    # --- Sort by m/z ---
    order = np.argsort(picked_mz)
    picked_mz = picked_mz[order]
    picked_int = picked_int[order]

    return picked_mz, picked_int




def process_desi_dataset(imz, ref_mz, tol=0.2, num_peaks=1000, mask_invert=False):
    """
    Complete DESI preprocessing pipeline:
    - Computes average spectrum and selects top peaks
    - Builds a tissue mask from a reference m/z
    - Creates a TIC-normalized, masked DESI datacube

    Parameters
    ----------
    imz : ImzMLParser object
        The loaded DESI dataset.
    ref_mz : float
        Reference m/z used to create the tissue mask.
    tol : float, optional (default=0.2)
        m/z tolerance for integration.
    num_peaks : int, optional (default=1000)
        Number of top peaks to retain.
    mask_invert : bool, optional (default=False)
        If True, invert the tissue mask (useful if Otsu misclassifies background).

    Returns
    -------
    cube : np.ndarray
        3D array [n_peaks, height, width] of normalized and masked data.
    picked_mz : np.ndarray
        Array of selected m/z values.
    tissue_mask : np.ndarray
        2D boolean array marking tissue regions (True = tissue).
    ref_image : np.ndarray
        2D reference ion image used for masking.
    """

    # --- Step 1: Peak picking from average spectrum ---
    mz_dict = {}
    for idx in range(len(imz.coordinates)):
        mzs, intensities = imz.getspectrum(idx)
        for m, inten in zip(mzs, intensities):
            mz_dict[m] = mz_dict.get(m, 0) + inten

    all_mz = np.array(list(mz_dict.keys()))
    all_int = np.array(list(mz_dict.values()))
    top_idx = np.argsort(all_int)[-num_peaks:]
    picked_mz = np.sort(all_mz[top_idx])
    

    # --- Step 2: Build reference ion image and mask ---
    coords = imz.coordinates
    x_max = max(c[0] for c in coords)
    y_max = max(c[1] for c in coords)

    ref_image = np.zeros((y_max, x_max))
    for idx, (x, y, _) in enumerate(coords):
        mzs, intensities = imz.getspectrum(idx)
        sel = (mzs > ref_mz - tol) & (mzs < ref_mz + tol)
        ref_image[y-1, x-1] = intensities[sel].sum() if sel.any() else 0

    thresh = threshold_otsu(ref_image)
    tissue_mask = ref_image < thresh if mask_invert else ref_image > thresh

    # --- Step 3: Build TIC-normalized and masked datacube ---
    cube = np.zeros((len(picked_mz), y_max, x_max))
    for idx, (x, y, _) in enumerate(coords):
        mzs, intensities = imz.getspectrum(idx)
        tic = intensities.sum()
        for i, mz_value in enumerate(picked_mz):
            sel = (mzs > mz_value - tol) & (mzs < mz_value + tol)
            ion_intensity = intensities[sel].sum() if sel.any() else 0
            norm_intensity = ion_intensity / tic if tic > 0 else 0
            cube[i, y-1, x-1] = norm_intensity

    # Apply tissue mask
    cube *= tissue_mask[np.newaxis, :, :]

    return cube, picked_mz, tissue_mask, ref_image




def build_masked_desi_cube(imz, mz_list, ref_mz, tol=0.2, mask_invert=False):
    """
    Build a TIC-normalized and masked DESI datacube using a reference m/z.

    Parameters
    ----------
    imz : ImzMLParser object
        The loaded DESI dataset.
    mz_list : list or np.ndarray
        List of m/z values to extract (e.g., from peak picking).
    ref_mz : float
        Reference m/z used to build the tissue mask.
    tol : float, optional (default=0.2)
        m/z tolerance when selecting intensities.
    mask_invert : bool, optional (default=False)
        If True, inverts the mask (useful if tissue/substrate are swapped).

    Returns
    -------
    cube : np.ndarray
        3D array [n_mz, height, width] of normalized and masked data.
    tissue_mask : np.ndarray
        2D boolean mask indicating tissue regions (True = tissue).
    ref_image : np.ndarray
        2D reference ion image used for masking.
    """
    
    coords = imz.coordinates
    x_max = max(c[0] for c in coords)
    y_max = max(c[1] for c in coords)

    # --- Step 1: Build reference ion image ---
    ref_image = np.zeros((y_max, x_max))
    for idx, (x, y, _) in enumerate(coords):
        mzs, intensities = imz.getspectrum(idx)
        sel = (mzs > ref_mz - tol) & (mzs < ref_mz + tol)
        ref_image[y-1, x-1] = intensities[sel].sum() if sel.any() else 0

    # --- Step 2: Create tissue mask using Otsu threshold ---
    thresh = threshold_otsu(ref_image)
    tissue_mask = ref_image < thresh if mask_invert else ref_image > thresh

    # --- Step 3: Build normalized and masked datacube ---
    cube = np.zeros((len(mz_list), y_max, x_max))
    for idx, (x, y, _) in enumerate(coords):
        mzs, intensities = imz.getspectrum(idx)
        tic = intensities.sum()
        for i, mz_value in enumerate(mz_list):
            sel = (mzs > mz_value - tol) & (mzs < mz_value + tol)
            ion_intensity = intensities[sel].sum() if sel.any() else 0
            norm_intensity = ion_intensity / tic if tic > 0 else 0
            cube[i, y-1, x-1] = norm_intensity

    # Apply mask (True = keep tissue)
    cube *= tissue_mask[np.newaxis, :, :]

    return cube, tissue_mask, ref_image



# --- Build datacube ---
def get_norm_masked_images(imz, coords, mz_list, tol, mask):
    cube = np.zeros((len(mz_list), y_max, x_max))
    
    for idx, (x,y,_) in enumerate(coords):
        mzs, intensities = imz.getspectrum(idx)
        tic = intensities.sum()
        for i, mz_value in enumerate(mz_list):
            sel = (mzs > mz_value - tol) & (mzs < mz_value + tol)
            ion_intensity = intensities[sel].sum() if sel.any() else 0
            norm_intensity = ion_intensity / tic if tic > 0 else 0
            cube[i, y-1, x-1] = norm_intensity
    return cube * mask[np.newaxis, :, :]


def pick_top_peaks(imz, num_peaks=1000):
    """
    Compute the average spectrum across the DESI dataset and pick the top peaks.

    Parameters
    ----------
    imz : ImzMLParser object
        The loaded DESI dataset.
    num_peaks : int, optional (default=1000)
        Number of top peaks to retain.

    Returns
    -------
    picked_mz : np.ndarray
        Sorted array of selected m/z values.
    picked_int : np.ndarray
        Intensities of the selected peaks.
    """

    mz_dict = {}
    for idx in range(len(imz.coordinates)):
        mzs, intensities = imz.getspectrum(idx)
        for m, inten in zip(mzs, intensities):
            mz_dict[m] = mz_dict.get(m, 0) + inten

    all_mz = np.array(list(mz_dict.keys()))
    all_int = np.array(list(mz_dict.values()))

    # Get indices of top peaks
    top_idx = np.argsort(all_int)[-num_peaks:]
    picked_mz = all_mz[top_idx]
    picked_int = all_int[top_idx]

    # Sort by m/z
    order = np.argsort(picked_mz)
    return picked_mz[order], picked_int[order]


def build_masked_desi_cube(imz, mz_list, ref_mz, tol=0.2, mask_invert=False):
    """
    Build a TIC-normalized and masked DESI datacube using a reference m/z.

    Parameters
    ----------
    imz : ImzMLParser object
        The loaded DESI dataset.
    mz_list : list or np.ndarray
        List of m/z values to extract.
    ref_mz : float
        Reference m/z used to create the tissue mask.
    tol : float, optional (default=0.2)
        m/z tolerance for integration.
    mask_invert : bool, optional (default=False)
        If True, invert the tissue mask (useful if Otsu misclassifies background).

    Returns
    -------
    cube : np.ndarray
        3D array [n_mz, height, width] of normalized and masked data.
    tissue_mask : np.ndarray
        2D boolean mask marking tissue regions (True = tissue).
    ref_image : np.ndarray
        2D reference ion image used for masking.
    """

    coords = imz.coordinates
    x_max = max(c[0] for c in coords)
    y_max = max(c[1] for c in coords)

    # --- Step 1: Build reference ion image ---
    ref_image = np.zeros((y_max, x_max))
    for idx, (x, y, _) in enumerate(coords):
        mzs, intensities = imz.getspectrum(idx)
        sel = (mzs > ref_mz - tol) & (mzs < ref_mz + tol)
        ref_image[y-1, x-1] = intensities[sel].sum() if sel.any() else 0

    # --- Step 2: Create tissue mask using Otsu ---
    thresh = threshold_otsu(ref_image)
    tissue_mask = ref_image < thresh if mask_invert else ref_image > thresh

    # --- Step 3: Build TIC-normalized and masked datacube ---
    cube = np.zeros((len(mz_list), y_max, x_max))
    for idx, (x, y, _) in enumerate(coords):
        mzs, intensities = imz.getspectrum(idx)
        tic = intensities.sum()
        for i, mz_value in enumerate(mz_list):
            sel = (mzs > mz_value - tol) & (mzs < mz_value + tol)
            ion_intensity = intensities[sel].sum() if sel.any() else 0
            norm_intensity = ion_intensity / tic if tic > 0 else 0
            cube[i, y-1, x-1] = norm_intensity

    cube *= tissue_mask[np.newaxis, :, :]
    return cube, tissue_mask, ref_image



def identify_desi_cores_and_plot(mask_image, desi_cube, mz_list, min_size, save_root, margin=20, expansion=0, font_size=8):
    """
    Identify individual tissue cores from a DESI mask and save separate cubes for each.
    
    Parameters
    ----------
    mask_image : np.ndarray
        Binary tissue mask (True/1 = tissue, False/0 = background)
    desi_cube : np.ndarray
        3D DESI data cube [n_mz, y, x]
    mz_list : list or np.ndarray
        List of m/z values corresponding to cube channels
    min_size : int
        Minimum core area (pixels) to keep
    save_root : str
        Path to the folder where cores will be saved
    margin : int
        Margin (pixels) around each core
    expansion : int
        Optional mask expansion distance
    font_size : int
        Label font size
    """

    # --- Create save directory ---
    os.makedirs(save_root, exist_ok=True)
    print(f" Save directory created (or already exists): {os.path.abspath(save_root)}")

    # --- Ensure the mask is binary ---
    if mask_image.dtype == bool:
        binary_mask = mask_image.astype(np.uint8) * 255
    else:
        _, binary_mask = cv2.threshold(mask_image, 127, 255, cv2.THRESH_BINARY)

    expanded_masks = segmentation.expand_labels(binary_mask, distance=expansion)

    # --- Identify connected components (cores) ---
    num_labels, labels_im = cv2.connectedComponents(expanded_masks)

    fig, ax = plt.subplots()
    ax.imshow(mask_image, cmap="gray")

    output_coords = []
    grid_counter = 0

    for i in range(1, num_labels):
        core_mask = np.where(labels_im == i, 255, 0).astype(np.uint8)
        contours, _ = cv2.findContours(core_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            continue

        core_area = cv2.contourArea(contours[0])
        if core_area < min_size:
            continue

        # --- Bounding box ---
        x, y, w, h = cv2.boundingRect(contours[0])
        x_margin = max(x - margin, 0)
        y_margin = max(y - margin, 0)
        w_margin = min(w + 2 * margin, mask_image.shape[1] - x_margin)
        h_margin = min(h + 2 * margin, mask_image.shape[0] - y_margin)

        # --- Draw bounding box ---
        rect = plt.Rectangle((x_margin, y_margin), w_margin, h_margin, edgecolor='r', facecolor='none')
        ax.add_patch(rect)
        ax.text(x_margin, y_margin - 10, f'Core {grid_counter}', color='lime', fontsize=font_size)

        # --- Save cropped DESI cube ---
        core_cube = desi_cube[:, y_margin:y_margin+h_margin, x_margin:x_margin+w_margin]
        core_dir = os.path.join(save_root, f"core_{grid_counter:02d}")
        os.makedirs(core_dir, exist_ok=True)

        np.save(os.path.join(core_dir, "desi_cube.npy"), core_cube)
        np.save(os.path.join(core_dir, "mz_values.npy"), mz_list)

        print(f" Saved core {grid_counter} → {core_dir}")

        output_coords.append([x_margin, y_margin, x_margin + w_margin, y_margin + h_margin])
        grid_counter += 1

    plt.axis("off")
    plt.show()

    print(f"\n Finished. {grid_counter} cores saved in: {os.path.abspath(save_root)}")
    return output_coords, fig



def clickon_desi(image_2d, desi_cube, mz_values, ypixel=None, xpixel=None):
    """
    Interactive DESI viewer: click on an ion image to view the spectrum at that pixel.
    
    - Left Click: Adds a spectrum and pin.
    - Right Click: Removes the most recently added spectrum and pin.
    - Shift + Left Click: Clears all and shows only the clicked pixel.
    - Shift + Right Click: Clears everything.
    
    Parameters:
    -----------
    image_2d : 2D numpy array
        Ion image to display for clicking.
    desi_cube : 3D numpy array
        DESI data cube (shape can be [n_mz, y, x] or [y, x, n_mz]).
    mz_values : 1D numpy array
        Array of m/z values for the spectral axis.
    ypixel, xpixel : Optional ints
        Dimensions if the data need reshaping.
    """

    # Ensure cube shape is [y, x, n_mz]
    if desi_cube.shape[0] == len(mz_values):
        desi_cube = np.moveaxis(desi_cube, 0, -1)  # (n_mz, y, x) → (y, x, n_mz)

    # Validate array shapes
    if image_2d.shape != desi_cube.shape[:2]:
        raise ValueError("image_2d must match the first two dimensions of desi_cube")
    if mz_values.ndim != 1 or mz_values.shape[0] != desi_cube.shape[2]:
        raise ValueError("mz_values must match the last dimension of desi_cube")

    # --- Set up figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6))
    fig.suptitle('DESI Ion Image (Left) and Spectrum (Right)')
    ax1.imshow(image_2d, cmap='gray')
    ax1.set_title('Click on the ion image')
    ax2.set_xlabel('m/z')
    ax2.set_ylabel('Normalized Intensity')
    ax2.set_title('Spectra')

    plotted_lines = []
    plotted_pins = []

    def onclick(event):
        if event.inaxes != ax1:
            return

        x, y = int(round(event.xdata)), int(round(event.ydata))
        if not (0 <= y < desi_cube.shape[0] and 0 <= x < desi_cube.shape[1]):
            return

        # Shift + Right Click → Clear all
        if event.key == 'shift' and event.button == 3:
            while plotted_lines:
                plotted_lines.pop().remove()
                plotted_pins.pop().remove()
            ax2.set_title('Spectra')

        # Shift + Left Click → Show only one spectrum
        elif event.key == 'shift' and event.button == 1:
            while plotted_lines:
                plotted_lines.pop().remove()
                plotted_pins.pop().remove()

            spectrum = desi_cube[y, x, :]
            line, = ax2.plot(mz_values, spectrum, label=f'({x},{y})')
            pin_color = line.get_color()
            pin = ax1.scatter(x, y, c=pin_color, edgecolor='white', s=60, zorder=5)
            plotted_lines.append(line)
            plotted_pins.append(pin)
            ax2.set_title(f"Spectrum at ({x},{y})")

        # Left Click → Add a spectrum
        elif event.button == 1:
            spectrum = desi_cube[y, x, :]
            line, = ax2.plot(mz_values, spectrum, label=f'({x},{y})')
            pin_color = line.get_color()
            pin = ax1.scatter(x, y, c=pin_color, edgecolor='white', s=60, zorder=5)
            plotted_lines.append(line)
            plotted_pins.append(pin)
            ax2.set_title(f"{len(plotted_lines)} spectra plotted")

        # Right Click → Remove last spectrum
        elif event.button == 3:
            if plotted_lines:
                plotted_lines.pop().remove()
                plotted_pins.pop().remove()
                ax2.set_title(f"{len(plotted_lines)} spectra plotted" if plotted_lines else "Spectra")

        ax2.relim()
        ax2.autoscale_view()
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect('button_press_event', onclick)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()




def landmark_registration_desi_mz(desi_cube, picked_mz, mz_index, ftir_image,
                                  transform_type="affine",
                                  save_path="correlated_coordinates.csv"):
    """
    Landmark-based registration using a specific DESI m/z image.
    """

    #Extract the ion image 
    if desi_cube.shape[0] == len(picked_mz):
        desi_image = desi_cube[mz_index, :, :]
    else:
        desi_image = desi_cube[:, :, mz_index]

    #Resize DESI
    desi_resized = resize(desi_image, ftir_image.shape, preserve_range=True)

    #Click landmarks in DESI
    num_points = 4
    print(f"\nClick {num_points} points on DESI (m/z={picked_mz[mz_index]:.2f})")
    plt.imshow(desi_resized, cmap='viridis')
    plt.title(f"DESI m/z {picked_mz[mz_index]:.2f}")
    src_points = np.array(plt.ginput(num_points, timeout=0))
    plt.close()

    #Click landmarks in FTIR
    print("\nClick same points on FTIR")
    plt.imshow(ftir_image, cmap='viridis')
    plt.title("FTIR reference")
    dst_points = np.array(plt.ginput(num_points, timeout=0))
    plt.close()

    #Compute transform
    tform = estimate_transform(transform_type, src=src_points, dst=dst_points)

    #Apply transform to full DESI cube
    desi_registered_cube = np.zeros((desi_cube.shape[0], *ftir_image.shape))

    for i in range(desi_cube.shape[0]):
        tmp = resize(desi_cube[i], ftir_image.shape, preserve_range=True)
        desi_registered_cube[i] = warp(tmp, inverse_map=tform.inverse, preserve_range=True)

    #Transform DESI landmark coords into FTIR space
    src_points_registered = tform(src_points)

    #Save correlated coordinates
    correlated_coords = np.hstack([src_points_registered, dst_points])
    header = "DESI_x_reg,DESI_y_reg,FTIR_x,FTIR_y"
    np.savetxt(save_path, correlated_coords, delimiter=",", header=header, comments="")

    print(f"\nSaved correlated coordinates to:\n{save_path}")

    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    axs[0].imshow(desi_resized, cmap='viridis')
    axs[0].set_title("DESI ion image (resized)")
    axs[1].imshow(ftir_image, cmap='viridis')
    axs[1].set_title("FTIR reference")
    axs[2].imshow(ftir_image, cmap='viridis', alpha=0.5)
    axs[2].imshow(desi_registered_cube[mz_index], cmap='viridis', alpha=0.5)
    axs[2].set_title("Overlay (registered)")
    for ax in axs:
        ax.axis('off')
    plt.tight_layout()
    plt.show()

    return desi_registered_cube, tform, src_points, dst_points, src_points_registered




def downsample_ftir_cube(ftir_cube, downscale_factor, interpolation=cv2.INTER_AREA):
    """
    Downsample FTIR cube spatially by a factor using OpenCV.

    Parameters
    ----------
    ftir_cube : np.ndarray
        Shape (num_wavenumbers, y, x)
    downscale_factor : float
        Factor to reduce size (e.g. 2, 4, 5)
    interpolation : cv2 flag
        cv2.INTER_AREA recommended for downsampling

    Returns
    -------
    ftir_down : np.ndarray
        Shape (num_wavenumbers, new_y, new_x)
    """

    n_band, y, x = ftir_cube.shape
    new_y = int(y / downscale_factor)
    new_x = int(x / downscale_factor)

    ftir_down = np.zeros((n_band, new_y, new_x), dtype=ftir_cube.dtype)

    for i in range(n_band):
        ftir_down[i] = cv2.resize(
            ftir_cube[i],
            (new_x, new_y),          # (width, height)
            interpolation=interpolation
        )

    return ftir_down

