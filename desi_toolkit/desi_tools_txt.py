"""
    .. module:: desi_tools
       :platform: Windows

    .. moduleauthor::Anna Zetterström <anna.zetterstrom@manchester.ac.uk>

"""

import os
import cv2

import numpy as np
from scipy.signal import find_peaks
import matplotlib.pyplot as plt
from skimage import segmentation
import matplotlib.patches as patches
from tqdm import tqdm

import tkinter
from tkinter import ttk
from PIL import Image, ImageTk

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr


def test_function_start():
    """
    checking to see if this works
    """
    print ("calling the function works")



def read_desi(txtfilename: str):
    """
    Read in a DESI txt file. 
    Save datacube, mass numbers, x and y pixels/positions, total image and total spectrum in a dictionary 
    """
    #Read the mass data
    mass = np.genfromtxt(txtfilename, delimiter="\t", skip_header=3, dtype=np.float32, max_rows=1)
    
    #Read the data block
    data = np.genfromtxt(txtfilename, delimiter="\t", skip_header=4, dtype=np.float32)
    
    #Extract coordinates
    xpositions = data[:, 1]
    ypositions = data[:, 2]
    xpixels = np.unique(xpositions).shape[0]
    ypixels = np.unique(ypositions).shape[0]
    
    #Drop the 3 metadata columns (Scan, X, Y) from the front of the data
    data = data[:, 3:]
    
    #Dynamically truncate the tails so both arrays match in length
    min_length = min(len(mass), data.shape[1])
    mass = mass[:min_length]
    data = data[:, :min_length]
    
    #Apply integer conversion
    data = data.astype(np.int32)
    
    #Sort the aligned arrays and TIC normalise
    sorted_indices = mass.argsort()
    mass = mass[sorted_indices]
    data = data[:, sorted_indices]
    data = tic_normalize(data)

    #Calculate the total ion spectrum
    totalspectrum = np.sum(data, 0)

    #Reshape the data into a hypercube
    data = data.reshape(ypixels, xpixels, -1)

    #Calculate the total ion image
    totalimage = np.sum(data, 2)

    
    dict_to_return = {'data': data, 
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
    
    #Calculate the total intensity sum (TIC) for each pixel.
    pixel_tics = np.nansum(data_matrix, axis=1, keepdims=True)
    
    #Prevent division by zero for pixels that are completely blank/empty.
    pixel_tics[pixel_tics == 0] = 1 
    
    #Divide each pixel's spectrum by its TIC
    normalized_data = data_matrix / pixel_tics
    
    #Scale the data back to a readable intensity range.
    valid_tics = pixel_tics[pixel_tics > 1]
    if len(valid_tics) > 0:
        median_tic = np.median(valid_tics)
        normalized_data = normalized_data * median_tic
        
    print("TIC Normalization complete.")
    return normalized_data



def peak_pick_desi(desi_dict: dict, top_n: int = 100, prominence: float = None):
    """
    Identifies the top N peaks in a DESI MS imaging dataset based on the total ion spectrum.
    
    Parameters:
    - desi_dict: The dictionary returned by the read_desi function.
    - top_n: The number of top peaks to retain.
    - prominence: The minimum prominence of a peak (useful for filtering out baseline noise).
    
    Returns:
    A dictionary containing the top masses, their intensities, the indices, and the filtered image hypercube.
    """
    
    mass = desi_dict['mass']
    totalspectrum = desi_dict['totalspectrum']
    data = desi_dict['data']
    
    #Find all peaks in the total spectrum
    #Using 'prominence' helps ensure actual peaks are picked and not just background noise fluctuations.
    peaks_indices, _ = find_peaks(totalspectrum, prominence=prominence)
    
    #Get the intensities of the identified peaks
    peak_intensities = totalspectrum[peaks_indices]
    
    #Sort the peaks by intensity in descending order
    sorted_intensity_args = np.argsort(peak_intensities)[::-1]
    
    #Select the indices of the top N peaks
    number_to_keep = min(top_n, len(peaks_indices))
    top_n_peak_indices = peaks_indices[sorted_intensity_args[:number_to_keep]]
    
    #Re-sort the selected indices by mass
    top_n_peak_indices = np.sort(top_n_peak_indices)
    
    #Extract the actual mass values and intensities for these top peaks
    top_masses = mass[top_n_peak_indices]
    top_intensities = totalspectrum[top_n_peak_indices]
    
    #Filter the 3D hypercube to ONLY include these top peak mass bins
    filtered_data = data[:, :, top_n_peak_indices]
    
    return {
        'top_masses': top_masses,
        'top_intensities': top_intensities,
        'peak_indices': top_n_peak_indices,
        'filtered_data': filtered_data
    }



def peak_pick_desi_arrays(data: np.ndarray, mass: np.ndarray, top_n: int = 100, prominence: float = None):
    """
    Identifies the top N peaks directly from a numpy hypercube and mass vector.
    """
    #Calculate total spectrum inside the function
    totalspectrum = np.sum(data, axis=(0, 1))
    
    #Find all peaks in the total spectrum
    peaks_indices, _ = find_peaks(totalspectrum, prominence=prominence)
    
    #Get the intensities of the identified peaks
    peak_intensities = totalspectrum[peaks_indices]
    
    #Sort the peaks by intensity in descending order
    sorted_intensity_args = np.argsort(peak_intensities)[::-1]
    
    #Select the indices of the top N peaks
    number_to_keep = min(top_n, len(peaks_indices))
    top_n_peak_indices = peaks_indices[sorted_intensity_args[:number_to_keep]]
    
    #Re-sort the selected indices by mass (ascending) 
    top_n_peak_indices = np.sort(top_n_peak_indices)
    
    #Extract the actual mass values and intensities
    top_masses = mass[top_n_peak_indices]
    top_intensities = totalspectrum[top_n_peak_indices]
    
    #Filter the 3D hypercube
    filtered_data = data[:, :, top_n_peak_indices]
    
    return {
        'top_masses': top_masses,
        'top_intensities': top_intensities,
        'peak_indices': top_n_peak_indices,
        'filtered_data': filtered_data
    }



def create_ion_image(target_mz, tolerance, image_matrix, mass_vector):
    """
    Creates the spatial ion image for a chosen specific m/z value.

    Parameters:
    - target_mz: Target mass-to-charge ratio.
    - tolerance: +/- window around the target m/z.
    - image_matrix: 3D array (x, y, masses).
    - mass_vector: 1D array of m/z values.

    Returns:
    - ion_image: 2D array (x, y) or None if no match found
    """

    #Define bounds to find m/z value closest to the target m/z.
    lower_bound = target_mz - tolerance
    upper_bound = target_mz + tolerance

    #Find matching indices
    matching_indices = np.where(
        (mass_vector >= lower_bound) & (mass_vector <= upper_bound)
    )[0]

    #If no matches
    if len(matching_indices) == 0:
        print(f"No masses found between {lower_bound:.4f} and {upper_bound:.4f}")
        return None

    #Extract the actual m/z values found
    actual_masses = mass_vector[matching_indices]
    
    #Print the specific m/z values being displayed
    if len(actual_masses) == 1:
        print(f"Generating ion image for m/z: {actual_masses[0]:.4f}")
    else:
        print(f"Generating ion image summing {len(actual_masses)} m/z values between {np.min(actual_masses):.4f} and {np.max(actual_masses):.4f}")

    #Extract and sum slices
    ion_slices = image_matrix[:, :, matching_indices]
    ion_image = np.nansum(ion_slices, axis=2)

    return ion_image



def apply_tissue_mask(marker_mz, tolerance, image_matrix, mass_vector, threshold_ratio=0.05):
    """
    Creates a tissue mask from a chosen specific m/z peak and applies it to the data.
    
    Parameters:
    - marker_mz: The m/z value of the ion you know is highly abundant in the tissue.
    - tolerance: The +/- m/z window to extract the peak.
    - image_matrix: The 3D data array (x, y, masses).
    - mass_vector: The 1D array of all m/z values.
    - threshold_ratio: The fraction of the max intensity to use as the cutoff. 
                       (Default 0.05 means pixels < 5% of max intensity are masked).
                       
    Returns:
    - masked_data: The 3D matrix with background pixels set to 0.
    - mask: The 2D boolean array showing what was kept (True) and removed (False).
    """
    print(f"Generating tissue mask using m/z {marker_mz} (+/- {tolerance})...")
    
    #Isolate the spatial image for the chosen tissue marker m/z
    lower_bound = marker_mz - tolerance
    upper_bound = marker_mz + tolerance
    matching_indices = np.where((mass_vector >= lower_bound) & (mass_vector <= upper_bound))[0]
    
    if len(matching_indices) == 0:
        raise ValueError(f"No masses found within {marker_mz} +/- {tolerance}")
        
    marker_image = np.nansum(image_matrix[:, :, matching_indices], axis=2)
    
    #Create the mask using a relative threshold
    # Find the maximum signal for this ion, ignoring any NaNs
    max_intensity = np.nanmax(marker_image)
    threshold_value = max_intensity * threshold_ratio
    
    #Create a 2D boolean array: True where tissue exists, False for background
    mask = marker_image > threshold_value
    
    #Apply the mask to the entire 3D dataset
    #Background pixels are multiplied by False (0), tissue is multiplied by True (1)
    masked_data = image_matrix * mask[:, :, np.newaxis]
    
    print(f"Mask applied! Filtered out {np.sum(~mask)} background pixels.")
    
    return masked_data, mask



def apply_intensity_tissue_mask(marker_mz, tolerance, image_matrix, mass_vector, 
                      threshold_ratio=None, absolute_threshold=None):
    """
    Creates a tissue mask from a specific m/z peak using either a relative 
    ratio or an absolute intensity value.
    
    Parameters:
    -----------
    marker_mz : float
        The m/z value to use as the tissue marker.
    tolerance : float
        The +/- m/z window to extract the peak.
    image_matrix : np.ndarray
        The 3D data array (y, x, masses).
    mass_vector : np.ndarray
        The 1D array of m/z values.
    threshold_ratio : float, optional
        Fraction of max intensity. Used only if absolute_threshold is None.
    absolute_threshold : float, optional
        Hard intensity cutoff.
                       
    Returns:
    --------
    masked_data : np.ndarray
        The 3D matrix with background pixels set to 0.
    mask : np.ndarray
        The 2D boolean array (True = Keep, False = Mask).
    """
    print(f"Generating tissue mask using m/z {marker_mz} (+/- {tolerance})...")
    
    #Isolate the spatial image for the chosen tissue marker ion
    lower_bound = marker_mz - tolerance
    upper_bound = marker_mz + tolerance
    matching_indices = np.where((mass_vector >= lower_bound) & (mass_vector <= upper_bound))[0]
    
    if len(matching_indices) == 0:
        raise ValueError(f"No masses found within {marker_mz} +/- {tolerance}")
        
    #Sum intensities within the tolerance window to create a 2D "ion image"
    marker_image = np.nansum(image_matrix[:, :, matching_indices], axis=2)
    
    #Determine the threshold value
    if absolute_threshold is not None:
        threshold_value = absolute_threshold
        print(f"Using absolute threshold: {threshold_value:.2e}")
    elif threshold_ratio is not None:
        max_intensity = np.nanmax(marker_image)
        threshold_value = max_intensity * threshold_ratio
        print(f"Using relative threshold ({threshold_ratio*100}% of max): {threshold_value:.2e}")
    else:
        #Default fallback if both are None
        threshold_value = np.nanmax(marker_image) * 0.05
        print(f"No threshold provided. Defaulting to 5% of max: {threshold_value:.2e}")
    
    #Create the mask
    mask = marker_image > threshold_value
    
    #Apply the mask to the entire 3D dataset
    #Broadcasting the 2D mask across the spectral dimension
    masked_data = image_matrix * mask[:, :, np.newaxis]
    
    print(f"Mask applied! Kept {np.sum(mask)} pixels, filtered {np.sum(~mask)} pixels.")
    
    return masked_data, mask



def isolate_and_save_cores(mask_image, ms_cube, mass_vector, min_size=50, margin=4, expansion=0, save_root="Cores_Output"):
    """
    Identifies individual tissue cores, expands the mask if needed, sorts them 
    top-left to bottom-right, extracts them from the 3D data cube, and saves them.
    """
    os.makedirs(save_root, exist_ok=True)
    print(f"Save directory ready: {os.path.abspath(save_root)}")
    
    #Ensure mask is binary
    if mask_image.dtype == bool:
        binary_mask = (mask_image.astype(np.uint8) * 255)
    else:
        binary_mask = np.where(mask_image > 0, 255, 0).astype(np.uint8)
        
    # Expand the mask
    if expansion > 0:
        #expand_labels grows the positive areas by the specified distance
        expanded_mask = segmentation.expand_labels(binary_mask, distance=expansion)
        #Convert back to strictly 0 and 255 uint8 for OpenCV compatibility
        binary_mask = np.where(expanded_mask > 0, 255, 0).astype(np.uint8)
        print(f"Mask expanded by {expansion} pixels.")
        
    #Find Contours
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    #Filter and sort logic
    valid_cores = []
    for contour in contours:
        if cv2.contourArea(contour) >= min_size:
            x, y, w, h = cv2.boundingRect(contour)
            valid_cores.append({"box": (x, y, w, h), "contour": contour})

    if not valid_cores:
        print("No valid cores found. Try lowering the min_size or increasing expansion.")
        return [], None

    #Sort everything from top to bottom
    valid_cores.sort(key=lambda c: c["box"][1])

    #Calculate average core height to determine what constitutes a "row"
    avg_h = sum(c["box"][3] for c in valid_cores) / len(valid_cores)
    row_tolerance = avg_h * 0.5  #Cores within half a height of each other are in the same row

    #Group into rows and sort each row left to right
    rows = []
    current_row = []
    
    for core in valid_cores:
        if not current_row:
            current_row.append(core)
        else:
            #If the Y difference is small, it belongs to the same row
            if abs(core["box"][1] - current_row[0]["box"][1]) < row_tolerance:
                current_row.append(core)
            else:
                rows.append(current_row)
                current_row = [core]
    if current_row:
        rows.append(current_row)

    #Flatten the rows back into a single sorted list
    sorted_cores = []
    for row in rows:
        row.sort(key=lambda c: c["box"][0]) #Sort by X
        sorted_cores.extend(row)

    #Setup the plot
    fig, ax = plt.subplots(figsize=(8, 8))
    #We plot the original mask for visual reference, but the boxes are based on the expanded logic
    ax.imshow(mask_image, cmap="gray")
    
    output_coords = []
    grid_counter = 0
    y_max_img, x_max_img = mask_image.shape
    
    for core in sorted_cores:
        x, y, w, h = core["box"]
        
        #Calculate margins
        x_start = max(x - margin, 0)
        y_start = max(y - margin, 0)
        x_end = min(x + w + margin, x_max_img)
        y_end = min(y + h + margin, y_max_img)
        
        box_w = x_end - x_start
        box_h = y_end - y_start
        
        #Draw bounding box on the plot
        rect = patches.Rectangle((x_start, y_start), box_w, box_h, linewidth=1.5, edgecolor='red', facecolor='none')
        ax.add_patch(rect)
        ax.text(x_start, max(y_start - 5, 0), f'Core {grid_counter}', color='lime', fontsize=9, fontweight='bold')
        
        #Crop the 3D data cube
        core_cube = ms_cube[y_start:y_end, x_start:x_end, :]
        
        #Save the data
        core_dir = os.path.join(save_root, f"core_{grid_counter:02d}")
        os.makedirs(core_dir, exist_ok=True)
        
        np.save(os.path.join(core_dir, "ms_cube.npy"), core_cube)
        np.save(os.path.join(core_dir, "mass_vector.npy"), mass_vector)
        
        output_coords.append([x_start, y_start, x_end, y_end])
        print(f"Saved Core {grid_counter} -> Shape: {core_cube.shape} | Location: {core_dir}")
        
        grid_counter += 1

    plt.title(f"Identified {grid_counter} Tissue Cores (Top-Left to Bottom-Right)")
    plt.axis("off")
    plt.tight_layout()
    plt.show()

    print(f"\nFinished processing. Total cores isolated: {grid_counter}")
    return output_coords, fig



def clickon_desi(image_2d, desi_cube, mz_values, ypixel=None, xpixel=None):
    """
    Display an interactive plot with enhanced click functionality and coloured pins.
    Based on the clickon function from pyir_spectralcollection

    A coloured pin is placed on the image for each plotted spectrum,
    matching the spectrum's colour. The pins are managed with the same
    click actions as the spectra.

    - Left Click: Adds a spectrum and a corresponding pin.
    - Right Click: Removes the most recently added spectrum and pin.
    - Shift + Left Click: Clears all and shows only the selected spectrum/pin.
    - Shift + Right Click: Clears all spectra and pins.
    
    Parameters:
    - image_2d: 2D numpy array to be displayed as an image. Can be 1D if dimensions are provided.
    - desi_cube: 3D numpy array, where the third dimension is the signal to be plotted. Can be 2D if dimensions are provided.
    - mz_values: 1D numpy array representing the m/z values for the x-axis.
    - ypixel: Optional. Number of rows in the reshaped 2D array.
    - xpixel: Optional. Number of columns in the reshaped 2D array.
    """
    #Ensure cube shape is [y, x, n_mz]
    if desi_cube.shape[0] == len(mz_values):
        desi_cube = np.moveaxis(desi_cube, 0, -1)

    #Validate shapes
    if image_2d.shape != desi_cube.shape[:2]:
        raise ValueError("image_2d must match the first two dimensions of desi_cube")
    if mz_values.ndim != 1 or mz_values.shape[0] != desi_cube.shape[2]:
        raise ValueError("mz_values must match the last dimension of desi_cube")

    #Set up figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6))
    fig.suptitle('DESI Ion Image (Left) and Spectrum (Right)')
    ax1.imshow(image_2d, cmap='gray')
    ax1.set_title('Click on the ion image')
    ax2.set_xlabel('m/z')
    ax2.set_ylabel('Normalized Intensity')
    ax2.set_title('Spectra')

    plotted_stems = []
    plotted_pins = []

    def onclick(event):
        if event.inaxes != ax1:
            return

        x, y = int(round(event.xdata)), int(round(event.ydata))
        if not (0 <= y < desi_cube.shape[0] and 0 <= x < desi_cube.shape[1]):
            return

        #Helper to remove a stem plot
        def remove_stem(stem_container):
            stem_container.markerline.remove()
            stem_container.stemlines.remove()
            stem_container.baseline.remove()

        #Shift + Right Click → Clear all
        if event.key == 'shift' and event.button == 3:
            while plotted_stems:
                remove_stem(plotted_stems.pop())
                plotted_pins.pop().remove()
            ax2.set_title('Spectra')

        #Shift + Left Click → Show only one spectrum
        elif event.key == 'shift' and event.button == 1:
            while plotted_stems:
                remove_stem(plotted_stems.pop())
                plotted_pins.pop().remove()

            spectrum = desi_cube[y, x, :]

            #Reset to the first colour in the cycle
            color = 'C0'

            #Explicitly pass the colour to the linefmt
            stem = ax2.stem(mz_values, spectrum, linefmt=f'{color}-', markerfmt=' ', basefmt=" ")
            pin = ax1.scatter(x, y, c=color, edgecolor='white', s=60, zorder=5)

            plotted_stems.append(stem)
            plotted_pins.append(pin)

            ax2.set_title(f"Spectrum at ({x},{y})")

        #Left Click → Add a spectrum
        elif event.button == 1:
            spectrum = desi_cube[y, x, :]

            #Cycle through default matplotlib colours (C0 to C9) based on current count
            color = f'C{len(plotted_stems) % 10}'

            #Explicitly pass the colour to the linefmt
            stem = ax2.stem(mz_values, spectrum, linefmt=f'{color}-', markerfmt=' ', basefmt=" ")
            pin = ax1.scatter(x, y, c=color, edgecolor='white', s=60, zorder=5)

            plotted_stems.append(stem)
            plotted_pins.append(pin)

            ax2.set_title(f"{len(plotted_stems)} spectra plotted")

        #Right Click → Remove last spectrum
        elif event.button == 3:
            if plotted_stems:
                remove_stem(plotted_stems.pop())
                plotted_pins.pop().remove()
                ax2.set_title(f"{len(plotted_stems)} spectra plotted" if plotted_stems else "Spectra")

        ax2.relim()
        ax2.autoscale_view()
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect('button_press_event', onclick)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()
    
    
    
    
    
    
    
    
################DESI AND FTIR FUSION####################################    

def control_point_selection(ftir_image, desi_image, max_display_size=800):
    """
    Select control points side-by-side. 
    Scales display for visibility but returns original pixel coordinates.
    """
    source_coords = []
    dest_coords = []

    #Prepare images
    ftir_image = np.squeeze(ftir_image)
    desi_image = np.squeeze(desi_image)

    def normalize_and_resize(img, name):
        #Basic normalization
        disp = (img - img.min()) / (img.ptp() if img.ptp() != 0 else 1)
        pil_img = Image.fromarray((disp * 255).astype(np.uint8))
        
        orig_w, orig_h = pil_img.size
        #Calculate scale to fit max_display_size
        scale = min(max_display_size / orig_w, max_display_size / orig_h)
        new_size = (int(orig_w * scale), int(orig_h * scale))
        
        #Use NEAREST for very small images to prevent blurring, or LANCZOS for large
        resample_method = Image.NEAREST if scale > 1 else Image.LANCZOS
        resized_img = pil_img.resize(new_size, resample_method)
        
        return resized_img, scale

    root = tkinter.Tk()
    root.title("Image Registration: FTIR (Left) -> DESI (Right)")

    #Process images and get scale factors
    ftir_resized, ftir_scale = normalize_and_resize(ftir_image, "FTIR")
    desi_resized, desi_scale = normalize_and_resize(desi_image, "DESI")

    #Tkinter setup
    tk_ftir = ImageTk.PhotoImage(ftir_resized)
    tk_desi = ImageTk.PhotoImage(desi_resized)

    #UI Layout
    frame = ttk.Frame(root)
    frame.pack(padx=10, pady=10)

    #Canvas 1: FTIR (Source)
    c1_lbl = ttk.Label(frame, text=f"Source (FTIR) - Scale: {ftir_scale:.2f}x")
    c1_lbl.grid(row=0, column=0)
    canvas1 = tkinter.Canvas(frame, width=ftir_resized.size[0], height=ftir_resized.size[1], cursor="cross")
    canvas1.grid(row=1, column=0, padx=5)
    canvas1.create_image(0, 0, anchor="nw", image=tk_ftir)

    #Canvas 2: DESI (Destination)
    c2_lbl = ttk.Label(frame, text=f"Destination (DESI) - Scale: {desi_scale:.2f}x")
    c2_lbl.grid(row=0, column=1)
    canvas2 = tkinter.Canvas(frame, width=desi_resized.size[0], height=desi_resized.size[1], cursor="cross")
    canvas2.grid(row=1, column=1, padx=5)
    canvas2.create_image(0, 0, anchor="nw", image=tk_desi)

    def click_source(event):
        #Map back to original space: original = canvas_coord / scale
        orig_x, orig_y = event.x / ftir_scale, event.y / ftir_scale
        source_coords.append([orig_y, orig_x])
        canvas1.create_oval(event.x-3, event.y-3, event.x+3, event.y+3, fill="yellow", tags="pts")
        canvas1.create_text(event.x+5, event.y-5, text=str(len(source_coords)), fill="yellow", anchor="sw")
        print(f"FTIR Original Coords: y={orig_y:.2f}, x={orig_x:.2f}")

    def click_dest(event):
        orig_x, orig_y = event.x / desi_scale, event.y / desi_scale
        dest_coords.append([orig_y, orig_x])
        canvas2.create_oval(event.x-3, event.y-3, event.x+3, event.y+3, fill="cyan", tags="pts")
        canvas2.create_text(event.x+5, event.y-5, text=str(len(dest_coords)), fill="cyan", anchor="sw")
        print(f"DESI Original Coords: y={orig_y:.2f}, x={orig_x:.2f}")

    def undo(event):
        #Simple undo: check which canvas was clicked
        if event.widget == canvas1 and source_coords:
            source_coords.pop()
        elif event.widget == canvas2 and dest_coords:
            dest_coords.pop()
        
        #Redraw logic or just clear last
        event.widget.delete("all")
        if event.widget == canvas1:
            canvas1.create_image(0, 0, anchor="nw", image=tk_ftir)
        else:
            canvas2.create_image(0, 0, anchor="nw", image=tk_desi)
        print("Undo last point on focused image")

    #Bindings
    canvas1.bind("<Button-1>", click_source)
    canvas2.bind("<Button-1>", click_dest)
    root.bind("<Control-z>", undo) # Added Ctrl+Z as a universal undo
    canvas1.bind("<Button-3>", undo)
    canvas2.bind("<Button-3>", undo)

    #Instructions
    instr = ttk.Label(root, text="Left Click: Add Point | Right Click: Undo | Close window to finish")
    instr.pack(pady=5)

    root.mainloop()

    return np.array(source_coords), np.array(dest_coords)    
    


def get_affine_matrix(src_pts, dst_pts):
    """
    Calculates the 2x3 Affine Transformation matrix.
    Requires at least 3 points.
    """
    if len(src_pts) < 3 or len(dst_pts) < 3:
        raise ValueError("At least 3 control points are required for an affine transform.")
    
    #OpenCV expects float32 and (x, y) format. 
    #Your code saved (y, x), so flip them here.
    src_cv = np.float32(src_pts[:, [1, 0]]) 
    dst_cv = np.float32(dst_pts[:, [1, 0]])

    #If EXACTLY 3 points:
    if len(src_pts) == 3:
        matrix = cv2.getAffineTransform(src_cv, dst_cv)
    else:
        #If MORE than 3 points, this finds the "Best Fit" (Least Squares)
        matrix, _ = cv2.estimateAffine2D(src_cv, dst_cv)
        
    return matrix

def apply_affine_transform(source_img, matrix, target_shape):
    """
    Warps the source image into the coordinate space of the destination.
    
    target_shape: (height, width) of the DESI image
    """
    #target_shape is (rows, cols), but cv2.warpAffine expects (width, height)
    h, w = target_shape[:2]
    
    #Use INTER_CUBIC for high quality, or INTER_NEAREST if 
    #want to preserve exact pixel values for quantification.
    warped_img = cv2.warpAffine(
        source_img, 
        matrix, 
        (w, h), 
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT, 
        borderValue=0
    )
    
    return warped_img



def transform_hypercube(ftir_data, matrix, target_shape):
    """
    Applies affine transform to a (Y, X, V) cube and returns a (Y, X, V) cube.
    
    Parameters:
    -----------
    ftir_data : np.ndarray
        Input FTIR cube in (y_dims, x_dims, v_dims) format.
    matrix : np.ndarray
        The 2x3 affine matrix from get_affine_matrix().
    target_shape : tuple
        The (height, width) of the DESI image to map toward.
        
    Returns:
    --------
    warped_cube : np.ndarray
        Mapped FTIR data in (y_dims, x_dims, v_dims) format.
    """
    #Get original dimensions
    h_orig, w_orig, v_dims = ftir_data.shape
    #Get target dimensions from DESI
    dest_h, dest_w = target_shape[:2]
    
    #Initialize output: (New_Y, New_X, V)
    warped_cube = np.zeros((dest_h, dest_w, v_dims), dtype=ftir_data.dtype)
    
    print(f"Warping {v_dims} spectral channels...")
    
    #Iterate through the spectral dimension (axis 2)
    for v in tqdm(range(v_dims)):
        #Extract the 2D spatial slice for this wavenumber/wavelength
        slice_2d = ftir_data[:, :, v]
        
        #Apply the transformation
        #Note: cv2.warpAffine expects (width, height) for the size parameter
        warped_slice = cv2.warpAffine(
            slice_2d, 
            matrix, 
            (dest_w, dest_h), 
            flags=cv2.INTER_CUBIC
        )
        
        #Store the warped slice back into the cube
        warped_cube[:, :, v] = warped_slice
            
    return warped_cube



def clickon_combined(ftir_img, ftir_cube, wavenumbers, desi_img, desi_cube, mz_values):
    """
    Interactive viewer where clicking one image plots spectra for both 
    FTIR and DESI at that specific coordinate.
    """
    #Ensure cubes are [y, x, channels]
    if desi_cube.shape[0] == len(mz_values):
        desi_cube = np.moveaxis(desi_cube, 0, -1)
    if ftir_cube.shape[0] == len(wavenumbers):
        ftir_cube = np.moveaxis(ftir_cube, 0, -1)

    fig, ((ax_ftir_img, ax_ftir_spec), (ax_desi_img, ax_desi_spec)) = plt.subplots(
        2, 2, figsize=(15, 10), gridspec_kw={'height_ratios': [1, 1], 'width_ratios': [1, 1.2]}
    )
    fig.suptitle('Simultaneous Multimodal Point Selection', fontsize=16)

    # Initial plot setup
    ax_ftir_img.imshow(ftir_img, cmap='gray')
    ax_ftir_img.set_title('FTIR Image')
    ax_ftir_spec.invert_xaxis()
    ax_ftir_spec.set_ylabel('Absorbance')

    ax_desi_img.imshow(desi_img, cmap='gray')
    ax_desi_img.set_title('DESI Image')
    ax_desi_spec.set_ylabel('Intensity')
    ax_desi_spec.set_xlabel('m/z')

    #Combined storage
    plots = {
        'ftir_lines': [], 'desi_stems': [],
        'ftir_pins': [], 'desi_pins': []
    }

    def remove_stem(stem_container):
        stem_container.markerline.remove()
        stem_container.stemlines.remove()
        stem_container.baseline.remove()

    def onclick(event):
        #Check if click is in either image axis
        if event.inaxes not in [ax_ftir_img, ax_desi_img]:
            return

        x, y = int(round(event.xdata)), int(round(event.ydata))
        
        #Validate coordinates against both cubes (assuming they are now matched)
        if not (0 <= y < ftir_cube.shape[0] and 0 <= x < ftir_cube.shape[1] and
                0 <= y < desi_cube.shape[0] and 0 <= x < desi_cube.shape[1]):
            return

        #Handle Clear All (Shift + Click)
        if event.key == 'shift':
            while plots['ftir_lines']:
                plots['ftir_lines'].pop().remove()
                plots['ftir_pins'].pop().remove()
                remove_stem(plots['desi_stems'].pop())
                plots['desi_pins'].pop().remove()
            if event.button == 3: #Shift + Right is just clear
                fig.canvas.draw_idle()
                return

        #Handle Add (Left Click)
        if event.button == 1:
            #Get Spectra
            f_spec = ftir_cube[y, x, :]
            d_spec = desi_cube[y, x, :]

            #Plot FTIR
            f_line, = ax_ftir_spec.plot(wavenumbers, f_spec, label=f'({x},{y})')
            color = f_line.get_color()
            f_pin = ax_ftir_img.scatter(x, y, c=color, edgecolor='white', s=50, zorder=5)

            #Plot DESI (using same color)
            d_stem = ax_desi_spec.stem(mz_values, d_spec, linefmt=color, markerfmt=' ', basefmt=" ")
            d_pin = ax_desi_img.scatter(x, y, c=color, edgecolor='white', s=50, zorder=5)

            #Store
            plots['ftir_lines'].append(f_line)
            plots['ftir_pins'].append(f_pin)
            plots['desi_stems'].append(d_stem)
            plots['desi_pins'].append(d_pin)

        #Handle Undo (Right Click)
        elif event.button == 3 and plots['ftir_lines']:
            plots['ftir_lines'].pop().remove()
            plots['ftir_pins'].pop().remove()
            remove_stem(plots['desi_stems'].pop())
            plots['desi_pins'].pop().remove()

        #Update views
        for ax in [ax_ftir_spec, ax_desi_spec]:
            ax.relim()
            ax.autoscale_view()
        
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect('button_press_event', onclick)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()



def mid_level_fusion(ftir_data, desi_data, n_ftir=5, n_desi=10, random_state=42):
    """
    Fuses FTIR and DESI data by concatenating their Principal Components.
    """
    #Standardizing is vital so PCA isn't biased by different units
    scaler_f = StandardScaler()
    scaler_d = StandardScaler()
    
    f_scaled = scaler_f.fit_transform(ftir_data)
    d_scaled = scaler_d.fit_transform(desi_data)
    
    #Perform PCA on FTIR
    pca_f = PCA(n_components=n_ftir, random_state=random_state)
    ftir_pcs = pca_f.fit_transform(f_scaled)
    
    #Perform PCA on DESI
    pca_d = PCA(n_components=n_desi, random_state=random_state)
    desi_pcs = pca_d.fit_transform(d_scaled)
    
    #Concatenate the scores
    fused_matrix = np.hstack((ftir_pcs, desi_pcs))
    
    print(f"Fused Matrix Shape: {fused_matrix.shape}")
    return fused_matrix




def plot_correlation_blobs(ftir_data, desi_data, wavenumbers, mz_values, p_threshold=0.05):
    """
    Plots significant correlations as a scatter plot (blobs)
    """
    n_w = ftir_data.shape[1]
    n_m = desi_data.shape[1]
    
    #Lists to store coordinates and values for scatter
    w_coords = []
    m_coords = []
    r_values = []

    print("Calculating significant correlations...")
    for i in range(n_m): #DESI m/z
        for j in range(n_w): #FTIR wavenumbers
            r, p = pearsonr(desi_data[:, i], ftir_data[:, j])
            
            if p < p_threshold:
                w_coords.append(wavenumbers[j])
                m_coords.append(mz_values[i])
                r_values.append(r)

    #Convert to arrays for plotting
    w_coords = np.array(w_coords)
    m_coords = np.array(m_coords)
    r_values = np.array(r_values)

    #Plotting
    fig, ax = plt.subplots(figsize=(12, 10))
    
    #s=size of dots, alpha helps with overlaps
    scatter = ax.scatter(w_coords, m_coords, c=r_values, 
                         cmap='RdBu', s=20, alpha=0.9, edgecolors='none')
    
    #Set the colorbar
    cbar = plt.colorbar(scatter)
    cbar.set_label('Correlation Coefficient (r)',fontsize=20)
    cbar.ax.tick_params(labelsize=20)
    
    #Formatting
    ax.set_xlabel('Wavenumber (cm⁻¹)',fontsize=20)
    ax.set_ylabel('m/z',fontsize=14)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    ax.set_title(f'Significant Correlation Blobs (p < {p_threshold})', fontsize=20)
    
    #Invert x-axis so wavenumbers are high to low
    if wavenumbers[0] > wavenumbers[-1]:
        ax.set_xlim(wavenumbers[0], wavenumbers[-1])
    else:
        ax.set_xlim(wavenumbers[-1], wavenumbers[0])
        
    #plt.grid(True, which='both', linestyle='--', alpha=0.9)
    plt.show()
    
def plot_spatial_correlation_overlay(spatial_corr, background_image, title="Spatial Correlation Overlay, 1080cm-1 vs 727.3 m/z"):
    """
    Plots the correlation map as an overlay on top of a grayscale background image.
    """
    plt.figure(figsize=(8, 7))
    
    # 1. Plot the background (original tissue image) in grayscale
    # Use alpha=1.0 for the base layer, or slightly lower if you want it subtle
    plt.imshow(background_image, cmap='gray', interpolation='nearest')
    
    # 2. Calculate symmetric bounds for the correlation layer
    vabs = np.nanmax(np.abs(spatial_corr))
    
    # 3. Overlay the correlation map
    # alpha=0.1 means the correlation is 90% transparent (as requested)
    # Note: You might want alpha=0.4 or 0.5 to actually see the 'blobs' clearly
    im = plt.imshow(spatial_corr, cmap='RdBu_r', vmin=-vabs, vmax=vabs, alpha=0.7)
    
    plt.colorbar(im, label='Local Correlation Strength')
    plt.title(title,fontsize=20)
    plt.axis('off')
    plt.show()


def generate_spatial_correlation_map(ftir_cube, desi_cube, wavenumbers, mz_values, 
                                     target_wavenumber, target_mz, tolerance=0.1):
    """
    Generates a 2D spatial map showing where a specific wavenumber 
    and m/z peak co-occur or correlate.
    """
    # 1. Extract the specific 2D slices
    # Find FTIR slice
    w_idx = np.argmin(np.abs(wavenumbers - target_wavenumber))
    ftir_slice = ftir_cube[:, :, w_idx]
    
    # Find DESI slice (with tolerance window)
    m_mask = (mz_values >= target_mz - tolerance) & (mz_values <= target_mz + tolerance)
    desi_slice = np.nansum(desi_cube[:, :, m_mask], axis=2)

    # 2. Standardize slices (Mean=0, Std=1) 
    # This allows us to multiply them to find 'correlation' in space
    def standardize(img):
        return (img - np.nanmean(img)) / (np.nanstd(img) + 1e-8)

    f_std = standardize(ftir_slice)
    d_std = standardize(desi_slice)

    # 3. Calculate Spatial Correlation Array
    # Points where both are high (positive) or both are low (negative) relative to mean
    spatial_corr = f_std * d_std

    return spatial_corr

def plot_spatial_correlation(spatial_corr, title="Spatial Correlation Map"):
    plt.figure(figsize=(6, 5))
    
    # Calculate symmetric bounds to ensure 0 is the center (white)
    vabs = np.nanmax(np.abs(spatial_corr))
    
    # Use vmin and vmax to center the colormap at 0
    im = plt.imshow(spatial_corr, cmap='RdBu_r', vmin=-vabs, vmax=vabs)
    
    plt.colorbar(im, label='Local Correlation Strength')
    plt.title(title,fontsize=20)
    plt.axis('off')
    plt.show()
  
    
   
def plot_spatial_correlation_overlaid_on_background(spatial_corr, background_image, bg_alpha=0.6, overlay_alpha=0.4, title="Correlation Overlay"):
    """
    Plots a correlation map over a grayscale background image with independent control
    over the opacity of BOTH layers.
    
    Parameters:
    -----------
    spatial_corr : np.ndarray
        2D array of the correlation map values.
    background_image : np.ndarray
        2D array of the structural background image.
    bg_alpha : float
        Opacity of the grayscale background layer (0.0 to 1.0).
    overlay_alpha : float
        Opacity of the correlation heatmap layer (0.0 to 1.0).
    title : str
        The title text for the generated plot.
    """
    plt.figure(figsize=(8, 7))
    
    # 1. Normalize the background image to 0-1 range to prepare for RGBA conversion
    bg_min, bg_max = np.nanmin(background_image), np.nanmax(background_image)
    bg_norm = (background_image - bg_min) / (bg_max - bg_min if (bg_max - bg_min) != 0 else 1)
    
    # 2. Convert grayscale to an explicit RGBA array
    # This manually maps the gray intensity to R, G, and B, and assigns your bg_alpha to the A channel
    h, w = background_image.shape
    rgba_background = np.zeros((h, w, 4))
    rgba_background[:, :, 0] = bg_norm      # Red
    rgba_background[:, :, 1] = bg_norm      # Green
    rgba_background[:, :, 2] = bg_norm      # Blue
    rgba_background[:, :, 3] = bg_alpha     # Alpha (Opacity)
    
    # 3. Plot the adjustable background layer
    plt.imshow(rgba_background, interpolation='nearest')
    
    # 4. Calculate symmetric bounds for the correlation layer
    vabs = np.nanmax(np.abs(spatial_corr))
    
    # 5. Mask out near-zero correlation values to keep the background crisp
    threshold = vabs * 0.05
    masked_corr = np.ma.masked_inside(spatial_corr, -threshold, threshold)
    
    # 6. Overlay the correlation map using its own alpha value
    im = plt.imshow(masked_corr, cmap='RdBu_r', vmin=-vabs, vmax=vabs, alpha=overlay_alpha)
    
    # Add UI elements
    cbar = plt.colorbar(im)
    cbar.set_label('Local Correlation Strength', fontsize = 20)
    cbar.ax.tick_params(labelsize=14)
    plt.title(title,fontsize=20)
    plt.axis('off')
    plt.tight_layout()
    plt.show()


