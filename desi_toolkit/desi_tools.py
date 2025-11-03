# desi_toolkit/desi_tools.py

import numpy as np
import matplotlib.pyplot as plt
from skimage.transform import estimate_transform, warp, resize

def test_function_start():
    """
    checking to see if this works
    """
    print ("calling the function works")

 
def landmark_registration_desi_mz(desi_cube, picked_mz, mz_index, ftir_image, transform_type="affine"):
    """
    Landmark-based registration using a specific DESI m/z image.
    Parameters
    ----------
    desi_cube : 3D np.ndarray
        DESI cube (shape: [num_mz, y, x] or [y, x, num_mz]).
    picked_mz : 1D np.ndarray
        List of m/z channels corresponding to the DESI cube.
    mz_index : int
        Index of the m/z to use for visualization and clicking.
    ftir_image : 2D np.ndarray
        FTIR reference image.
    transform_type : str
        'affine', 'similarity', or 'projective'.
    Returns
    -------
    desi_registered : 2D np.ndarray
        DESI image aligned to FTIR.
    tform : skimage GeometricTransform
        Transformation object.
    src_points : np.ndarray
        Clicked points in DESI image.
    dst_points : np.ndarray
        Clicked points in FTIR image.
    """
    # --- 1️ Extract the ion image ---
    if desi_cube.shape[0] == len(picked_mz):
        # cube is (num_mz, y, x)
        desi_image = desi_cube[mz_index, :, :]
    else:
        # cube is (y, x, num_mz)
        desi_image = desi_cube[:, :, mz_index]
    # --- 2️ Resize DESI to roughly match FTIR ---
    desi_resized = resize(desi_image, ftir_image.shape, preserve_range=True)
 
    # --- 3️ Click landmarks in DESI ---
    num_points = 4  # can be adjusted
    print(f"\nClick {num_points} corresponding points on the DESI ion image (m/z={picked_mz[mz_index]:.2f})...")
    plt.imshow(desi_resized, cmap='viridis')
    plt.title(f"DESI m/z {picked_mz[mz_index]:.2f}")
    src_points = np.array(plt.ginput(num_points, timeout=0))
    plt.close()
 
    # --- 4️ Click corresponding points in FTIR ---
    print(f"\nClick the same {num_points} points on the FTIR image...")
    plt.imshow(ftir_image, cmap='viridis')
    plt.title("FTIR reference")
    dst_points = np.array(plt.ginput(num_points, timeout=0))
    plt.close()
 
    # --- 5️ Compute the transformation ---
    tform = estimate_transform(transform_type, src=src_points, dst=dst_points)
 
    # --- 6️ Apply transform ---
    desi_registered = warp(desi_resized, inverse_map=tform.inverse, preserve_range=True)
 
    # --- 7️ Visualization ---
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    axs[0].imshow(desi_resized, cmap='viridis')
    axs[0].set_title("DESI ion image (resized)")
    axs[1].imshow(ftir_image, cmap='viridis')
    axs[1].set_title("FTIR reference")
    axs[2].imshow(ftir_image, cmap='viridis', alpha=0.5)
    axs[2].imshow(desi_registered, cmap='viridis', alpha=0.5)
    axs[2].set_title("Overlay (registered)")
    for ax in axs:
        ax.axis('off')
    plt.tight_layout()
    plt.show()
 
    return desi_registered, tform, src_points, dst_points