import os
import sys


import matplotlib.pyplot as plt
import numpy as np





# Import the functions from your toolkit
from desi_toolkit import desi_tools_txt


txtfilename = r"E:\2aprilWMIC\2026_04_02_KD20810_MeOH1ul15psi720V_50um_pos.raw\imaging\KD20810.txt"
desi_dict = desi_tools_txt.read_desi(txtfilename)

#Create dictionary
data = desi_dict['data']
mass = desi_dict['mass']


ion_image = desi_tools_txt.plot_ion_image(396.8, 0.5, data, mass)


#Mask tissue using peak known is strong across tissues
tissue_marker_peak = 217
tol = 0.5

# Apply the mask
masked_image_data, tissue_mask = desi_tools_txt.apply_tissue_mask(
    marker_mz=tissue_marker_peak, 
    tolerance=tol, 
    image_matrix=data, 
    mass_vector=mass, 
    threshold_ratio=0.09  # Sets threshold at 8% of the peak's max intensity
)


#Visualize the generated mask
plt.figure(figsize=(6, 6))
plt.imshow(tissue_mask, aspect='equal', cmap='viridis')
plt.title(f'Tissue Mask (Marker: m/z {tissue_marker_peak})')
plt.axis('off')
plt.tight_layout()
plt.show()




#Isolate tissue cores and save 
output_coords, fig = desi_tools_txt.isolate_and_save_cores2(
    mask_image=tissue_mask,
    ms_cube=data,
    mass_vector=mass,
    min_size=100,
    margin=4,
    expansion = 1,
    save_root=r"E:\Negative\Cores_KD20810_neg"
)




