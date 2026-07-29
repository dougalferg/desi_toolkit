"""
    .. module:: desi_tools
       :platform: Windows

    .. moduleauthor::Anna Zetterström <anna.zetterstrom@manchester.ac.uk>
    
    
    
    This is an example script showing how some of the functions form desi_tools can be used. This is all based on DESI .txt files,
    therefore it uses the desi_tools_txt version. 
    

"""

import matplotlib.pyplot as plt
import numpy as np
from desi_toolkit import desi_tools_txt


########Read in a DESI .txt file and extract the relevant data into a dictionary########
txtfilename = r"E:\KD20810\Negative_raw\Anna\2026_04_07_KD20810_MeOH1ul15psi1050V_50um_neg.raw\imaging\KD20810.txt"
desi_dict = desi_tools_txt.read_desi(txtfilename)

data = desi_dict['data']
mass = desi_dict['mass']
ydims = desi_dict['ypixels']
xdims = desi_dict['xpixels']
total_spectrum = desi_dict['totalspectrum']
total_image = desi_dict['totalimage']

#Plot an ion image of the data
ion_image = desi_tools_txt.create_ion_image(248.9, 0.5, data, mass)
plt.figure()
plt.imshow(ion_image)


########Create a tissue mask########
#Mask tissue using peak known is strong across tissues
tissue_marker_peak = 328.9


#Apply the mask
masked_image_data, tissue_mask = desi_tools_txt.apply_tissue_mask(
    marker_mz=tissue_marker_peak, 
    tolerance=0.5, 
    image_matrix=data, 
    mass_vector=mass, 
    threshold_ratio=0.08  #Sets threshold at 8% of the peak's max intensity
)


#Visualize the generated mask
plt.figure(figsize=(6, 6))
plt.imshow(tissue_mask, aspect='equal', cmap='viridis')
plt.title(f'Tissue Mask (Marker: m/z {tissue_marker_peak})')
plt.axis('off')
plt.tight_layout()
plt.show()


########Isolate and extract the data from the tissue mask and save each individual core, this is great when dealing with TMAs but work
#for big tissue pieces too.

#Play around with the min_size (how many pixels the smallest piece of tissue might contain), the margin and 
#the expansion to get nicely seperated cores.

output_coords, fig = desi_tools_txt.isolate_and_save_cores(
    mask_image=tissue_mask,
    ms_cube=data,
    mass_vector=mass,
    min_size=100,
    margin=4,
    expansion = 1,
    save_root=r"E:\test"
)



########CLICKON######## is a neat tool to quickly visualise the data. Click anywhere on the image to see the corresponding 
#spectrum in that pixel. Left-click adds a point, right-click removes it. Shift + right-click removes all points.

desi_tools_txt.clickon_desi(tissue_mask, data, mass)


