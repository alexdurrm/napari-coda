"""Step 4 of the CODA README: nuclear detection, coordinate registration and 3D volumes."""

import numpy as np

from coda.cells import (cell_detection, deconvolve_histological_images, get_nuclear_detection_parameters,
                        make_cell_detection_mosaic, manual_cell_count)
from coda.registration import register_cell_coordinates
from coda.volume import build_cell_volume, build_tissue_volume
from coda.log import setup_logging

setup_logging("INFO", log_file="coda.log")  # "DEBUG" shows details; the log file always has them

PTH = r"D:\data\my_sample"
PTH10 = rf"{PTH}\10x"
NWHITE = 6
CMAP = np.array([[150, 99, 23], [23, 80, 150], [150, 31, 23], [199, 196, 147], [23, 80, 150],
                 [255, 255, 255], [242, 167, 227]])

# 3D tissue volume from the registered, classified images (4 um/px: sk=4 on 1 um/px images)
build_tissue_volume(rf"{PTH10}\classification_12_12_2023\registeredE", rf"{PTH}\volume", 4, NWHITE, CMAP)

# optimise nuclear detection on a mosaic of manually counted regions
make_cell_detection_mosaic(PTH10, rf"{PTH}\1x", num=3, sxy=100)
manual_cell_count(rf"{PTH10}\cell_detection_validation")
get_nuclear_detection_parameters(rf"{PTH10}\cell_detection_validation")

# detect nuclei on all 10x images
deconvolve_histological_images(PTH10)
cell_detection(rf"{PTH10}\Hchannel", rf"{PTH10}\cell_detection_validation\automatic detection")

# register the coordinates (registration calculated on 1x -> scale 10) and build the cell volume
register_cell_coordinates(rf"{PTH}\1x", rf"{PTH10}\Hchannel\cell_coords", 10)
build_cell_volume(rf"{PTH10}\classification_12_12_2023\registeredE",
                  rf"{PTH10}\Hchannel\cell_coords\cell_coordinates_registered", rf"{PTH}\volume", 1, NWHITE)
