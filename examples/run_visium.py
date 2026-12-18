"""CODA <-> Visium integration (port of the 05-07-2024 scripts)."""

from coda.io import imread
from coda.visium import HE_cell_count_visium, register_CODA_segmentation_to_visium_slide
from coda.log import setup_logging

setup_logging("INFO", log_file="coda.log")  # "DEBUG" shows details; the log file always has them

PTH = r"D:\data\visium_sample"

# 1. nuclear masks for every H&E tif in PTH (written to PTH\cell_coords)
HE_cell_count_visium(PTH)

# 2. register the classified image to the Visium scan and summarise each spot
im = imread(rf"{PTH}\visium_scan.tif")                       # Visium high-resolution H&E
imC = imread(rf"{PTH}\classification\slide.tif")              # CODA classified image
imCcolor = imread(rf"{PTH}\classification\color\slide.tif")   # colourised classification
imcell = imread(rf"{PTH}\cell_coords\slide.tif") * imC        # cell mask labelled with the tissue class
register_CODA_segmentation_to_visium_slide(im, imC, imCcolor, imcell, rf"{PTH}\tissue_positions_list.csv",
                                           ff=8, nn=1, titles=["vasculature", "fat", "stroma"])
