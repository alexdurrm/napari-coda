"""Steps 1-3 of the CODA README: downsample, tissue masks, serial registration, apply to 10x."""

from coda.downsample import create_downsampled_tif_images
from coda.registration import apply_image_registration, calculate_image_registration, calculate_tissue_ws
from coda.log import setup_logging

setup_logging("INFO", log_file="coda.log")  # "DEBUG" shows details; the log file always has them

PTH = r"D:\data\my_sample"  # folder containing the .ndpi / .svs files

# 1. 10x (1 um/px), 5x (2 um/px) and 1x (10 um/px) tif images
create_downsampled_tif_images(PTH, [1, 2, 10], ["10x", "5x", "1x"])

# 2. registration on the 1x images
calculate_tissue_ws(rf"{PTH}\1x")
calculate_image_registration(rf"{PTH}\1x", IHC=0, regE={"szE": 251, "bfE": 200, "diE": 100})

# 3. apply the registration to the classified 10x images (see run_segmentation.py)
apply_image_registration(rf"{PTH}\10x\classification_12_12_2023", rf"{PTH}\1x\registered\elastic registration\save_warps",
                         scale=10)
