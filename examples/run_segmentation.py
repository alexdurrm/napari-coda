"""Train and apply a DeepLabV3 segmentation model (port of train_image_segmentation_lung.m)."""

import numpy as np

from coda.segmentation import SegmentationConfig, train_image_segmentation
from coda.log import setup_logging

setup_logging("INFO", log_file="coda.log")  # "DEBUG" shows details; the log file always has them

BASE = r"D:\data\lung"

cfg = SegmentationConfig(
    pth=rf"{BASE}\annotation",                     # xml files for training
    pthtest=rf"{BASE}\annotation\testing image",   # xml files for testing
    pthim=rf"{BASE}\annotation\10x",               # tif images matching the training xmls
    pthtestim=rf"{BASE}\annotation\10x",           # tif images matching the testing xmls
    pthclassify=rf"{BASE}\10x",                    # images to classify
    umpix=1,                                       # microns per pixel of the tif images
    nm="12_12_2023",                               # model name
    sxy=1000,                                      # tile size
    ntrain=15,                                     # number of large training tiles
    annotation_whitespace=[0, 0, 0, 0, 0, 2, 0],
    add_whitespace_to=[6, 7],
    nesting_order=[7, 2, 5, 4, 3, 1, 6],
    combine_classes=[1, 2, 3, 4, 5, 6, 7],
    classNames=["bronchioles", "alveoli", "vasculature", "cancer", "nonexpanded", "background", "stroma"],
    cmap=np.array([[150, 99, 23], [23, 80, 150], [150, 31, 23], [199, 196, 147], [23, 80, 150],
                   [255, 255, 255], [242, 167, 227]]),
)

train_image_segmentation(cfg)
