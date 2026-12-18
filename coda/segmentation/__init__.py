"""Semantic segmentation of histology: annotations (ImageScope .xml or label images) -> tiles ->
model (DeepLabV3 by default, see :mod:`coda.segmentation.backends`) -> classification."""
from .annotations import (annotation_sources, calculate_tissue_space, fill_annotations_file, labels_file,
                          load_annotation_loop, load_xml_file, load_xml_loop, read_label_annotations,
                          save_annotation_bounding_boxes, save_label_annotations, xml_to_labels)
from .backends import available_backends, get_backend, register_backend
from .tiles import build_model_tiles, combine_tiles_density_shuffle, random_augmentation
from .evaluation import (make_check_annotation_classified_image, make_cmap_legend, make_confusion_matrix,
                         test_model_performance)
from .model import deeplab_classification, load_model, semanticseg, train_deeplab
from .pipeline import SegmentationConfig, archive_model, train_image_segmentation

__all__ = [
    "annotation_sources", "calculate_tissue_space", "fill_annotations_file", "labels_file",
    "load_annotation_loop", "load_xml_file", "load_xml_loop", "read_label_annotations",
    "save_annotation_bounding_boxes", "save_label_annotations", "xml_to_labels",
    "available_backends", "get_backend", "register_backend",
    "build_model_tiles", "combine_tiles_density_shuffle", "random_augmentation",
    "make_check_annotation_classified_image", "make_cmap_legend", "make_confusion_matrix",
    "test_model_performance",
    "deeplab_classification", "load_model", "semanticseg", "train_deeplab",
    "SegmentationConfig", "archive_model", "train_image_segmentation",
]
