"""relabel_image: chained mappings with labels missing from the image."""
import numpy as np
import SimpleITK as sitk

from pycemrg_image_analysis.utilities import relabel_image


def _relabel(arr, mapping):
    img = sitk.GetImageFromArray(np.asarray(arr, dtype=np.uint16))
    return sitk.GetArrayFromImage(relabel_image(img, mapping))


def test_swap():
    out = _relabel([[[1, 2, 0]]], {1: 2, 2: 1})
    assert out.tolist() == [[[2, 1, 0]]]


def test_chain_with_top_labels_missing():
    # CardioForm -> canonical shift-down (LA 5->4, RA 6->5, Ao 7->6, PA 8->7)
    # on a segmentation without Ao (7) and PA (8). The temporaries used to
    # start at max(image)+1 = 7 and collide with the absent source 7, which
    # sent LA to Ao's label.
    mapping = {1: 1, 2: 2, 3: 3, 5: 4, 6: 5, 7: 6, 8: 7}
    out = _relabel([[[0, 1, 2, 3, 5, 6]]], mapping)
    assert out.tolist() == [[[0, 1, 2, 3, 4, 5]]]


def test_chain_all_present():
    mapping = {5: 4, 6: 5, 7: 6, 8: 7}
    out = _relabel([[[5, 6, 7, 8]]], mapping)
    assert out.tolist() == [[[4, 5, 6, 7]]]
