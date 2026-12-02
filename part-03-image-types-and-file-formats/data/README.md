# Sample data

| File | What it is | Licence |
|---|---|---|
| `phantom_volume.nii.gz` | A simulated CT volume (64 x 64 x 24 voxels, spacing 3 x 3 x 5 mm, 16-bit integers) made from ellipses by `code/ct_phantom.py` and written by `code/nifti_resample.py` the first time it runs. SIMULATED: no patient is behind it, and it is not a real scan. | Created for this course; free to use and change. |

## Files the code reads but this folder does not hold
| Source | Used by | Note |
|---|---|---|
| `CT_small.dcm` from the pydicom package (`pydicom.data.get_testdata_file`) | `code/dicom_to_tensor.py` | Read from the installed pydicom package, not copied here. The pydicom project distributes its test files for testing; read the licence note in the pydicom repository before you reuse the file outside this course. |
| The cat photo `skimage.data.chelsea()` (451 x 300 pixels) from the scikit-image sample data | `code/compare_formats.py` | CC0, by Stefan van der Walt (no copyright restrictions). Loaded from the installed scikit-image package. |

Regenerate the volume at any time by deleting `phantom_volume.nii.gz` and running `python code/nifti_resample.py`.
