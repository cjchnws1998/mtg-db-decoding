# External datasets

Obtain ICDAR2015 from the [official challenge](https://rrc.cvc.uab.es/?ch=4),
Total-Text from the [authors' repository](https://github.com/cs-chan/Total-Text-Dataset),
and MSRA-TD500/HUST-TR400 through the links in the
[DB authors' repository](https://github.com/MhLiao/DB#data-preparation).

Expected relative structure

```text
datasets/ICDAR2015/ch4_training_images/
datasets/ICDAR2015/ch4_training_localization_transcription_gt/
datasets/ICDAR2015/ch4_test_images/
datasets/ICDAR2015/ch4_test_localization_transcription_gt/
datasets/TotalText/totaltext_images/Images/Train/
datasets/TotalText/totaltext_images/Images/Test/
datasets/TotalText/totaltext_gt_refined/Train/
datasets/TotalText/totaltext_gt_legacy_mat/Groundtruth/Polygon/Test/
datasets/MSRA-TD500/train/
datasets/MSRA-TD500/test/
```

Total-Text uses refined training annotations and legacy polygon MAT test labels,
as recorded by the original experiment. This mixed version must be reproduced
explicitly. The train/validation image names and split seed 42 are in splits.
Training seeds 1 and 2 reuse the same split.

splits/duplicates.csv records TR400 exclusions and the corresponding TD500 test
images. Both sides were independently hashed and directly compared byte for byte.
TR400 originals were read from TD_TR_official.zip. All three pairs are identical.

The td500tr split lists the original 667-image training set and the unchanged
30-image validation set. Evaluation looks up those 30 names in the TD500 train
directory. Dataset photographs and annotation files are not distributed.
