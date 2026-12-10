# LINEMOD duck photographs and camera calibration

Photographs and poses from Stefan Hinterstoisser et al., *Model Based Training, Detection and Pose Estimation of Texture-Less 3D Objects in Heavily Cluttered Scenes* (ACCV 2012). Distributed in the BOP version of LINEMOD under Creative Commons Attribution 4.0 International. [Dataset and attribution](https://bop.felk.cvut.cz/datasets/#LM) · [BOP source archive](https://huggingface.co/datasets/bop-benchmark/lm/blob/main/lm_test_bop19.zip) · [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/)

TorchGFX selected 33 photographs of object 9 from BOP scene 000009. The six-digit filenames preserve the original frame IDs. Each RGB photograph was masked with its visible-object annotation, rectified about its original optical center into an upright square view aimed at the object origin, and resampled to 160 × 160. Each rectified frame spans 132 mm at the object center. TorchGFX uses a Y-up world with coordinates (BOP X, BOP Z, −BOP Y) and one unit per 75 mm. The capture manifest gives the resulting camera eye and vertical field of view.

The train and heldout labels describe this standalone demo's split of the real capture. All 33 frames originate in the public BOP test archive. The fitter uses only the 30 frames marked train for initialization and optimization.
