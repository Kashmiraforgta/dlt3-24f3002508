# SurfaceGuard AI: Industrial Surface Anomaly Segmentation

A deep learning system that inspects industrial surface images (800 x 128 px) and detects defects at the pixel level. For each image it predicts a binary segmentation mask for four defect categories (`defect_a` to `defect_d`), so one image can contain no defect, one defect, or several defects at once.

Models are trained on RLE-annotated images and scored with a weighted metric: Foreground Dice (70%), False Positive Score (20%) and Empty Prediction Accuracy (10%).

Built as part of the Deep Learning & Generative AI course project (IITM BS) using the Kaggle SurfaceGuard AI competition.

## Streamlit app

Run the image segmentation demo with `streamlit run app.py`. It uses `models.py` and the exported checkpoints/configuration in `deployment_artifacts/`. Checkpoints are tracked with Git LFS, which Git LFS-enabled clones download automatically.
