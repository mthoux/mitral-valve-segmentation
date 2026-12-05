"""mvseg: mitral valve segmentation.

The reusable building blocks of the project (the "toolbox"):
    config     paths and shared settings
    io         reading the course files, encoding masks for the Kaggle CSV
    data       train/validation split and the PyTorch Dataset
    model      the U-Net
    losses     IoU metric and BCE + Dice loss
    visualize  optional live view of the predictions during training

The scripts that USE these blocks (prepare data, train, predict) are in scripts/.
"""
