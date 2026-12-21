# Evaluate the files in a folder.
"""
normalize_zeroscore2() is used for art prediction.
"""
import os
import sys

import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import matplotlib.pyplot as plt
import re
import torch
import torch.nn.functional as F
from torchvision.models import inception_v3
import numpy as np
from scipy import linalg

min_art_vals = [0, 0, 0, 0, 0, ]
max_art_vals = [1999, 3029, 3564, 3503, 3905 ]




def calculate_metrics(folder_path):
    # List all files in the folder.
    files = os.listdir(folder_path)

    # Select prediction files (samples) and ground-truth files (diff_gt).
    pred_files = [f for f in files if 'samples' in f]
    art_files = [f for f in files if 'diff_gt' in f]

    # Check that the file counts match.
    print(len(pred_files), len(art_files))
    for file in art_files:
        pred_file_path = os.path.join(folder_path, file)
        art_file_path = pred_file_path.replace( "diff_gt", "samples_cfg_scale_9.00")
        if os.path.exists(art_file_path) == False:
            print(pred_file_path)
            # os.remove(pred_file_path)

    if len(pred_files) != len(art_files):
        print("Prediction and ground-truth file counts differ.")
        return

    # Sort predictions and locate each ground-truth file by name to avoid mismatched pairs.
    pred_files.sort()

    # Initialize the PSNR and SSIM lists.
    psnr_values = []
    ssim_values = []
    fid_values = []
    rmse_values = []

    # Older logs omit _i-XX. Newer logs use it for the sample index within a batch.
    pattern = re.compile(
        r"^gs-(?P<gs>\d{6})"
        r"_e-(?P<epoch>\d{6})"
        r"_b-(?P<batch>\d{6})"
        r"(?:_i-(?P<item>\d{2}))?"
        r"_(?P<identifier>.+?)"
        r"_txt=(?P<txt>[0-9a-fA-F]+(?:x[0-9a-fA-F]+)*)"
        r"_slice=(?P<slice>[-+]?\d+(?:\.\d+)?)"
        r"_patient=(?P<patient>[a-zA-Z0-9_]+)"
        r"_order=(?P<order>[-+]?\d+(?:\.\d+)?)"
        r"\.npy$"
    )

    for pred_file in pred_files:
        art_file = pred_file.replace("samples_cfg_scale_9.00", "diff_gt")
        pred_path = os.path.join(folder_path, pred_file)
        art_path = os.path.join(folder_path, art_file)

        match = pattern.fullmatch(pred_file)
        if not match:
            print(f"No Match: {pred_file}")
            continue

        if not os.path.exists(art_path):
            print(f"Missing ground-truth file: {art_path}")
            continue

        order = int(float(match.group("order")))
        if order == 0:
            continue
        if not 0 <= order < len(max_art_vals):
            print(f"Order out of range: {order}, file: {pred_file}")
            continue

        pred_image = np.load(pred_path)
        fid_pred = pred_image
        pred_image = (pred_image + 1.0) / 2.0
        min_val = 0
        max_val = max_art_vals[order]
        inverse_art = pred_image * (max_val - min_val) + min_val
        pred_image = inverse_art[0]

        art_image = np.load(art_path)
        fid_art = art_image
        art_image = (art_image + 1.0) / 2.0
        min_val = 0
        max_val = max_art_vals[order]
        inverse_art = art_image * (max_val - min_val) + min_val
        art_image = inverse_art[0]


        # plt.title('pred')
        # plt.imshow(pred_image, cmap='gray')
        # plt.colorbar()
        # plt.show()
        # plt.imshow(art_image, cmap='gray')
        # plt.colorbar()
        # plt.show()

        # Check that the image dimensions match.
        if pred_image.shape != art_image.shape:
            print(f"Files {pred_file} and {art_file} have different image dimensions.")
            continue

        # Compute PSNR and SSIM.
        psnr_value = psnr(pred_image, art_image, data_range=pred_image.max() - pred_image.min())
        if len(pred_image.shape) == 2:  # Grayscale image
            ssim_value = ssim(pred_image, art_image, data_range=pred_image.max() - pred_image.min())
        else:  # Color image
            ssim_value = ssim(pred_image, art_image, data_range=pred_image.max() - pred_image.min(), multichannel=True)

        # Compute the root mean square error (RMSE).
        diff = pred_image.astype(np.float64) - art_image.astype(np.float64)
        mse_value = np.mean(diff ** 2)
        rmse_value = float(np.sqrt(mse_value))

        # Store the results.
        rmse_values.append(rmse_value)

        # Store the results.
        psnr_values.append(psnr_value)
        ssim_values.append(ssim_value)

        print(f"Files {pred_file} and {art_file} - PSNR: {psnr_value:.2f}, SSIM: {ssim_value:.2f}")

    # Compute the average PSNR and SSIM.
    if psnr_values and ssim_values:
        avg_psnr = np.mean(psnr_values)
        avg_ssim = np.mean(ssim_values)
        avg_rmse = np.mean(rmse_values)
        print(f"Average PSNR: {avg_psnr:.2f}, Average SSIM: {avg_ssim:.4f}, Average RMSE: {avg_rmse:.4f}")


if __name__ == "__main__":
    if sys.platform.startswith("linux"):
        folder_path = r"/media/volume/Data2_2/Codes/Duke_ControlNet/logs/image_log_1.1.10.10/predictall_order_ep4_test/test"
    # print(folder_path)
    calculate_metrics(folder_path)
    print(folder_path)
