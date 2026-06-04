import torch
import kornia

SMALL_CONSTANT = 1e-9

def normalize(img: torch.Tensor) -> torch.Tensor:
    img_min = img.detach().min()
    img_max = img.detach().max()
    return (img - img_min) / (img_max - img_min + SMALL_CONSTANT)

def compute_uncertainty_maps(img: torch.Tensor, gt_img: torch.Tensor, blur_weight = 0.5, kernel_size = 3) -> torch.Tensor:
    img = normalize(img)
    img_grayscale = 0.3 * img[:, :, 0] + 0.6 * img[:, :, 1] + 0.1 * img[:, :, 2]
    img_grayscale = img_grayscale.unsqueeze(0).unsqueeze(0) # [1, 1, H, W]

    gt_img = normalize(gt_img)
    gt_img_grayscale = 0.3 * gt_img[:, :, 0] + 0.6 * gt_img[:, :, 1] + 0.1 * gt_img[:, :, 2]
    gt_img_grayscale = gt_img_grayscale.unsqueeze(0).unsqueeze(0) # [1, 1, H, W]

    pred_laplacian = kornia.filters.laplacian(img_grayscale, kernel_size = 3)
    gt_laplacian = kornia.filters.laplacian(gt_img_grayscale, kernel_size = 3)
    blur_vals = torch.relu(gt_laplacian - pred_laplacian) # [1, 1, H, W]    
    edge_vals = kornia.filters.sobel(img_grayscale) # [1, 1, H, W]

    if kernel_size > 3:
        sigma = kernel_size / 3.0 # More blur than 1/6 OpenCV approximation

        blur_vals = kornia.filters.gaussian_blur2d(blur_vals,
                                                   kernel_size = (kernel_size, kernel_size),
                                                   sigma = (sigma, sigma)) # [1, 1, H, W]    
        edge_vals = kornia.filters.gaussian_blur2d(edge_vals,
                                                   kernel_size = (kernel_size, kernel_size),
                                                   sigma = (sigma, sigma)) # [1, 1, H, W]    

    blur_map = normalize(blur_vals.squeeze()) # [H, W]
    edge_map = normalize(edge_vals.squeeze()) # [H, W]

    uncertainty_map = blur_weight * blur_map + (1 - blur_weight) * edge_map
    return normalize(uncertainty_map)

def compute_multiscale_uncertainty_maps(img: torch.Tensor, gt_img: torch.Tensor):
    coarse_map = compute_uncertainty_maps(img, gt_img, blur_weight = 0.8, kernel_size = 31)
    fine_map = compute_uncertainty_maps(img, gt_img, blur_weight = 0.2, kernel_size = 3)
    return coarse_map, fine_map