import torch

def inverse_normalize(batch_images, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    """
    Inverse normalization for images that were normalized with:
    
    Args:
        batch_images: Tensor of shape (batch, channels, height, width)
        mean:  Tensor of shape (channels)
        std:  Tensor of shape (channels)
    
    Returns:
        Inverse normalized images
    """
    # Define the original mean and std
    mean = torch.tensor(mean).view(1, 3, 1, 1).to(batch_images.device)
    std = torch.tensor(std).view(1, 3, 1, 1).to(batch_images.device)
    
    # Apply inverse normalization: original = normalized * std + mean
    inverse_normalized = batch_images * std + mean
    
    # Clamp values to [0, 1] range to ensure valid image values
    inverse_normalized = torch.clamp(inverse_normalized, 0, 1)
    
    return inverse_normalized

def feature_std(batch_images):
    return torch.std(batch_images, dim=(1, 2, 3))

def rgb_to_yuv(batch_images):
    r, g, b = batch_images[:, 0, :, :], batch_images[:, 1, :, :], batch_images[:, 2, :, :]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    u = 0.492 * (b - y) + 0.5
    v = 0.877 * (r - y) + 0.5
    return y, u, v

def rgb_to_hsl(batch_images):
    r, g, b = batch_images[:, 0, :, :], batch_images[:, 1, :, :], batch_images[:, 2, :, :]
    max_val, max_idx = torch.max(batch_images, dim=1)
    min_val, _ = torch.min(batch_images, dim=1)
    
    delta = max_val - min_val
    hue = torch.zeros_like(max_val)
    
    # Calculate hue for each max channel
    cond_r = (max_idx == 0) & (delta != 0)
    cond_g = (max_idx == 1) & (delta != 0)
    cond_b = (max_idx == 2) & (delta != 0)
    
    hue[cond_r] = ((g[cond_r] - b[cond_r]) / delta[cond_r]) % 6
    hue[cond_g] = ((b[cond_g] - r[cond_g]) / delta[cond_g]) + 2
    hue[cond_b] = ((r[cond_b] - g[cond_b]) / delta[cond_b]) + 4
    hue = (hue / 6) % 1  # Normalize to [0, 1)
    
    saturation = torch.where(max_val == 0, 0, delta / max_val)
    value = (max_val + min_val) / 2
    
    return hue, saturation, value

def feature_hue(h):
    h_rad = h * 2 * torch.pi  # Convert to radians
    mean_cos = torch.mean(torch.cos(h_rad), dim=(1, 2))
    mean_sin = torch.mean(torch.sin(h_rad), dim=(1, 2))
    mean_hue_rad = torch.atan2(mean_sin, mean_cos)
    mean_hue = (mean_hue_rad + 2 * torch.pi) % (2 * torch.pi)  # Ensure positive
    return mean_hue / (2 * torch.pi)  # Normalize to [0, 1)

def extract_features(batch_images):
    '''
    batch_images: B x C x H x W
    returns features: B x 6
    '''
    batch_images = inverse_normalize(batch_images)
    h, s, l = rgb_to_hsl(batch_images)
    h = feature_hue(h)
    s = torch.mean(s, dim=(-1, -2))
    l = torch.mean(l, dim=(-1, -2))
    std = feature_std(batch_images)
    y, u, v = rgb_to_yuv(batch_images)
    u = torch.mean(u, dim=(-1, -2))
    v = torch.mean(v, dim=(-1, -2))
    return torch.stack([h, s, l, std, u, v]).T