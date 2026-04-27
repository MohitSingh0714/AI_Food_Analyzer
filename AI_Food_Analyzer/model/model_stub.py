
# model_stub.py
# A small heuristic classifier for demo purposes when TensorFlow is not available.
# It inspects the dominant color channels to guess among pizza (red/yellow), burger (brownish band), salad (green).
from PIL import Image
import numpy as np

def predict_from_image(pil_image):
    img = pil_image.convert('RGB').resize((128,128))
    arr = np.array(img).astype(float)
    # compute mean colors
    r_mean = arr[:,:,0].mean()
    g_mean = arr[:,:,1].mean()
    b_mean = arr[:,:,2].mean()
    # simple heuristics
    if g_mean > r_mean + 10:
        return 2  # salad
    if r_mean > g_mean + 10:
        return 0  # pizza
    return 1  # burger as fallback
