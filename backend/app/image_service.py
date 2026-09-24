import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import io

# Global variables
MODEL = None
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASSES = ['Cyst', 'Normal', 'Stone', 'Tumor']

def load_image_model():
    global MODEL
    try:
        model_path = os.path.join("..", "models", "ultrasound_model.pt")
        
        # Define architecture
        MODEL = models.mobilenet_v2(pretrained=False)
        MODEL.classifier[1] = nn.Linear(MODEL.last_channel, len(CLASSES))
        
        if os.path.exists(model_path):
            MODEL.load_state_dict(torch.load(model_path, map_location=DEVICE))
            print("Ultrasound Image Model loaded successfully.")
        else:
            print("WARNING: ultrasound_model.pt not found. Using untrained dummy model.")
            
        MODEL.to(DEVICE)
        MODEL.eval()
    except Exception as e:
        print(f"Error loading image model: {e}")

def get_gradcam_heatmap(model, input_batch, target_class):
    activations = None
    gradients = None
    
    def forward_hook(module, input, output):
        nonlocal activations
        activations = output
        
    def backward_hook(module, grad_in, grad_out):
        nonlocal gradients
        gradients = grad_out[0]
        
    target_layer = model.features[-1]
    f_hook = target_layer.register_forward_hook(forward_hook)
    
    # In PyTorch 2.0+, use register_full_backward_hook
    if hasattr(target_layer, 'register_full_backward_hook'):
        b_hook = target_layer.register_full_backward_hook(backward_hook)
    else:
        b_hook = target_layer.register_backward_hook(backward_hook)
    
    # We must require grad on the input for backward hook to trigger all the way through
    input_batch.requires_grad = True
    
    model.eval()
    model.zero_grad()
    output = model(input_batch)
    
    loss = output[0, target_class]
    loss.backward()
    
    f_hook.remove()
    b_hook.remove()
    
    if gradients is None or activations is None:
        return None
        
    pooled_gradients = torch.mean(gradients, dim=[0, 2, 3])
    activations = activations[0].detach()
    
    for i in range(activations.size(0)):
        activations[i, :, :] *= pooled_gradients[i]
        
    heatmap = torch.mean(activations, dim=0).cpu().numpy()
    heatmap = np.maximum(heatmap, 0)
    
    max_val = np.max(heatmap)
    if max_val > 0:
        heatmap /= max_val
        
    return heatmap

def predict_ultrasound(image_bytes: bytes):
    if MODEL is None:
        return {"error": "Model not loaded"}

    try:
        import cv2
        import numpy as np
        # Preprocess image
        # Check if it's a DICOM file by checking magic bytes 'DICM' at offset 128
        is_dicom = len(image_bytes) > 132 and image_bytes[128:132] == b'DICM'
        
        if is_dicom:
            import pydicom
            from pydicom.filebase import DicomBytesIO
            dicom_file = pydicom.dcmread(DicomBytesIO(image_bytes))
            pixel_array = dicom_file.pixel_array
            
            # Normalize pixel array to 0-255 uint8
            if pixel_array.max() > 0:
                pixel_array = pixel_array - np.min(pixel_array)
                pixel_array = pixel_array / np.max(pixel_array)
                pixel_array = (pixel_array * 255).astype(np.uint8)
                
            # Convert to PIL Image (RGB)
            if len(pixel_array.shape) == 2:
                # Grayscale to RGB
                original_image = Image.fromarray(pixel_array).convert('RGB')
            else:
                original_image = Image.fromarray(pixel_array, 'RGB')
        else:
            original_image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
            
            # Image Validation (Only for standard non-DICOM uploads to catch random photos)
            img_np = np.array(original_image)
            r, g, b = img_np[:,:,0].astype(float), img_np[:,:,1].astype(float), img_np[:,:,2].astype(float)
            color_diff = (np.mean(np.abs(r - g)) + np.mean(np.abs(r - b)) + np.mean(np.abs(g - b))) / 3.0
            
            if color_diff > 15:
                return {
                    "prediction": "Invalid Image",
                    "confidence": 0.0,
                    "model_used": "Validation Filter (Rejected)",
                    "heatmap_base64": None
                }
        
        preprocess = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        input_tensor = preprocess(original_image)
        input_batch = input_tensor.unsqueeze(0).to(DEVICE)
        
        # We need gradients for Grad-CAM
        with torch.set_grad_enabled(True):
            output = MODEL(input_batch)
            probabilities = torch.nn.functional.softmax(output[0], dim=0)
            top_prob, top_catid = torch.max(probabilities, 0)
            
            prediction = CLASSES[top_catid.item()]
            confidence = top_prob.item()
            
            # Generate heatmap
            heatmap = get_gradcam_heatmap(MODEL, input_batch, top_catid.item())
            
        heatmap_b64 = None
        if heatmap is not None:
            # Resize heatmap to match original image
            orig_cv = cv2.cvtColor(np.array(original_image), cv2.COLOR_RGB2BGR)
            heatmap_resized = cv2.resize(heatmap, (orig_cv.shape[1], orig_cv.shape[0]))
            
            # Convert to colormap
            heatmap_resized = np.uint8(255 * heatmap_resized)
            heatmap_color = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
            
            # Superimpose
            superimposed = cv2.addWeighted(orig_cv, 0.6, heatmap_color, 0.4, 0)
            
            import base64
            # Convert to base64
            _, buffer = cv2.imencode('.jpg', superimposed)
            heatmap_b64 = base64.b64encode(buffer).decode('utf-8')
        
        return {
            "prediction": prediction,
            "confidence": float(confidence),
            "model_used": "MobileNetV2 + Grad-CAM",
            "heatmap_base64": heatmap_b64
        }
    except Exception as e:
        return {"error": str(e)}
