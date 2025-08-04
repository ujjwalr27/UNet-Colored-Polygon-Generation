import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import torchvision.transforms as T
from train import SimpleMaskUNet , IMG_SIZE , DEVICE , COLOR2IDX , PURE_COLOR_RGB 

def preprocess_input(img_path, color_name):
    img = Image.open(img_path).convert('L')
    transform = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor()])
    img_tensor = transform(img).unsqueeze(0).to(DEVICE)

    color_onehot = torch.zeros(1, len(COLOR2IDX)).to(DEVICE)
    color_onehot[0, COLOR2IDX[color_name]] = 1.0
    color_rgb = torch.tensor([PURE_COLOR_RGB[color_name]], dtype=torch.float32).to(DEVICE)

    return img_tensor, color_onehot, color_rgb

def load_simple_mask_model(model_path):
    model = SimpleMaskUNet(n_colors=len(COLOR2IDX), img_size=IMG_SIZE).to(DEVICE)
    checkpoint = torch.load(model_path, map_location=DEVICE)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded simple mask model from epoch {checkpoint.get('epoch', 'unknown')}")
        print(f"Best validation loss: {checkpoint.get('val_loss', 'unknown'):.4f}")
    else:
        model.load_state_dict(checkpoint)
        print("Loaded model (old format)")
    model.eval()
    return model

def analyze_simple_mask_results(output_img, input_img_path, color_name):
    input_img = Image.open(input_img_path).convert('L')
    input_img_resized = input_img.resize((IMG_SIZE, IMG_SIZE))
    input_array = np.array(input_img_resized)
    threshold = 0.5 * 255
    polygon_mask = input_array > threshold
    background_mask = ~polygon_mask

    output_np = output_img.squeeze(0).permute(1, 2, 0).cpu().numpy() if isinstance(output_img, torch.Tensor) else output_img

    if np.any(background_mask):
        bg_pixels = output_np[background_mask]
        bg_mean = np.mean(bg_pixels, axis=0)
        bg_error = np.mean(np.abs(bg_mean - np.array([1.0, 1.0, 1.0])))
        is_bg_white = bg_error < 0.1
    else:
        bg_mean = np.array([0, 0, 0])
        bg_error = 1.0
        is_bg_white = False

    if np.any(polygon_mask):
        poly_pixels = output_np[polygon_mask]
        poly_mean = np.mean(poly_pixels, axis=0)
        target_color = np.array(PURE_COLOR_RGB[color_name])
        poly_error = np.mean(np.abs(poly_mean - target_color))

        if color_name == 'yellow':
            is_poly_correct = poly_mean[0] > 0.8 and poly_mean[1] > 0.8 and poly_mean[2] < 0.3
        elif color_name == 'red':
            is_poly_correct = poly_mean[0] > 0.8 and poly_mean[1] < 0.3 and poly_mean[2] < 0.3
        elif color_name == 'green':
            is_poly_correct = poly_mean[0] < 0.3 and poly_mean[1] > 0.8 and poly_mean[2] < 0.3
        elif color_name == 'blue':
            is_poly_correct = poly_mean[0] < 0.3 and poly_mean[1] < 0.3 and poly_mean[2] > 0.8
        else:
            is_poly_correct = poly_error < 0.2
    else:
        poly_mean = np.array([0, 0, 0])
        poly_error = 1.0
        is_poly_correct = False

    return {
        'background_mean': bg_mean,
        'background_error': bg_error,
        'is_background_white': is_bg_white,
        'polygon_mean': poly_mean,
        'polygon_error': poly_error,
        'is_polygon_correct': is_poly_correct,
        'polygon_mask': polygon_mask,
        'background_mask': background_mask
    }

def visualize_simple_mask_results(input_img_path, color_name, output_img, save_path=None):
    input_img = Image.open(input_img_path).convert('L')
    analysis = analyze_simple_mask_results(output_img, input_img_path, color_name)
    output_np = output_img.squeeze(0).permute(1, 2, 0).cpu().numpy() if isinstance(output_img, torch.Tensor) else output_img

    target_color = np.array(PURE_COLOR_RGB[color_name])
    target_img = np.ones((IMG_SIZE, IMG_SIZE, 3))
    target_img[analysis['polygon_mask']] = target_color

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes[0, 0].imshow(input_img, cmap='gray'); axes[0, 0].set_title('Input Polygon'); axes[0, 0].axis('off')
    axes[0, 1].imshow(target_img); axes[0, 1].set_title(f'Target: {color_name.capitalize()}'); axes[0, 1].axis('off')
    axes[0, 2].imshow(np.clip(output_np, 0, 1)); axes[0, 2].set_title('Generated Result'); axes[0, 2].axis('off')
    comparison = np.concatenate([target_img[:, :IMG_SIZE//2, :], output_np[:, IMG_SIZE//2:, :]], axis=1)
    axes[0, 3].imshow(np.clip(comparison, 0, 1)); axes[0, 3].set_title('Target vs Generated'); axes[0, 3].axis('off')

    axes[1, 0].imshow(analysis['polygon_mask'], cmap='gray'); axes[1, 0].set_title('Polygon Mask'); axes[1, 0].axis('off')
    axes[1, 1].imshow(analysis['background_mask'], cmap='gray'); axes[1, 1].set_title('Background Mask'); axes[1, 1].axis('off')
    bg_img = np.ones((IMG_SIZE, IMG_SIZE, 3)) * analysis['background_mean']
    axes[1, 2].imshow(np.clip(bg_img, 0, 1)); axes[1, 2].set_title(f'Background Color\n{analysis["background_mean"]}'); axes[1, 2].axis('off')
    poly_img = np.ones((IMG_SIZE, IMG_SIZE, 3)) * analysis['polygon_mean']
    axes[1, 3].imshow(np.clip(poly_img, 0, 1)); axes[1, 3].set_title(f'Polygon Color\n{analysis["polygon_mean"]}'); axes[1, 3].axis('off')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Results saved to {save_path}")
    plt.show()
    return analysis

def test_simple_mask_model():
    print("\n🎯 TESTING SIMPLE MASK-AWARE UNET MODEL\n" + "="*60)
    model = load_simple_mask_model('simple_mask_unet.pth')

    test_cases = [
        ('/kaggle/input/dataset/dataset/validation/inputs/star.png', 'yellow', '🌟 Yellow Star'),
        ('/kaggle/input/dataset/dataset/validation/inputs/triangle.png', 'green', '🔺 Green Triangle'),
        ('/kaggle/input/dataset/dataset/validation/inputs/square.png', 'blue', '🟦 Blue Square'),
        ('/kaggle/input/dataset/dataset/validation/inputs/octagon.png', 'red', '🛑 Red Octagon')
    ]

    total_bg_correct, total_poly_correct, all_results = 0, 0, []

    for i, (img_path, color_name, desc) in enumerate(test_cases):
        print(f"\n{desc}\n" + "-" * 50)
        try:
            img_tensor, color_onehot, color_rgb = preprocess_input(img_path, color_name)
            with torch.no_grad():
                pred_img = model(img_tensor, color_onehot, color_rgb)
            analysis = visualize_simple_mask_results(img_path, color_name, pred_img,
                save_path=f'simple_mask_result_{i+1}_{color_name}_{img_path.split("/")[-1].split(".")[0]}.png')
            all_results.append({ 'shape': img_path.split('/')[-1].split('.')[0], 'color': color_name, 'analysis': analysis })
            if analysis['is_background_white']: total_bg_correct += 1
            if analysis['is_polygon_correct']: total_poly_correct += 1
        except Exception as e:
            print(f"❌ Error: {str(e)}")

    bg_acc = total_bg_correct / len(test_cases)
    poly_acc = total_poly_correct / len(test_cases)
    overall = (total_bg_correct + total_poly_correct) / (2 * len(test_cases))

    print(f"\n🏆 FINAL SIMPLE MASK RESULTS\n{'='*70}")
    print(f"Background Accuracy: {total_bg_correct}/{len(test_cases)} ({bg_acc*100:.0f}%)")
    print(f"Polygon Accuracy: {total_poly_correct}/{len(test_cases)} ({poly_acc*100:.0f}%)")
    print(f"Overall Accuracy: {overall*100:.0f}%")

    print(f"\n📊 DETAILED BREAKDOWN:")
    print(f"{'Shape':<10} {'Color':<8} {'Background':<12} {'Polygon':<12} {'Status'}")
    print("-" * 70)
    for result in all_results:
        a = result['analysis']
        bg = "✅ WHITE" if a['is_background_white'] else "❌ COLORED"
        poly = "✅ CORRECT" if a['is_polygon_correct'] else "❌ WRONG"
        status = "🎯 PERFECT" if a['is_background_white'] and a['is_polygon_correct'] else "⚠️ ISSUES"
        print(f"{result['shape']:<10} {result['color']:<8} {bg:<12} {poly:<12} {status}")

def main():
    print("🎯 SIMPLE MASK-AWARE UNET INFERENCE TEST\n" + "="*60)
    try:
        test_simple_mask_model()
    except FileNotFoundError:
        print("❌ Simple mask model not found!\nPlease train it first or check the file path.")

if __name__ == '__main__':
    main()
