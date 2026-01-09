import torch # type: ignore
from PIL import Image # type: ignore
import argparse
from model import model, test_transforms

def predict(model, image_path: str) -> int:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model.to(device)
    model.eval()

    # Load and preprocess the image
    image = Image.open(image_path).convert("RGB")
    input_tensor = test_transforms(image).unsqueeze(0).to(device)

    # Perform prediction
    with torch.no_grad():
        logits = model(input_tensor)
        y_pred = torch.argmax(logits, dim=1)

    return y_pred.item()

def load_model(model_path: str):
    saved_model = torch.load("checkpoints/best_model.pth", map_location="cpu")
    model.load_state_dict(saved_model['model_state_dict'])

    return model

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Predict using EfficientNetV2-S on Food-101 dataset")
    parser.add_argument("--model_path", type=str, default="checkpoints/best_model.pth", help="Path to the saved model checkpoint")
    parser.add_argument("--image_path", type=str, default="./data/sample_data/pizza.jpeg", help="Path to the input image for prediction")
    args = parser.parse_args()

    with open("./data/food-101/meta/labels.txt") as f:
        labels = f.read().splitlines()

    image = args.image_path
    model = load_model(args.model_path)
    prediction = predict(model, image)
    print(f"Predicted class: {labels[prediction]} (index: {prediction})")
