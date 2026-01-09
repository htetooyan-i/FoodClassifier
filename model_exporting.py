from model import model, test_transforms
import torch # type: ignore
from torch import nn
import coremltools as ct # type: ignore

with open("./data/food-101/meta/labels.txt") as f:
    class_labels = f.read().splitlines()

saved_model = torch.load("checkpoints/best_model_with_96.pth", map_location="cpu")
model.load_state_dict(saved_model['model_state_dict'])
model.to(torch.device("cpu"))
model.eval()

class FoodModelInference(nn.Module):
    def __init__(self, model, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.backbone_model = model
    
    def forward(self, X):
        logits = self.backbone_model(X)
        y_probs = torch.softmax(logits, dim=1)

        return y_probs

example_input = torch.randn(1, 3, 224, 224)
food_model = FoodModelInference(model=model)
traced_model = torch.jit.trace(food_model, example_input)
out = traced_model(example_input)

converted_model = ct.convert(
    traced_model,
    inputs=[
        ct.ImageType(
            name="input",
            shape=example_input.shape,
            scale=1/255.0,
            color_layout=ct.colorlayout.RGB
        )
    ],
    outputs=[
        ct.TensorType(name="Probabilities")
    ]
)

converted_model.save("EfficientNetV2S_Food101.mlpackage")

