"""DeiT small with random weights, three initialisations, saved next to the pretrained one."""
import torch; from models import BASE
from transformers import ViTConfig, ViTForImageClassification
for s in (1, 2, 3):
    torch.manual_seed(s); ViTForImageClassification(ViTConfig.from_pretrained(f"{BASE}/models/deit-small")).save_pretrained(f"{BASE}/models/deit-untrained-{s}")
