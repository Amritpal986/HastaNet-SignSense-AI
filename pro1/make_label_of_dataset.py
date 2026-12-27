import os
import json

DATASET_PATH = 'dataset'
classes = sorted(os.listdir(DATASET_PATH))
label_map = {cls: idx for idx, cls in enumerate(classes)}

with open("labels.json", "w") as f:
    json.dump(label_map, f)

print("✅ Label mapping saved to labels.json")
