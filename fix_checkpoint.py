import torch

old_ckpt = "./models/checkpoint_best.pth"
new_ckpt = "./models/checkpoint_fixed.pth"

state = torch.load(old_ckpt, map_location="cpu")
new_state = {}

for k, v in state.items():
    new_key = "resnet." + k
    new_state[new_key] = v

torch.save(new_state, new_ckpt)

print("Checkpoint fixed and saved to:", new_ckpt)
