import torch
import clip
import ollama
from torchvision.datasets import OxfordIIITPet
from torch.utils.data import DataLoader
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# === 配置 ===
OLLAMA_MODEL = "qwen2.5:7b"
ALPHA = 0.6
# ===========

device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

# 加载数据
dataset = OxfordIIITPet(root="./data", split="test", transform=preprocess, download=True)
# 同时加载一个原始图像的数据集，方便画图
raw_dataset = OxfordIIITPet(root="./data", split="test", download=True)

classes = [c.replace("_", " ") for c in dataset.classes]

# --- 快速生成/硬编码描述 (为了节省时间，这里仅演示逻辑，建议你用之前的 cached 描述) ---
# 这里我们假设你已经有了 text_features，实际运行建议把 eval_pets.py 里的生成逻辑复制过来
# 或者为了简单，我们先用简略版跑通可视化逻辑
print("正在准备文本特征...")
baseline_prompts = [f"A photo of a {c}, a type of pet." for c in classes]
# 注意：正式用的时候，这里要换成你 eval_pets.py 里那个精心生成的 llm_prompts
llm_prompts = [f"A photo of a {c}, characterized by specific breed features." for c in classes]

text_inputs_base = torch.cat([clip.tokenize(p) for p in baseline_prompts]).to(device)
text_inputs_llm = torch.cat([clip.tokenize(p) for p in llm_prompts]).to(device)

with torch.no_grad():
    feats_base = model.encode_text(text_inputs_base)
    feats_base /= feats_base.norm(dim=-1, keepdim=True)
    feats_our = model.encode_text(text_inputs_llm)
    feats_our /= feats_our.norm(dim=-1, keepdim=True)

print("正在寻找成功案例...")
# 逐张寻找：基线错了，但融合对了的图
loader = DataLoader(dataset, batch_size=1, shuffle=True)  # 一张张看

found_count = 0
target_count = 3  # 我们要找 3 张图

with torch.no_grad():
    for i, (image, label) in enumerate(loader):
        if found_count >= target_count: break

        image = image.to(device)
        label_idx = label.item()

        # 计算
        img_feat = model.encode_image(image)
        img_feat /= img_feat.norm(dim=-1, keepdim=True)

        l_base = (100.0 * img_feat @ feats_base.T)
        l_fusion = (1 - ALPHA) * l_base + ALPHA * (100.0 * img_feat @ feats_our.T)

        p_base = l_base.argmax(dim=-1).item()
        p_fusion = l_fusion.argmax(dim=-1).item()

        # 核心判断逻辑：基线错 AND 融合对
        if p_base != label_idx and p_fusion == label_idx:
            print(f"找到一张! 真实: {classes[label_idx]} | 基线误判: {classes[p_base]}")

            # 保存图片
            raw_img, _ = raw_dataset[i]  # 获取原始图片对象
            plt.figure(figsize=(5, 5))
            plt.imshow(raw_img)
            plt.title(f"True: {classes[label_idx]}\nBase: {classes[p_base]} (X)\nOurs: {classes[label_idx]} (O)")
            plt.axis("off")
            plt.savefig(f"success_case_{found_count}.png")
            print(f"已保存: success_case_{found_count}.png")
            found_count += 1