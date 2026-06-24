import torch
import clip
import ollama
from torchvision.datasets import OxfordIIITPet
from torch.utils.data import DataLoader
from tqdm import tqdm

# ================= 配置区域 =================
OLLAMA_MODEL = "qwen2.5:7b"
BATCH_SIZE = 32
limit_batches = 1000  # 跑全量
ALPHA = 0.5  # 融合权重 (0.5 表示两者同等重要)
# ===========================================

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"--- 复现 CuPL 论文 | 设备: {device} ---")

# 1. 加载 CLIP
print("正在加载 CLIP 模型...")
model, preprocess = clip.load("ViT-B/32", device=device)

# 2. 准备数据集
print("正在加载 Oxford Pets 测试集...")
try:
    dataset = OxfordIIITPet(root="./data", split="test", transform=preprocess, download=True)
except RuntimeError:
    print("数据集可能已损坏或下载不完整，尝试重新下载...")
    dataset = OxfordIIITPet(root="./data", split="test", transform=preprocess, download=True)

classes = [c.replace("_", " ") for c in dataset.classes]
print(f"检测到 {len(classes)} 个类别。")

# 3. 定义数据加载器
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

# ================= 论文核心复现：CuPL Prompt 生成 =================
cupl_templates = [
    "Describe what a pet {} looks like:",
    "Describe a pet {}:",
    "What are the identifying characteristics of a pet {}?"
]

print("\n--- 正在生成 CuPL 定制化描述 ---")
class_prompts = {}

for cls in tqdm(classes, desc="询问 Ollama 中"):
    class_prompts[cls] = []
    for template in cupl_templates:
        question = template.format(cls)
        try:
            # 增加一点 Prompt 约束，防止 "Apet" 这种单词粘连
            response = ollama.chat(model=OLLAMA_MODEL, messages=[
                {'role': 'user', 'content': f"{question} Answer in one clear sentence. Do not repeat the question."}
            ])
            desc = response['message']['content'].strip()
            desc = desc.replace('\n', ' ')
            if not desc.endswith('.'): desc += '.'
            class_prompts[cls].append(desc)
        except:
            class_prompts[cls].append(f"A photo of a {cls}.")

# 打印样例，确认生成的质量
print(f"\n[样例] {classes[0]} 描述:")
print(f"  - {class_prompts[classes[0]][0]}")

# ================= 编码特征 =================
print("\n正在编码文本特征...")
with torch.no_grad():
    # 1. 编码基线 (Standard Prompts)
    baseline_texts = [f"a photo of a {c}, a type of pet." for c in classes]
    text_inputs_base = torch.cat([clip.tokenize(p) for p in baseline_texts]).to(device)
    feats_base = model.encode_text(text_inputs_base)
    feats_base /= feats_base.norm(dim=-1, keepdim=True)

    # 2. 编码 CuPL 描述 (Ours)
    feats_cupl_list = []
    for cls in classes:
        prompts = class_prompts[cls]
        # 截断过长的描述，防止报错
        tokens = clip.tokenize(prompts, truncate=True).to(device)
        class_embeddings = model.encode_text(tokens)
        class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)

        # Mean pooling (取平均)
        mean_embedding = class_embeddings.mean(dim=0)
        mean_embedding /= mean_embedding.norm()
        feats_cupl_list.append(mean_embedding)

    feats_cupl = torch.stack(feats_cupl_list)

# ================= 开始评估 (Ensemble) =================
print(f"\n--- 开始最终评估 (Appendix E 策略) ---")

correct_base = 0
correct_cupl = 0
correct_ensemble = 0
total = 0

with torch.no_grad():
    for i, (images, labels) in enumerate(tqdm(dataloader)):
        if i >= limit_batches: break

        images = images.to(device)
        labels = labels.to(device)

        image_features = model.encode_image(images)
        image_features /= image_features.norm(dim=-1, keepdim=True)

        # 计算 Logits
        logits_base = 100.0 * image_features @ feats_base.T
        logits_cupl = 100.0 * image_features @ feats_cupl.T

        # 核心融合步骤：Standard + CuPL
        logits_ensemble = logits_base + logits_cupl

        # 统计正确数
        correct_base += (logits_base.argmax(dim=-1) == labels).sum().item()
        correct_cupl += (logits_cupl.argmax(dim=-1) == labels).sum().item()
        correct_ensemble += (logits_ensemble.argmax(dim=-1) == labels).sum().item()

        total += labels.size(0)

# ================= 输出战报 =================
acc_base = 100 * correct_base / total
acc_cupl = 100 * correct_cupl / total
acc_ensemble = 100 * correct_ensemble / total

print(f"\n==================================================")
print(f"论文复现结果 (Oxford Pets | Ensemble)")
print(f"--------------------------------------------------")
print(f"1. Standard Baseline:      {acc_base:.2f}%")
print(f"2. CuPL (Pure):            {acc_cupl:.2f}%")
print(f"3. CuPL + Standard (Ens.): {acc_ensemble:.2f}%")
print(f"--------------------------------------------------")

if acc_ensemble > acc_base:
    print(f"复现成功! 准确率提升: +{acc_ensemble - acc_base:.2f}%")
    print(f"结论: 融合策略 (Ensemble) 有效解决了纯描述不稳定的问题。")
else:
    print(f"仍需分析，差异为: {acc_ensemble - acc_base:.2f}%")
print(f"==================================================")