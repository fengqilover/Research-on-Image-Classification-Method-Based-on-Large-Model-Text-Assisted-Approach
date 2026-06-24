import torch
import clip
import ollama
from torchvision.datasets import CIFAR100  # <--- 改成 CIFAR100
from torch.utils.data import DataLoader
from tqdm import tqdm

# ================= 配置区域 =================
OLLAMA_MODEL = "qwen2.5:7b"
BATCH_SIZE = 32
limit_batches = 10  # 跑多一点，CIFAR100类别多，数据太少看不出效果
ALPHA = 0.5  # 细粒度分类，LLM的知识很重要，权重给回 0.5
# ===========================================

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"--- 实验环境: {device} ---")

print("正在加载 CLIP 模型...")
model, preprocess = clip.load("ViT-B/32", device=device)

# CIFAR-100 的 100 个类别
cifar100 = CIFAR100(root="./data", download=True)
classes = cifar100.classes
print(f"--- 检测到 {len(classes)} 个类别 (CIFAR-100) ---")

# --- 1. 准备基线 (Baseline) ---
print("\n--- [Baseline] 准备基线文本 ---")
# 加上 "a type of" 有助于 CIFAR100 这种细分类
baseline_prompts = [f"A photo of a {c}, a type of object." for c in classes]
text_inputs_baseline = torch.cat([clip.tokenize(p) for p in baseline_prompts]).to(device)

# --- 2. 准备你的方法 (Ours: 知识增强) ---
print("\n--- [Ours] 正在构建大模型知识库 (这需要一点时间) ---")
llm_prompts = []

# 为了节省大家时间，如果已经跑过一次，可以把下面这个循环注释掉，直接用保存的列表
# 但第一次跑必须运行
for i, cls in enumerate(classes):
    # 针对细粒度分类的 Prompt：要求区别性特征
    prompt = (
        f"Briefly describe the unique visual features of a '{cls}' that distinguish it from similar objects. "
        f"Focus on shape, texture, and key parts. "
        f"Format: A photo of a {cls}, which has [features]. "
        f"One sentence only. No intro."
    )

    try:
        # 简单打印进度，不然以为卡死了
        if i % 10 == 0: print(f"正在生成第 {i}/{len(classes)} 个类别的描述...")

        response = ollama.chat(model=OLLAMA_MODEL, messages=[{'role': 'user', 'content': prompt}])
        desc = response['message']['content'].replace('\n', ' ').strip()
        # 清洗
        if ":" in desc: desc = desc.split(":")[-1].strip()
        if '"' in desc: desc = desc.replace('"', '')

        llm_prompts.append(desc)
    except:
        llm_prompts.append(f"A photo of a {cls}")

# 打印几个例子看看质量
print(f"\n[样例] {classes[0]}: {llm_prompts[0]}")
print(f"[样例] {classes[50]}: {llm_prompts[50]}")

text_inputs_llm = torch.cat([clip.tokenize(p, truncate=True) for p in llm_prompts]).to(device)

# 预先编码
with torch.no_grad():
    feats_base = model.encode_text(text_inputs_baseline)
    feats_base /= feats_base.norm(dim=-1, keepdim=True)

    feats_our = model.encode_text(text_inputs_llm)
    feats_our /= feats_our.norm(dim=-1, keepdim=True)

# 加载数据
dataset = CIFAR100(root="./data", train=False, transform=preprocess, download=True)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

# --- 开始评估 ---
print(f"\n--- 开始 CIFAR-100 对比评估 (Alpha={ALPHA}) ---")
correct_base = 0
correct_our = 0
correct_fusion = 0
total = 0

with torch.no_grad():
    for i, (images, labels) in enumerate(tqdm(dataloader)):
        if i >= limit_batches: break

        images = images.to(device)
        labels = labels.to(device)

        image_features = model.encode_image(images)
        image_features /= image_features.norm(dim=-1, keepdim=True)

        logits_base = (100.0 * image_features @ feats_base.T)
        logits_our = (100.0 * image_features @ feats_our.T)

        # 融合
        logits_fusion = (1 - ALPHA) * logits_base + ALPHA * logits_our

        correct_base += (logits_base.argmax(dim=-1) == labels).sum().item()
        correct_our += (logits_our.argmax(dim=-1) == labels).sum().item()
        correct_fusion += (logits_fusion.argmax(dim=-1) == labels).sum().item()

        total += labels.size(0)

acc_base = 100 * correct_base / total
acc_our = 100 * correct_our / total
acc_fusion = 100 * correct_fusion / total

print(f"\n================ CIFAR-100 最终战报 ================")
print(f"测试数量: {total} 张图片")
print(f"--------------------------------------------------")
print(f"1. 基线 (Baseline):      {acc_base:.2f}%")
print(f"2. 仅描述 (Ours):        {acc_our:.2f}%")
print(f"3. 融合 (Fusion):        {acc_fusion:.2f}%")
print(f"--------------------------------------------------")
diff = acc_fusion - acc_base
if diff > 0:
    print(f"🚀 逆风翻盘! 提升: +{diff:.2f}%")
    print("💡 结论: 在细粒度分类任务上，文本知识辅助效果显著！")
else:
    print(f"📉 差距: {diff:.2f}%")
print(f"==================================================")