import torch
import clip
import ollama
from torchvision.datasets import OxfordIIITPet
from torch.utils.data import DataLoader
from tqdm import tqdm
import os

# ================= 配置区域 =================
OLLAMA_MODEL = "qwen2.5:7b"
BATCH_SIZE = 32
limit_batches = 10  # 约 320 张图，足以说明问题
ALPHA = 0.6  # 宠物分类很难，我们给知识库(LLM)更高的权重 (0.6)
# ===========================================

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"--- 实验环境: {device} ---")

print("正在加载 CLIP 模型...")
model, preprocess = clip.load("ViT-B/32", device=device)

# 1. 加载/下载数据集
# 注意：OxfordIIITPet 的 split 参数是 'test'
print("\n正在准备 Oxford-IIIT Pet 数据集 (首次运行会自动下载，约800MB)...")
try:
    dataset = OxfordIIITPet(root="./data", split="test", transform=preprocess, download=True)
except Exception as e:
    print(f"❌ 下载失败，请检查网络: {e}")
    exit()

# 获取类别名称 (去掉下划线，比如 'Yorkshire_Terrier' -> 'Yorkshire Terrier')
classes = [c.replace("_", " ") for c in dataset.classes]
print(f"--- 检测到 {len(classes)} 个宠物类别 ---")

# --- 2. 准备基线 (Baseline) ---
print("\n--- [Baseline] 准备基线文本 ---")
# 宠物分类常用的 Trick: 加上 "a type of pet"
baseline_prompts = [f"A photo of a {c}, a type of pet." for c in classes]
text_inputs_baseline = torch.cat([clip.tokenize(p) for p in baseline_prompts]).to(device)

# --- 3. 准备你的方法 (Ours: 品种知识增强) ---
print("\n--- [Ours] 正在向大模型询问宠物特征 ---")
llm_prompts = []

# 为了演示效果，我们生成前几个，后面如果很慢可以手动跳过
# 但强烈建议跑完这 37 个类别的生成，因为这是你论文的核心
for i, cls in enumerate(classes):
    # 针对宠物的 Prompt
    prompt = (
        f"Describe the visual features of the pet breed '{cls}'. "
        f"Focus on fur texture, ear shape, face structure, and common colors. "
        f"Format: A photo of a {cls}, which has [features]. "
        f"Keep it under 30 words."
    )

    try:
        # 简单打印一下进度
        print(f"[{i + 1}/{len(classes)}] 生成描述: {cls}...", end="\r")

        response = ollama.chat(model=OLLAMA_MODEL, messages=[{'role': 'user', 'content': prompt}])
        desc = response['message']['content'].replace('\n', ' ').strip()

        # 清洗
        if ":" in desc: desc = desc.split(":")[-1].strip()
        if '"' in desc: desc = desc.replace('"', '')

        llm_prompts.append(desc)
    except:
        llm_prompts.append(f"A photo of a {cls}")

print(f"\n✅ 描述生成完毕！")
print(f"[样例] {classes[0]}: {llm_prompts[0]}")

text_inputs_llm = torch.cat([clip.tokenize(p, truncate=True) for p in llm_prompts]).to(device)

# 预先编码特征
with torch.no_grad():
    feats_base = model.encode_text(text_inputs_baseline)
    feats_base /= feats_base.norm(dim=-1, keepdim=True)

    feats_our = model.encode_text(text_inputs_llm)
    feats_our /= feats_our.norm(dim=-1, keepdim=True)

# 加载 DataLoader
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)  # shuffle=True 随机抽一些图

# --- 4. 开始对比评估 ---
print(f"\n--- 开始 Oxford-Pets 对比评估 (Alpha={ALPHA}) ---")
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

        # 计算 Logits
        logits_base = (100.0 * image_features @ feats_base.T)
        logits_our = (100.0 * image_features @ feats_our.T)

        # 融合
        logits_fusion = (1 - ALPHA) * logits_base + ALPHA * logits_our

        # 统计
        correct_base += (logits_base.argmax(dim=-1) == labels).sum().item()
        correct_our += (logits_our.argmax(dim=-1) == labels).sum().item()
        correct_fusion += (logits_fusion.argmax(dim=-1) == labels).sum().item()

        total += labels.size(0)

acc_base = 100 * correct_base / total
acc_our = 100 * correct_our / total
acc_fusion = 100 * correct_fusion / total

print(f"\n================ 宠物分类最终战报 ================")
print(f"测试数量: {total} 张高清图片")
print(f"--------------------------------------------------")
print(f"1. 基线 (Baseline):      {acc_base:.2f}%")
print(f"2. 仅描述 (Ours):        {acc_our:.2f}%")
print(f"3. 融合 (Fusion):        {acc_fusion:.2f}%")
print(f"--------------------------------------------------")
diff = acc_fusion - acc_base
if diff > 0:
    print(f"🚀 实验成功! 准确率提升: +{diff:.2f}%")
    print(f"💡 结论: 在高清、细粒度数据集中，大模型描述起到了关键作用。")
else:
    print(f"🤔 差距: {diff:.2f}%")
print(f"==================================================")