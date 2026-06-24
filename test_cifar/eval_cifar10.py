import torch
import clip
import ollama
from torchvision.datasets import CIFAR10
from torch.utils.data import DataLoader
from tqdm import tqdm

# ================= 配置区域 =================
OLLAMA_MODEL = "qwen2.5:7b"
BATCH_SIZE = 32
limit_batches = 5
ALPHA = 0.3  # 【策略调整】基线很强，我们让 LLM 只占 30% 的话语权，起"修正"作用
# ===========================================

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"--- 实验环境: {device} ---")

print("正在加载 CLIP 模型...")
model, preprocess = clip.load("ViT-B/32", device=device)

cifar10_classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']

# --- 1. 准备基线 (Baseline) ---
print("\n--- [Baseline] 准备基线文本 ---")
baseline_prompts = [f"A photo of a {c}" for c in cifar10_classes]
text_inputs_baseline = torch.cat([clip.tokenize(p) for p in baseline_prompts]).to(device)

# --- 2. 准备你的方法 (Ours: 句子模板增强版) ---
print("\n--- [Ours] 正在构建大模型知识库 (句子包装版) ---")
llm_prompts = []
for cls in cifar10_classes:
    # 1. 先获取特征词
    prompt = (
        f"List 5 distinct visual attributes of a '{cls}'. "
        f"Format: comma-separated list of adjectives and nouns. "
        f"Do not use the word '{cls}' in the list. "
        f"Example: 'wings, cockpit, metal fuselage, landing gear'."
    )

    try:
        response = ollama.chat(model=OLLAMA_MODEL, messages=[{'role': 'user', 'content': prompt}])
        desc = response['message']['content'].replace('\n', ' ').strip()
        if ":" in desc: desc = desc.split(":")[-1].strip()

        # 【核心修改】：将关键词包装成自然句子
        # 变成: "A photo of a [class], which is characterized by [features]."
        final_prompt = f"A photo of a {cls}, which is characterized by {desc}."

        print(f"✅ {cls}: {final_prompt}")
        llm_prompts.append(final_prompt)
    except:
        llm_prompts.append(f"A photo of a {cls}")

text_inputs_llm = torch.cat([clip.tokenize(p, truncate=True) for p in llm_prompts]).to(device)

# 预先编码
with torch.no_grad():
    feats_base = model.encode_text(text_inputs_baseline)
    feats_base /= feats_base.norm(dim=-1, keepdim=True)

    feats_our = model.encode_text(text_inputs_llm)
    feats_our /= feats_our.norm(dim=-1, keepdim=True)

# 加载数据
dataset = CIFAR10(root="./data", train=False, transform=preprocess, download=True)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

# --- 开始评估 ---
print(f"\n--- 开始最终对比评估 (Alpha={ALPHA}) ---")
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

        # 融合逻辑
        logits_fusion = (1 - ALPHA) * logits_base + ALPHA * logits_our

        correct_base += (logits_base.argmax(dim=-1) == labels).sum().item()
        correct_our += (logits_our.argmax(dim=-1) == labels).sum().item()
        correct_fusion += (logits_fusion.argmax(dim=-1) == labels).sum().item()

        total += labels.size(0)

acc_base = 100 * correct_base / total
acc_our = 100 * correct_our / total
acc_fusion = 100 * correct_fusion / total

print(f"\n================ 最终对比报告 ================")
print(f"测试数量: {total} 张图片")
print(f"--------------------------------------------")
print(f"1. 基线 (Baseline):      {acc_base:.2f}%")
print(f"2. 句子增强 (Sentence):   {acc_our:.2f}%")
print(f"3. 融合 (Fusion):        {acc_fusion:.2f}%")
print(f"--------------------------------------------")
if acc_fusion > acc_base:
    print(f"🚀 成功提升: +{acc_fusion - acc_base:.2f}% (实验成功！)")
elif acc_fusion == acc_base:
    print(f"⚖️ 效果持平: 结果可以接受")
else:
    print(f"📉 仍有差距: {acc_fusion - acc_base:.2f}%")
print(f"============================================")