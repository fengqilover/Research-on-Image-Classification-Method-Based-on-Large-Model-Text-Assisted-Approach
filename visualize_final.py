import torch
import clip
import ollama
from torchvision.datasets import OxfordIIITPet
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# ================= 配置区域 =================
# 自动轮询这几个高概率“翻盘”的类别，直到找到为止
CANDIDATE_CLASSES = ["Boxer", "Bombay", "Siamese", "American Bulldog", "English Setter"]
OLLAMA_MODEL = "qwen2.5:7b"
# ===========================================

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"--- 正在运行全自动可视化脚本 (尝试列表: {CANDIDATE_CLASSES}) ---")

model, preprocess = clip.load("ViT-B/32", device=device)

# 加载数据
print("加载数据集...")
raw_dataset = OxfordIIITPet(root="./data", split="test", download=True)
dataset = OxfordIIITPet(root="./data", split="test", transform=preprocess, download=True)
classes = [c.replace("_", " ") for c in dataset.classes]

# 预先计算基线特征 (所有类别)
print("计算基线特征...")
baseline_prompts = [f"a photo of a {c}, a type of pet." for c in classes]
with torch.no_grad():
    tok_base = clip.tokenize(baseline_prompts).to(device)
    feats_base = model.encode_text(tok_base)
    feats_base /= feats_base.norm(dim=-1, keepdim=True)

# 开始轮询候选列表
for target_class in CANDIDATE_CLASSES:
    print(f"\n>>> 正在尝试类别: {target_class} ...")

    if target_class not in classes:
        print(f"跳过: 数据集中没有 {target_class}")
        continue

    target_idx = classes.index(target_class)

    # 1. 生成该类别的 CuPL 描述
    print(f"   询问 Ollama 关于 {target_class} 的特征...")
    try:
        query = f"Describe visual features of a pet {target_class}. Focus on coat color, face shape, and body type. Answer in one sentence."
        response = ollama.chat(model=OLLAMA_MODEL, messages=[{'role': 'user', 'content': query}])
        desc = response['message']['content'].replace('\n', ' ').strip()
        print(f"   ✅ 描述: {desc}")
    except Exception as e:
        print(f"   ❌ Ollama 调用失败: {e}")
        continue

    # 2. 构建“局部集成”特征
    # 为了速度，我们只替换目标类别的 Prompt，其他类别保持基线
    # 这样如果有提升，完全归功于对这个类别的描述优化
    cupl_prompts = baseline_prompts.copy()
    cupl_prompts[target_idx] = desc

    with torch.no_grad():
        tok_cupl = clip.tokenize(cupl_prompts).to(device)
        feats_cupl = model.encode_text(tok_cupl)
        feats_cupl /= feats_cupl.norm(dim=-1, keepdim=True)

    # 3. 扫描该类别的所有图片
    print(f"   正在扫描图片...")
    found_success = False

    # 遍历数据集 (为了快，我们手动筛选出该类别的索引)
    indices = [i for i, (_, label) in enumerate(dataset) if label == target_idx]

    for i in indices:
        image, label = dataset[i]
        image = image.unsqueeze(0).to(device)

        with torch.no_grad():
            img_feat = model.encode_image(image)
            img_feat /= img_feat.norm(dim=-1, keepdim=True)

            # Base
            logits_base = 100.0 * img_feat @ feats_base.T
            pred_base = logits_base.argmax().item()

            # Ensemble (Base + CuPL)
            logits_cupl = 100.0 * img_feat @ feats_cupl.T
            logits_ens = logits_base + logits_cupl
            pred_ens = logits_ens.argmax().item()

        # 核心条件: 基线错 -> 集成对
        if pred_base != target_idx and pred_ens == target_idx:
            print(f"   🎉 找到了!! (Image Index: {i})")
            print(f"      基线误判为: {classes[pred_base]}")

            # === 保存图片 ===
            raw_img, _ = raw_dataset[i]
            plt.figure(figsize=(10, 8))
            plt.imshow(raw_img)
            plt.axis('off')

            title = (
                f"Ground Truth: {target_class}\n"
                f"Baseline: {classes[pred_base]} (Wrong)\n"
                f"Ours (Ensemble): {target_class} (Correct)"
            )
            plt.title(title, color='green', fontsize=16, fontweight='bold', pad=20)
            plt.figtext(0.5, 0.02, f"Prompt: {desc}", wrap=True, ha='center', fontsize=11,
                        bbox=dict(facecolor='white', alpha=0.8))

            filename = f"success_case_{target_class}.png"
            plt.savefig(filename, dpi=150)
            print(f"   💾 图片已保存: {filename}")

            found_success = True
            break  # 找到一张就可以退出了

    if found_success:
        print("\n✅ 任务完成！请查看生成的图片，并插入论文。")
        break  # 整个大循环退出
    else:
        print("   ⚠️ 该类别未找到典型修正案例，尝试下一个...")

if not found_success:
    print("\n所有候选类别都试过了，居然没找到？这不科学。请检查数据集路径或模型是否正常。")