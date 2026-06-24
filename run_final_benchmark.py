import torch
import clip
import ollama
from torchvision.datasets import OxfordIIITPet, Food101, DTD, FGVCAircraft, Caltech101
from torch.utils.data import DataLoader
from tqdm import tqdm
import csv
import pandas as pd
import matplotlib.pyplot as plt
import os

# ==================== 实验核心配置 ====================
# 1. 参赛的大模型列表
MODELS = ["qwen2.5:7b", "llama3.2", "gemma2:2b"]

# 2. 参赛的 5 大数据集
DATASETS = ["OxfordPets", "Food101", "DTD", "FGVCAircraft", "Caltech101"]

# 3. Alpha 权重搜索范围 (0.0 到 1.0)
ALPHAS = [x / 10.0 for x in range(11)]

# 4. 限制图片数量 (⚠️ 导师提醒：正式挂机跑论文数据时，请务必改为 100000 ！)
LIMIT_IMAGES = 100000
# =============================================================

device = "cpu"
print(f" 启动【毕业论文终极大一统】全自动测评与绘图脚本")
print(f" 目标: 评估 {len(MODELS)}大模型 × {len(DATASETS)}大数据集 × 11组Alpha权重")

# 加载视觉大脑
print("\n[系统初始化] 正在加载 CLIP (ViT-B/32)...")
model, preprocess = clip.load("ViT-B/32", device=device)

# 用于保存最终所有结果的大列表
all_results = []


# ==================== 🛠️ 定义数据集加载与提示词引擎 ====================
def load_dataset_config(ds_name):
    if ds_name == "OxfordPets":
        ds = OxfordIIITPet(root="./data", split="test", transform=preprocess, download=True)
        cls_names = [c.replace("_", " ") for c in ds.classes]
        base_prompt = "a photo of a pet {}."
        llm_query = "Briefly describe the visual features of a pet {}. Focus on shape and color. Answer in one short sentence."

    elif ds_name == "Food101":
        ds = Food101(root="./data", split="test", transform=preprocess, download=True)
        cls_names = [c.replace("_", " ") for c in ds.classes]
        base_prompt = "a photo of a {} food."
        llm_query = "Briefly describe the visual features of a {} food. Answer in one short sentence."

    elif ds_name == "DTD":
        ds = DTD(root="./data", split="test", transform=preprocess, download=True)
        cls_names = [c.replace("_", " ") for c in ds.classes]
        base_prompt = "a photo of a {} texture."
        llm_query = "Briefly describe what a {} texture looks like. Focus on pattern. Answer in one short sentence."

    elif ds_name == "FGVCAircraft":
        ds = FGVCAircraft(root="./data", split="test", transform=preprocess, download=True)
        cls_names = [c.replace("_", " ") for c in ds.classes]
        base_prompt = "a photo of a {} aircraft."
        llm_query = "Briefly describe the visual features of a {} aircraft. Focus on shape. Answer in one short sentence."

    elif ds_name == "Caltech101":
        ds = Caltech101(root="./data", target_type="category", transform=preprocess, download=True)
        cls_names = [c.replace("_", " ") for c in ds.categories]
        base_prompt = "a photo of a {}."
        llm_query = "Briefly describe the visual appearance of a {}. Answer in one short sentence."

    return ds, cls_names, base_prompt, llm_query


# ==================== 🔄 开始全量循环测试 ====================
for ds_name in DATASETS:
    print(f"\n" + "★" * 50)
    print(f" 正在全力攻克数据集: 【{ds_name}】")
    print("★" * 50)

    try:
        dataset, classes, prompt_template, query_template = load_dataset_config(ds_name)
    except Exception as e:
        print(f" 数据集 {ds_name} 加载失败，跳过。报错信息: {e}")
        continue

    dataloader = DataLoader(dataset, batch_size=32, shuffle=False)

    cached_img_feats, cached_labels = [], []
    print(f"[{ds_name}] 正在“看图”并提取视觉特征矩阵...")
    with torch.no_grad():
        for i, (images, labels) in enumerate(tqdm(dataloader, desc="提取图像")):
            if i * 32 >= LIMIT_IMAGES: break
            img_feat = model.encode_image(images)
            img_feat /= img_feat.norm(dim=-1, keepdim=True)
            cached_img_feats.append(img_feat)
            cached_labels.append(labels)

    img_matrix = torch.cat(cached_img_feats, dim=0)
    lbl_matrix = torch.cat(cached_labels, dim=0)
    total_imgs = len(lbl_matrix)
    print(f"✅ 成功缓存 {total_imgs} 张图像的特征！")

    print(f"[{ds_name}] 正在计算基线 (Baseline) 分数...")
    base_prompts = [prompt_template.format(c) for c in classes]
    with torch.no_grad():
        tok_base = clip.tokenize(base_prompts, truncate=True).to(device)
        feats_base = model.encode_text(tok_base)
        feats_base /= feats_base.norm(dim=-1, keepdim=True)
        sim_base = 100.0 * img_matrix @ feats_base.T

    for llm_name in MODELS:
        print(f"\n  切换大模型: >>> {llm_name} <<<")

        cupl_prompts = []
        for cls in tqdm(classes, desc=f"  生成【{llm_name}】知识"):
            query = query_template.format(cls)
            try:
                res = ollama.chat(model=llm_name, messages=[{'role': 'user', 'content': query}])
                desc = res['message']['content'].replace('\n', ' ').strip()
                cupl_prompts.append(desc)
            except:
                cupl_prompts.append(prompt_template.format(cls))

        with torch.no_grad():
            tok_cupl = clip.tokenize(cupl_prompts, truncate=True).to(device)
            feats_cupl = model.encode_text(tok_cupl)
            feats_cupl /= feats_cupl.norm(dim=-1, keepdim=True)
            sim_cupl = 100.0 * img_matrix @ feats_cupl.T

        print(f"  ⚡ 正在寻找最优特征融合权重 (Alpha)...")
        for alpha in ALPHAS:
            logits_ens = (1 - alpha) * sim_base + alpha * sim_cupl
            preds = logits_ens.argmax(dim=-1)
            acc = 100 * (preds == lbl_matrix).sum().item() / total_imgs

            all_results.append({
                "Dataset": ds_name,
                "Model": llm_name,
                "Alpha": round(alpha, 1),
                "Accuracy(%)": round(acc, 2)
            })
        print(f"  ✅ {llm_name} 测试完毕！")

# ==================== 保存 CSV 数据 ====================
csv_file = "thesis_final_full_benchmark.csv"
print(f"\n" + "=" * 50)
print(f" 所有 5 个数据集测试结束，正在写入文件 {csv_file} ...")
with open(csv_file, mode='w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=["Dataset", "Model", "Alpha", "Accuracy(%)"])
    writer.writeheader()
    writer.writerows(all_results)
print("✅ CSV 数据保存成功！")

# ==================== 自动绘制折线图 ====================
print(f"\n 正在生成 5 张折线图...")
df = pd.DataFrame(all_results)
unique_datasets = df['Dataset'].unique()

# 确保保存图片的文件夹存在 (直接保存在当前目录)
output_dir = "benchmark_plots"
os.makedirs(output_dir, exist_ok=True)

for ds in unique_datasets:
    ds_df = df[df['Dataset'] == ds]
    plt.figure(figsize=(10, 6))

    for model_name in MODELS:
        model_df = ds_df[ds_df['Model'] == model_name]
        if not model_df.empty:
            plt.plot(model_df['Alpha'], model_df['Accuracy(%)'], marker='o', linewidth=2, label=model_name)

    plt.title(f"Impact of Alpha on Accuracy ({ds})", fontsize=16, fontweight='bold', pad=15)
    plt.xlabel("Alpha (Weight of LLM Knowledge)", fontsize=14)
    plt.ylabel("Accuracy (%)", fontsize=14)
    plt.legend(title="LLM Model", fontsize=12, loc='best')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()

    # 保存图片
    plot_filename = os.path.join(output_dir, f"{ds}_accuracy_curve.png")
    plt.savefig(plot_filename, dpi=200)  # 200 dpi 保证放进论文里足够高清
    plt.close()
    print(f"  已生成: {plot_filename}")