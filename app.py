import streamlit as st
import torch
import clip
import ollama
from PIL import Image
import os
import sys

# 导入所有 5 个数据集
from torchvision.datasets import OxfordIIITPet, Food101, DTD, FGVCAircraft, Caltech101

# ================= 1. 页面基本设置与 Logo 顶部排版 =================
st.set_page_config(page_title="基于大模型辅助的图像分类系统", layout="wide")

# 将 Logo 和 标题 放在主界面的最上方（并排显示）
# 使用 1:8 的比例，让 Logo 占一小块，标题占大块
col_logo, col_title = st.columns([1, 8])

with col_logo:
    if os.path.exists("logo.png"):
        # 限制 Logo 的宽度，使其看起来精致且不会喧宾夺主
        st.image("logo.png", width=120)
    else:
        st.info("放置 logo.png 显示校徽")

with col_title:
    # 使用 markdown 微调标题的上下边距，使其与 Logo 对齐得更美观
    st.markdown("<h1 style='margin-top: -15px;'>基于大模型辅助的图像分类系统</h1>", unsafe_allow_html=True)

st.markdown("---")  # 加一条分割线，让头部显得更正式


# ================= 2. 全局状态初始化 =================
@st.cache_resource
def load_clip():
    device = "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)
    return device, model, preprocess


device, model, preprocess = load_clip()


# ================= 3. 数据集动态加载引擎 =================
@st.cache_resource
def load_dataset_info(ds_name):
    if ds_name == "OxfordPets":
        ds = OxfordIIITPet(root="./data", split="test")
        cls_names = [c.replace("_", " ") for c in ds.classes]
        base_prompt = "a photo of a pet {}."
        llm_query = "Briefly describe the visual features of a pet {}. Focus on shape and color. Answer in one short sentence."
    elif ds_name == "Food101":
        ds = Food101(root="./data", split="test")
        cls_names = [c.replace("_", " ") for c in ds.classes]
        base_prompt = "a photo of a {} food."
        llm_query = "Briefly describe the visual features of a {} food. Answer in one short sentence."
    elif ds_name == "DTD":
        ds = DTD(root="./data", split="test")
        cls_names = [c.replace("_", " ") for c in ds.classes]
        base_prompt = "a photo of a {} texture."
        llm_query = "Briefly describe what a {} texture looks like. Focus on pattern. Answer in one short sentence."
    elif ds_name == "FGVCAircraft":
        ds = FGVCAircraft(root="./data", split="test")
        cls_names = [c.replace("_", " ") for c in ds.classes]
        base_prompt = "a photo of a {} aircraft."
        llm_query = "Briefly describe the visual features of a {} aircraft. Focus on shape. Answer in one short sentence."
    elif ds_name == "Caltech101":
        ds = Caltech101(root="./data", target_type="category")
        cls_names = [c.replace("_", " ") for c in ds.categories]
        base_prompt = "a photo of a {}."
        llm_query = "Briefly describe the visual appearance of a {}. Answer in one short sentence."

    return cls_names, base_prompt, llm_query


@st.cache_resource
def precompute_base_features(ds_name):
    classes, base_prompt, llm_query = load_dataset_info(ds_name)
    base_prompts = [base_prompt.format(c) for c in classes]
    with torch.no_grad():
        tok_base = clip.tokenize(base_prompts, truncate=True).to(device)
        feats_base = model.encode_text(tok_base)
        feats_base /= feats_base.norm(dim=-1, keepdim=True)
    return classes, llm_query, feats_base


# ================= 4. 构建左侧控制面板 =================
st.sidebar.header("⚙️ 系统控制台")

dataset_display_name = st.sidebar.selectbox(
    "1. 选择测试领域 (数据集)",
    ["OxfordPets (宠物识别)", "Food101 (美食识别)", "DTD (纹理识别)", "FGVCAircraft (飞机型号)",
     "Caltech101 (通用物体)"]
)
ds_key = dataset_display_name.split(" ")[0]

with st.spinner(f'正在加载 {ds_key} 的知识库，请稍候...'):
    CLASSES, query_template, feats_base = precompute_base_features(ds_key)

llm_model = st.sidebar.selectbox(
    "2. 选择辅助大脑 (大语言模型)",
    ("qwen2.5:7b", "llama3.2", "gemma2:2b")
)

alpha = st.sidebar.slider(
    "3. 知识融合权重 (Alpha)",
    min_value=0.0, max_value=1.0, value=0.6, step=0.1
)

uploaded_file = st.sidebar.file_uploader("4. 请上传一张测试图片", type=["jpg", "jpeg", "png"])

# ================= 5. 构建核心交互区 =================
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    col1, col2 = st.columns([1, 1.5])

    with col1:
        st.image(image, caption="待分类图像", use_column_width=True)

    with col2:
        img_input = preprocess(image).unsqueeze(0).to(device)
        with torch.no_grad():
            img_feat = model.encode_image(img_input)
            img_feat /= img_feat.norm(dim=-1, keepdim=True)
            logits_base = (100.0 * img_feat @ feats_base.T).softmax(dim=-1)[0]

        top3_values, top3_indices = logits_base.topk(3)
        top3_classes = [CLASSES[i] for i in top3_indices]

        st.markdown("### 🟢 第一阶段：纯视觉初筛 (Baseline)")
        st.info("模型仅通过视觉特征，筛选出极易混淆的 Top-3 候选类别：")
        for i in range(3):
            st.write(f"**候选 {i + 1}:** `{top3_classes[i]}` (视觉置信度: {top3_values[i].item() * 100:.1f}%)")

        st.write("---")
        st.markdown("### 🟡 第二阶段：大模型知识提取 (LLM Prior)")

        cupl_prompts = []
        with st.status(f"正在呼叫本地 {llm_model} 提取特征...", expanded=True) as status:
            for cls in top3_classes:
                query = query_template.format(cls)
                try:
                    res = ollama.chat(model=llm_model, messages=[{'role': 'user', 'content': query}])
                    desc = res['message']['content'].replace('\n', ' ').strip()
                    st.write(f"- **{cls}**: {desc}")
                    cupl_prompts.append(desc)
                except:
                    desc = f"a photo of {cls}."
                    st.write(f"- ⚠️ **{cls}**: 知识提取失败，退回默认词。")
                    cupl_prompts.append(desc)
            status.update(label="知识提取完毕！", state="complete", expanded=False)

        st.write("---")
        st.markdown("### 🔴 第三阶段：特征融合与最终决策 (Ensemble)")

        with torch.no_grad():
            tok_cupl = clip.tokenize(cupl_prompts, truncate=True).to(device)
            feats_cupl = model.encode_text(tok_cupl)
            feats_cupl /= feats_cupl.norm(dim=-1, keepdim=True)

            sim_base_top3 = 100.0 * img_feat @ feats_base[top3_indices].T
            sim_cupl_top3 = 100.0 * img_feat @ feats_cupl.T

            logits_ens = ((1 - alpha) * sim_base_top3 + alpha * sim_cupl_top3).softmax(dim=-1)[0]

        best_idx = logits_ens.argmax().item()
        final_class = top3_classes[best_idx]
        final_conf = logits_ens[best_idx].item() * 100

        st.success(f"## 🏆 最终预测: **{final_class}**")
        st.write(f"综合置信度: **{final_conf:.1f}%** (融合权重 Alpha = {alpha})")

        if top3_classes[0] != final_class:
            st.balloons()
            st.warning("🎉 **纠错成功！** 大模型凭借先验知识，成功逆转了第一阶段的视觉误判！")
else:
    st.info("👈 请在左侧选择测试领域，并上传一张对应的测试图片。")
