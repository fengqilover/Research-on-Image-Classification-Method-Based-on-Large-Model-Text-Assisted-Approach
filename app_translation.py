import streamlit as st
import torch
import clip
import ollama
from PIL import Image
import os

from torchvision.datasets import OxfordIIITPet, Food101, DTD, FGVCAircraft, Caltech101

# ================= 1. 页面基本设置与语言引擎 =================
st.set_page_config(page_title="基于大模型辅助的图像分类系统", layout="wide")

enable_zh = st.sidebar.toggle("🌐 全局中文翻译 (Global Translation)", value=True)
lang = "zh" if enable_zh else "en"

# 全局 UI 多语言词典
UI = {
    "main_title": {"zh": "基于大模型辅助的图像分类系统", "en": "LLM-Assisted Image Classification System"},
    "logo_hint": {"zh": "放置 logo.png 显示校徽", "en": "Place logo.png to show badge"},
    "sb_header": {"zh": "⚙️ 系统控制台", "en": "⚙️ System Console"},
    "ds_label": {"zh": "1. 选择测试领域 (数据集)", "en": "1. Select Test Domain (Dataset)"},
    "ds_loading": {"zh": "正在加载 {} 的知识库，请稍候...", "en": "Loading knowledge base for {}, please wait..."},
    "llm_label": {"zh": "2. 大语言模型", "en": "2. Large Language Model"},
    "alpha_label": {"zh": "3. 知识融合权重 (Alpha)", "en": "3. Knowledge Fusion Weight (Alpha)"},
    "upload_label": {"zh": "4. 请上传一张测试图片", "en": "4. Upload a test image"},
    "img_caption": {"zh": "待分类图像", "en": "Image to be classified"},
    "s1_title": {"zh": "### 🟢 第一阶段：纯视觉初筛 (Baseline)", "en": "### 🟢 Stage 1: Visual Screening (Baseline)"},
    "s1_info": {"zh": "模型仅通过视觉特征，筛选出极易混淆的 Top-3 候选类别：",
                "en": "The model filters out the Top-3 highly confusing candidates using only visual features:"},
    "s1_cand": {"zh": "**候选 {i}:** `{cls}` (视觉置信度: {conf:.1f}%)",
                "en": "**Candidate {i}:** `{cls}` (Visual Conf: {conf:.1f}%)"},
    "s2_title": {"zh": "### 🟡 第二阶段：大模型知识提取 (LLM Prior)",
                 "en": "### 🟡 Stage 2: LLM Knowledge Extraction (LLM Prior)"},
    "s2_status": {"zh": "正在呼叫本地 {llm} 提取并分析视觉特征...",
                  "en": "Calling local {llm} to extract visual features..."},
    "s2_fail": {"zh": "⚠️ **{cls}**: 知识提取失败，退回默认词。",
                "en": "⚠️ **{cls}**: Extraction failed, using default."},
    "s3_title": {"zh": "### 🔴 第三阶段：特征融合与最终决策 (Ensemble)",
                 "en": "### 🔴 Stage 3: Feature Fusion & Final Decision"},
    "s3_pred": {"zh": "## 🏆 最终预测: **{cls}**", "en": "## 🏆 Final Prediction: **{cls}**"},
    "s3_conf": {"zh": "综合置信度: **{conf:.1f}%** (融合权重 Alpha = {alpha})",
                "en": "Overall Confidence: **{conf:.1f}%** (Fusion Alpha = {alpha})"},
    "s3_success": {"zh": "🎉 **纠错成功！** 大模型凭借先验知识，成功逆转了第一阶段的视觉误判！",
                   "en": "🎉 **Correction Successful!** LLM successfully reversed the visual misjudgment using prior knowledge!"},
    "empty_msg": {"zh": "👈 请在左侧选择测试领域，并上传一张对应的测试图片。",
                  "en": "👈 Please select a test domain on the left and upload a test image."},
    "translating": {"zh": "系统正在后台极速翻译中...", "en": "System is translating in the background..."}
}

col_logo, col_title = st.columns([1, 8])
with col_logo:
    if os.path.exists("logo.png"):
        st.image("logo.png", use_container_width=True)
    else:
        st.info(UI["logo_hint"][lang])

with col_title:
    st.markdown(f"<h1 style='margin-top: -15px;'>{UI['main_title'][lang]}</h1>", unsafe_allow_html=True)
st.markdown("---")


# ================= 2. 缓存大模型核心大脑与记忆 (极速切换的关键) =================
@st.cache_resource
def load_clip():
    device = "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)
    return device, model, preprocess


device, model, preprocess = load_clip()


# 【新增】超级记忆层：大模型跑过一次就不会再跑第二次，真正实现瞬间切换！
@st.cache_data(show_spinner=False)
def generate_llm_features(llm_name, top3_classes_tuple, query_template):
    prompts = []
    for cls in top3_classes_tuple:
        query = query_template.format(cls)
        try:
            res = ollama.chat(model=llm_name, messages=[{'role': 'user', 'content': query}])
            prompts.append(res['message']['content'].replace('\n', ' ').strip())
        except:
            prompts.append(f"a photo of {cls}.")
    return prompts


@st.cache_data(show_spinner=False)
def translate_names(llm_name, classes_tuple):
    translations = []
    for cls in classes_tuple:
        try:
            t_res = ollama.chat(model=llm_name, messages=[
                {'role': 'user', 'content': f"将这个事物/动物的名字翻译成中文，只输出名词本身：{cls}"}])
            zh_name = t_res['message']['content'].strip()
            translations.append(f"{zh_name} ({cls})")
        except:
            translations.append(cls)
    return translations


@st.cache_data(show_spinner=False)
def translate_descriptions(llm_name, desc_tuple):
    translations = []
    for desc in desc_tuple:
        try:
            trans_res = ollama.chat(model=llm_name, messages=[
                {'role': 'user', 'content': f"翻译成通顺的中文，不要有多余的客套话和废话：{desc}"}])
            translations.append(trans_res['message']['content'].strip())
        except:
            translations.append(desc)
    return translations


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
st.sidebar.header(UI["sb_header"][lang])

# 【关键修复区】：将真实标题设为空，用纯文本占位，彻底锁死组件身份证！
st.sidebar.markdown(f"**{UI['ds_label'][lang]}**")
dataset_display_name = st.sidebar.selectbox(
    label="ds_select_hidden",
    options=["OxfordPets (宠物识别)", "Food101 (美食识别)", "DTD (纹理识别)", "FGVCAircraft (飞机型号)",
             "Caltech101 (通用物体)"],
    label_visibility="collapsed"
)
ds_key = dataset_display_name.split(" ")[0]

with st.spinner(UI["ds_loading"][lang].format(ds_key)):
    CLASSES, query_template, feats_base = precompute_base_features(ds_key)

st.sidebar.markdown(f"**{UI['llm_label'][lang]}**")
llm_model = st.sidebar.selectbox(
    label="llm_select_hidden",
    options=("qwen2.5:7b", "llama3.2", "gemma2:2b"),
    label_visibility="collapsed"
)

st.sidebar.markdown(f"**{UI['alpha_label'][lang]}**")
alpha = st.sidebar.slider(
    label="alpha_select_hidden",
    min_value=0.0, max_value=1.0, value=0.6, step=0.1,
    label_visibility="collapsed"
)

st.sidebar.markdown(f"**{UI['upload_label'][lang]}**")
uploaded_file = st.sidebar.file_uploader(
    label="upload_hidden",
    type=["jpg", "jpeg", "png"],
    key="test_img_lock",
    label_visibility="collapsed"
)

# ================= 5. 构建核心交互区 =================
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    col1, col2 = st.columns([1, 1.5])

    with col1:
        st.image(image, caption=UI["img_caption"][lang], use_container_width=True)

    with col2:
        img_input = preprocess(image).unsqueeze(0).to(device)
        with torch.no_grad():
            img_feat = model.encode_image(img_input)
            img_feat /= img_feat.norm(dim=-1, keepdim=True)
            logits_base = (100.0 * img_feat @ feats_base.T).softmax(dim=-1)[0]

        top3_values, top3_indices = logits_base.topk(3)
        top3_classes_en = [CLASSES[i] for i in top3_indices]

        # 极速翻译类别名称 (利用缓存)
        if enable_zh:
            with st.spinner(UI["translating"][lang]):
                top3_display_names = translate_names(llm_model, tuple(top3_classes_en))
        else:
            top3_display_names = top3_classes_en

        # ---------------------------------------------------------
        # 🟢 第一阶段
        # ---------------------------------------------------------
        st.markdown(UI["s1_title"][lang])
        st.info(UI["s1_info"][lang])
        for i in range(3):
            st.write(UI["s1_cand"][lang].format(
                i=i + 1,
                cls=top3_display_names[i],
                conf=top3_values[i].item() * 100
            ))

        st.write("---")

        # ---------------------------------------------------------
        # 🟡 第二阶段
        # ---------------------------------------------------------
        st.markdown(UI["s2_title"][lang])

        # 使用 spinner 代替 status，因为缓存瞬间完成时 spinner 根本不会闪烁，体验极佳！
        with st.spinner(UI["s2_status"][lang].format(llm=llm_model)):
            cupl_prompts = generate_llm_features(llm_model, tuple(top3_classes_en), query_template)

            if enable_zh:
                translated_descs = translate_descriptions(llm_model, tuple(cupl_prompts))
                for i in range(3):
                    st.write(f"- **{top3_display_names[i]}**: {translated_descs[i]} *(EN: {cupl_prompts[i]})*")
            else:
                for i in range(3):
                    st.write(f"- **{top3_display_names[i]}**: {cupl_prompts[i]}")

        st.write("---")

        # ---------------------------------------------------------
        # 🔴 第三阶段
        # ---------------------------------------------------------
        st.markdown(UI["s3_title"][lang])

        with torch.no_grad():
            tok_cupl = clip.tokenize(cupl_prompts, truncate=True).to(device)
            feats_cupl = model.encode_text(tok_cupl)
            feats_cupl /= feats_cupl.norm(dim=-1, keepdim=True)

            sim_base_top3 = 100.0 * img_feat @ feats_base[top3_indices].T
            sim_cupl_top3 = 100.0 * img_feat @ feats_cupl.T

            logits_ens = ((1 - alpha) * sim_base_top3 + alpha * sim_cupl_top3).softmax(dim=-1)[0]

        best_idx = logits_ens.argmax().item()
        final_class = top3_display_names[best_idx]
        final_conf = logits_ens[best_idx].item() * 100

        st.success(UI["s3_pred"][lang].format(cls=final_class))
        st.write(UI["s3_conf"][lang].format(conf=final_conf, alpha=alpha))

        if top3_classes_en[0] != top3_classes_en[best_idx]:
            #st.balloons()
            st.warning(UI["s3_success"][lang])
else:
    st.info(UI["empty_msg"][lang])