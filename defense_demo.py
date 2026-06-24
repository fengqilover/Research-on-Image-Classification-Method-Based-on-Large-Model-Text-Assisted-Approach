import gradio as gr
import torch
import clip
import ollama
from PIL import Image

# ================= 1. 初始化系统与常识库 =================
device = "cpu"
print("正在加载 CLIP 视觉大脑，请稍候...")
model, preprocess = clip.load("ViT-B/32", device=device)

# 固化 OxfordPets 的 37 个类别（这样界面代码完全独立，不需要再加载庞大的数据集库）
PET_CLASSES = [
    'Abyssinian', 'American Bulldog', 'American Pit Bull Terrier', 'Basset Hound',
    'Beagle', 'Bengal', 'Birman', 'Bombay', 'Boxer', 'British Shorthair',
    'Chihuahua', 'Egyptian Mau', 'English Cocker Spaniel', 'English Setter',
    'German Shorthaired', 'Great Pyrenees', 'Havanese', 'Japanese Chin',
    'Keeshond', 'Leonberger', 'Maine Coon', 'Miniature Pinscher', 'Newfoundland',
    'Persian', 'Pomeranian', 'Pug', 'Ragdoll', 'Russian Blue', 'Samyed',
    'Scottish Terrier', 'Shiba Inu', 'Siamese', 'Sphynx', 'Staffordshire Bull Terrier',
    'Wheaten Terrier', 'Yorkshire Terrier', 'pug'
]

# 预先计算所有 37 个类别的基线文本特征 (瞬间完成)
baseline_prompts = [f"a photo of a pet {c}." for c in PET_CLASSES]
with torch.no_grad():
    tok_base = clip.tokenize(baseline_prompts)
    feats_base = model.encode_text(tok_base)
    feats_base /= feats_base.norm(dim=-1, keepdim=True)


# ================= 2. 核心推理函数 =================
def classify_image(image, alpha, llm_model):
    if image is None:
        return "请先上传一张图片！", "", ""

    # 1. 提取图像特征
    img_input = preprocess(image).unsqueeze(0).to(device)
    with torch.no_grad():
        img_feat = model.encode_image(img_input)
        img_feat /= img_feat.norm(dim=-1, keepdim=True)

        # 2. 计算基线分数
        logits_base = (100.0 * img_feat @ feats_base.T).softmax(dim=-1)[0]

    # 获取基线预测的 Top-3 (粗筛)
    top3_values, top3_indices = logits_base.topk(3)
    top3_classes = [PET_CLASSES[i] for i in top3_indices]

    base_result_text = "【传统方法 (Baseline) Top-3 预测】\n"
    for i in range(3):
        base_result_text += f"{i + 1}. {top3_classes[i]} ({top3_values[i].item() * 100:.1f}%)\n"

    # 3. 呼叫大模型，针对这 Top-3 易混淆类别生成细粒度知识
    llm_thinking = f"【大模型 {llm_model} 现场推理中...】\n"
    cupl_prompts = []

    for cls in top3_classes:
        query = f"Briefly describe the visual features of a pet {cls}. Focus on shape and color. Answer in one short sentence."
        try:
            res = ollama.chat(model=llm_model, messages=[{'role': 'user', 'content': query}])
            desc = res['message']['content'].replace('\n', ' ').strip()
            llm_thinking += f"👀 {cls}: {desc}\n"
            cupl_prompts.append(desc)
        except:
            desc = f"a photo of a pet {cls}."
            llm_thinking += f"⚠️ {cls}: LLM 调用失败，使用默认描述。\n"
            cupl_prompts.append(desc)

    # 4. 提取大模型知识特征并融合
    with torch.no_grad():
        tok_cupl = clip.tokenize(cupl_prompts, truncate=True)
        feats_cupl = model.encode_text(tok_cupl)
        feats_cupl /= feats_cupl.norm(dim=-1, keepdim=True)

        # 仅在这 3 个候选者之间进行二次打分
        sim_base_top3 = 100.0 * img_feat @ feats_base[top3_indices].T
        sim_cupl_top3 = 100.0 * img_feat @ feats_cupl.T

        logits_ens = ((1 - alpha) * sim_base_top3 + alpha * sim_cupl_top3).softmax(dim=-1)[0]

    # 最终融合预测
    best_idx = logits_ens.argmax().item()
    final_class = top3_classes[best_idx]
    final_conf = logits_ens[best_idx].item() * 100

    final_result_text = f"🏆 【本文方法融合预测 (Ours)】\n>> {final_class} << (置信度: {final_conf:.1f}%)"

    # 如果发生翻盘修正，给与特殊提示
    if top3_classes[0] != final_class:
        final_result_text += "\n\n🎉 触发知识纠错！大模型成功将错误预测拉回！"

    return base_result_text, llm_thinking, final_result_text


# ================= 3. 构建高颜值 Gradio 界面 =================
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🎓 毕业设计展示：基于大模型文本辅助的图像分类系统")
    gr.Markdown("本系统演示了如何利用本地大语言模型（Ollama）的先验知识，动态纠正视觉模型（CLIP）在细粒度分类中的盲区。")

    with gr.Row():
        # 左侧：输入控制区
        with gr.Column(scale=1):
            input_image = gr.Image(type="pil", label="上传宠物图片 (支持拖拽)")

            with gr.Row():
                llm_dropdown = gr.Dropdown(choices=["qwen2.5:7b", "llama3.2", "gemma2:2b"], value="qwen2.5:7b",
                                           label="选择辅助大脑 (LLM)")
                alpha_slider = gr.Slider(minimum=0.0, maximum=1.0, step=0.1, value=0.5, label="知识融合权重 (Alpha)")

            run_btn = gr.Button("🚀 开始智能分类", variant="primary")

        # 右侧：结果展示区
        with gr.Column(scale=1):
            out_baseline = gr.Textbox(label="第一阶段：视觉直觉初筛 (Baseline)", lines=4)
            out_llm = gr.Textbox(label="第二阶段：大模型知识提取 (LLM Prior)", lines=5)
            out_final = gr.Textbox(label="最终决策 (Ensemble Result)", lines=4)

    # 绑定按钮事件
    run_btn.click(
        fn=classify_image,
        inputs=[input_image, alpha_slider, llm_dropdown],
        outputs=[out_baseline, out_llm, out_final]
    )

if __name__ == "__main__":
    print("✅ 界面正在启动...")
    # 彻底关闭 share，开启 0.0.0.0 允许局域网内所有设备访问！
    demo.launch(server_name="0.0.0.0", share=False)