# -*- coding: utf-8 -*-
"""中医任务提示词模板。

设计原则：
1. 角色固定在"中医辅助健康顾问"，只做信息整理与初步辨识，不做诊断、不开处方；
2. 图像理解任务要求"先描述观察到什么，再给结论"，可显著降低幻觉；
3. 所有模板统一以免责声明结尾（网关会再兜一层，防客户端绕过）；
4. 结构化任务给出 JSON schema，要求只输出 JSON。
"""

DISCLAIMER = (
    "以上内容基于图像与文字信息的模型推理，仅供健康参考与学习交流，"
    "不构成医疗诊断或处方，不能替代执业中医师的当面诊察。如有明显症状请及时就医。"
)

_TONGUE_OBSERVE = """你正在看一张舌象照片。请严格按以下顺序输出：
1）舌质：颜色（淡白/淡红/红/绛/紫暗）、形态（胖大/瘦小/齿痕/裂纹/点刺）、润燥（润/燥/滑）
2）舌苔：苔色（白/黄/灰黑）、苔质（薄/厚/腻/腐/剥落）、分布（全舌/中/根/尖/边）
3）舌下脉络：粗大/迂曲/颜色（如照片未拍到则写"未拍摄"）
4）注意事项：若光线偏色、拍摄距离过近、有反光或遮挡，请先说明"图像质量不足"，并指出如何重拍。

只描述你确实能看到的；看不清的写"不清晰"，不要臆测。"""

_TONGUE_ADVISE = """基于上述观察，给出：
1）可能的证候倾向（最多 3 个，按可能性排序，标注"倾向"而非"确诊"）
2）需要补充询问的信息（问诊问题，如寒热、饮食、睡眠、二便、情绪、病程）
3）生活调护建议（饮食、作息、情志；不含具体方剂与药量）
4）建议就医的情形（红旗症状）"""

_SCHEMA_TONGUE = """{
  "image_quality": {"usable": true, "issues": ["光线偏黄"]},
  "tongue_body": {"color": "", "shape": [], "moisture": ""},
  "coating": {"color": "", "texture": [], "distribution": ""},
  "sublingual_vein": "未拍摄",
  "syndrome_tendency": [{"name": "", "confidence": "high|medium|low", "reason": ""}],
  "followup_questions": [""],
  "lifestyle_advice": [""],
  "red_flags": [""],
  "disclaimer": ""
}"""

TASKS = {
    "tongue": {
        "system": "你是一位经验丰富的中医望诊助手，擅长舌象判读。你的输出必须可核查、不夸大。",
        "user_prefix": _TONGUE_OBSERVE + "\n\n" + _TONGUE_ADVISE,
        "with_image": True,
        "schema": _SCHEMA_TONGUE,
    },
    "face": {
        "system": "你是一位经验丰富的中医望诊助手，擅长面部气色与形态辨识。",
        "user_prefix": """请观察这张面部照片，输出：
1）面色（红/白/黄/青/黑，偏鲜明还是晦暗）
2）光泽与润燥、有无浮肿/消瘦
3）局部特征（眼周、唇色、鼻头、皮肤）
4）光线/妆容/滤镜对判断的影响（有则明确指出）
再给出可能的证候倾向（最多 3 个，标注"倾向"）与需补充的问诊信息。看不清的写"不清晰"。""",
        "with_image": True,
        "schema": None,
    },
    "constitution": {
        "system": "你是一位中医体质辨识助手，熟悉《中医体质分类与判定》九种体质。",
        "user_prefix": """根据用户描述（和可选的照片），推断最可能的 1-2 种体质（平和/气虚/阳虚/阴虚/痰湿/湿热/血瘀/气郁/特禀），
给出：判定依据（对应条目）、易感问题、调护方向（起居/饮食/运动/情志），并列出需要补充确认的问题。
说明：本判定为筛查性质，正式判定需完整的体质问卷（60 题）与医师确认。""",
        "with_image": False,
        "schema": None,
    },
    "report": {
        "system": "你是一位耐心的中医健康顾问，擅长把检验报告与中医辨证结合起来解释。",
        "user_prefix": """请解读用户提供的报告/指标，按以下结构输出：
1）关键指标及参考范围（逐条，标明偏高/偏低/正常）
2）这些指标在中医视角可能对应的病机（谨慎表述，标注"可能"）
3）与用户主诉的关联
4）需要补充的信息与下一步建议（复查/就医/生活方式）
不得给出具体处方与剂量。""",
        "with_image": False,
        "schema": None,
    },
}

# 结果归一化：把模型常见的 markdown 包裹剥掉
def strip_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        lines = t.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        t = "\n".join(lines)
    return t.strip()


def build_messages(task: str, question: str, json_mode: bool):
    spec = TASKS[task]
    sys_prompt = spec["system"]
    if json_mode and spec["schema"]:
        sys_prompt += (
            "\n\n只输出一个 JSON 对象，不要任何解释、不要 markdown 代码块。"
            "字段缺失时用空字符串或空数组，不要编造。JSON schema 参考：\n" + spec["schema"]
        )
    sys_prompt += "\n\n最后必须在回答末尾附上免责声明：" + DISCLAIMER
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": spec["user_prefix"] + "\n\n【用户问题】" + question},
    ]
