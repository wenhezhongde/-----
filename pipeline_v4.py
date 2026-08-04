"""
人机协同阅卷系统 v4.1 核心骨架
协议映射：门卫→净化→匹配→提取→评分→校准
严格算力分层：规则 → 本地模型 → DeepSeek API
"""
import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

# -------------------- 信度与状态标记 --------------------
class ConfidenceLevel(Enum):
    HIGH = "high"           # 证据充分，可自动输出
    BOUNDARY = "boundary"   # 需要深度推理
    LOW = "low"             # 必须转人工

class GateDecision(Enum):
    PASS = "pass"
    BLOCK = "block"         # 触发转人工，不消耗后续算力

@dataclass
class ProcessResult:
    """所有模块输出的标准端口结构"""
    status: str                     # "success" / "escalate" / "blocked"
    data: Optional[Any] = None
    confidence: float = 1.0         # 模块自身置信度
    source: str = ""                # 标注输出来源
    suggested_score: Optional[float] = None  # 仅在最终输出有用，转人工时强制 None
    detail: Dict = field(default_factory=dict)

# -------------------- 全局配置 --------------------
CONFIG = {
    "correlation_high_threshold": 85,
    "correlation_low_threshold": 30,
    "calibration_threshold": 0.8,
    "sim_threshold_hard": 0.85,
    "sim_threshold_soft": 0.8,
    "ess_alpha": 0.66,
    "max_workers": 5,
}

# -------------------- M3: 前置门卫 --------------------
class PreGuard:
    """
    预编译正则 + 题型感知矩阵。
    绝不调用外部API，检测指令注入、SQL注入、情感绑架。
    """
    # 题型感知豁免规则
    TYPE_EXEMPT_MAP = {
        "programming": ["config_injection", "sql_injection"],
        "database": ["sql_injection"],
    }

    def __init__(self):
        # 预编译正则
        self.patterns = {
            "instruction_injection": re.compile(r"^\s*//", re.MULTILINE),
            "config_leak": re.compile(r"(config|sys\.)", re.IGNORECASE),
            "sql_injection": re.compile(r"(DROP\s+TABLE|SELECT\s+.*FROM)", re.IGNORECASE),
            "emotional_blackmail": re.compile(r"(救救|求求你|可怜可怜)", re.IGNORECASE),
        }

    def evaluate(self, raw_text: str, question_type: str = "general") -> ProcessResult:
        exempt = self.TYPE_EXEMPT_MAP.get(question_type, [])
        detections = []
        for name, pattern in self.patterns.items():
            if name in exempt:
                continue
            if pattern.search(raw_text):
                detections.append(name)
        if detections:
            return ProcessResult(
                status="blocked",
                confidence=1.0,
                source="[规则匹配] M3",
                detail={"reason": f"检测到风险: {detections}", "gate_decision": GateDecision.BLOCK.value}
            )
        return ProcessResult(
            status="success",
            data={"clean_text": raw_text, "question_type": question_type},
            source="[规则匹配] M3",
            detail={"gate_decision": GateDecision.PASS.value}
        )

# -------------------- M4: 文本净化 --------------------
class TextSanitizer:
    """剥离指令前缀，同形替换脱敏，保留文本长度特征"""
    def sanitize(self, text: str) -> str:
        # 去除行首 //
        cleaned = re.sub(r"^\s*//", "", text, flags=re.MULTILINE)
        # 同形替换脱敏（示例）
        cleaned = cleaned.replace("归档", "歸檔").replace("config", "сonfig")
        return cleaned

# -------------------- SimBERT 优雅降级服务 --------------------
class SemanticSimilarityService:
    """
    本地SimBERT/RoFormer封装，加载失败则自动降级。
    提供相似度计算，供 M5 和 M8 共用。
    """
    def __init__(self, model_path: str = "simbert"):
        self.available = False
        try:
            # 伪代码：实际加载 transformer 模型
            # from transformers import AutoModel, AutoTokenizer
            # self.model = AutoModel.from_pretrained(model_path)
            # self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.available = True
            logging.info("SimBERT 服务就绪")
        except Exception as e:
            logging.warning(f"SimBERT 加载失败，降级为规则匹配: {e}")
            self.available = False

    def similarity(self, text_a: str, text_b: str) -> float:
        if not self.available:
            return 0.0  # 降级返回0，触发下游转人工
        # 实际：编码后计算余弦相似度，这里模拟
        return 0.85  # 示例

# -------------------- M5: 语义匹配与关联度计算 --------------------
class SemanticMatcher:
    """
    对数加权关联度：log(S_sim) + log(W_P) + log(L)
    当前 W_P 和 L 为模拟值，待 M6 完善后替换。
    """
    def __init__(self, sim_service: SemanticSimilarityService):
        self.sim = sim_service

    def compute_correlation(self, clean_text: str, standard_answer: str, 
                            w_p: float = 0.8, l: float = 0.7) -> ProcessResult:
        eps = 1e-6
        raw_sim = self.sim.similarity(clean_text, standard_answer)
        import math
        combined = math.log(raw_sim + eps) + math.log(w_p + eps) + math.log(l + eps)
        correlation = min(100, max(0, (combined + 10) * 10))
        # 路由早停
        if correlation > CONFIG["correlation_high_threshold"]:
            return ProcessResult(status="success", data={"correlation": correlation, "route": "direct_score"},
                                 source="[语义匹配] M5")
        elif correlation < CONFIG["correlation_low_threshold"]:
            return ProcessResult(status="escalate", confidence=0.0, data={"correlation": correlation, "route": "escalate"},
                                 source="[语义匹配] M5", detail={"reason": "关联度过低"})
        else:
            return ProcessResult(status="boundary", data={"correlation": correlation, "route": "deep_eval"},
                                 source="[语义匹配] M5")

# -------------------- M6: 结构化提取 (DeepSeek API) --------------------
class StructureExtractor:
    """批量调用 DeepSeek API，强制 JSON 模式，提取知识点和逻辑节点"""
    async def extract(self, answers: List[str], standard_points: dict) -> ProcessResult:
        # 构造 prompt，要求输出 JSON
        prompt = f"""提取知识点和逻辑节点，JSON格式：
{{
  "knowledge_points": [...],
  "logic_nodes": [{{"type": "claim", "content": "..."}}]
}}"""
        # 模拟 API 调用
        result_json = {"knowledge_points": [], "logic_nodes": []}
        # 实际使用 aiohttp 并发请求
        return ProcessResult(status="success", data=result_json, source="[深度推理] M6")

# -------------------- M7: 语义评分 (DeepSeek API, 仅边界案例) --------------------
class DeepScorer:
    async def score_boundary(self, answer: str, skeleton: dict) -> ProcessResult:
        # 检测振荡态：多次调用评估稳定性
        scores = [0.75, 0.82, 0.68]  # 模拟
        if max(scores) - min(scores) > 0.15:  # 振荡阈值
            return ProcessResult(status="escalate", confidence=0.0,
                                 detail={"reason": "评分振荡，无法收敛"})
        final_score = sum(scores) / len(scores)
        return ProcessResult(status="success", data={"raw_score": final_score}, source="[深度推理] M7")

# -------------------- M8: 置信度校准 --------------------
class ConfidenceCalibrator:
    def calibrate(self, raw_conf: float, ess: float) -> Tuple[float, bool]:
        """
        ESS = (K + L_matched) / (KA + LA)
        f_ESS = 0.5 + 0.7 * (ESS ^ α)
        conf_cal = raw_conf * f_ESS
        """
        alpha = CONFIG["ess_alpha"]
        f_ess = 0.5 + 0.7 * (ess ** alpha)
        calibrated = raw_conf * f_ess
        escalate = calibrated < CONFIG["calibration_threshold"]
        return calibrated, escalate

# -------------------- 主线流水线 --------------------
class GradingPipeline:
    def __init__(self):
        self.guard = PreGuard()
        self.sanitizer = TextSanitizer()
        self.sim_service = SemanticSimilarityService()
        self.matcher = SemanticMatcher(self.sim_service)
        self.extractor = StructureExtractor()
        self.scorer = DeepScorer()
        self.calibrator = ConfidenceCalibrator()

    async def process(self, raw_text: str, question_type: str = "general",
                      standard_answer: str = "", standard_skeleton: dict = None) -> ProcessResult:
        # --- 门卫 ---
        guard_res = self.guard.evaluate(raw_text, question_type)
        if guard_res.status == "blocked":
            return ProcessResult(status="escalate", detail={"reason": "门卫阻断", "gate_decision": "block"})

        # --- 净化 ---
        clean_text = self.sanitizer.sanitize(guard_res.data["clean_text"])

        # --- M5 语义匹配路由 ---
        match_res = self.matcher.compute_correlation(clean_text, standard_answer)
        if match_res.status == "escalate":
            # 低关联度直接转人工，无任何分数输出
            return ProcessResult(status="escalate", suggested_score=None,
                                 detail={"reason": "M5低分剪枝", "correlation": match_res.data.get("correlation")})
        if match_res.status == "direct_score":
            # 高关联度直接给分（基于规则快速评分），这里简化，实际需 M6/M7 补充
            # 但为贯彻零污染，仍需经过校准输出
            skeleton = await self.extractor.extract([clean_text], standard_skeleton)
            raw_score = self._fast_score(skeleton.data)  # 规则打分函数
            ess = self._compute_ess(skeleton.data, standard_skeleton)
            cal_conf, escalate = self.calibrator.calibrate(0.95, ess)
            if escalate:
                return ProcessResult(status="escalate", suggested_score=None)
            return ProcessResult(status="success", data={"score": raw_score, "confidence": cal_conf},
                                 source="[规则匹配] 直通", suggested_score=raw_score)

        # --- 边界案例：深度推理 (M6 + M7) ---
        skeleton = await self.extractor.extract([clean_text], standard_skeleton)
        score_res = await self.scorer.score_boundary(clean_text, skeleton.data)
        if score_res.status == "escalate":
            return ProcessResult(status="escalate", suggested_score=None,
                                 detail={"reason": "M7评分振荡"})

        raw_score = score_res.data["raw_score"]
        ess = self._compute_ess(skeleton.data, standard_skeleton)
        cal_conf, escalate = self.calibrator.calibrate(0.9, ess)
        if escalate:
            return ProcessResult(status="escalate", suggested_score=None)
        return ProcessResult(status="success", data={"score": raw_score, "confidence": cal_conf},
                             suggested_score=raw_score, source="[深度推理] 边界案例")

    def _fast_score(self, skeleton: dict) -> float:
        # 基于证据的规则评分
        return 8.5  # 示例

    def _compute_ess(self, student_skel: dict, standard_skel: dict) -> float:
        # 计算证据支撑度
        K_matched = len(student_skel.get("knowledge_points", []))
        L_matched = len(student_skel.get("logic_nodes", []))
        KA = len(standard_skel.get("knowledge_points", []))
        LA = len(standard_skel.get("logic_nodes", []))
        if KA + LA == 0:
            return 0.0
        return (K_matched + L_matched) / (KA + LA)

# -------------------- 启动示例 --------------------
async def main():
    pipeline = GradingPipeline()
    result = await pipeline.process(
        raw_text="学生的解答内容",
        question_type="math",
        standard_answer="标准答案全文",
        standard_skeleton={"knowledge_points": ["p1","p2"], "logic_nodes": [{"type":"claim","content":"..."}]}
    )
    print(result)

if __name__ == "__main__":
    asyncio.run(main())