"""
临床路径逃逸速度预警器 - Cox 比例风险回归分析模块

本模块实现 Cox 比例风险回归分析，用于分析影响临床路径偏离逃逸速度的风险因素，
包括科室、节点类型、偏差类型等协变量。
"""

from typing import Optional, Dict, Any, List, Tuple
import numpy as np
import pandas as pd

from lifelines import CoxPHFitter

from .models import DeviationRecord, CoxRegressionResult
from .config import DetectionConfig


class CoxPHAnalyzer:
    """
    Cox 比例风险回归分析器

    用于分析影响逃逸速度的风险因素，计算各协变量的风险比（HR），
    识别显著风险因素，并进行风险预测。

    Attributes:
        config: 检测配置
        cph: Cox 比例风险模型拟合器
        result: 回归分析结果
        duration_col: 持续时间列名
        event_col: 事件列名
    """

    def __init__(self, config: Optional[DetectionConfig] = None):
        """
        初始化 Cox 回归分析器

        Args:
            config: 检测配置（包含生存分析配置）
        """
        self.config = config or DetectionConfig.default()
        self.survival_config = self.config.survival_analysis
        self.cph: CoxPHFitter = CoxPHFitter()
        self.result: Optional[CoxRegressionResult] = None
        self.duration_col = "duration"
        self.event_col = "event"
        # 存储原始 DataFrame 用于预测
        self._df: Optional[pd.DataFrame] = None

    def fit(
        self,
        records: List[DeviationRecord],
        covariates: Optional[List[str]] = None,
    ) -> CoxRegressionResult:
        """
        拟合 Cox 比例风险模型

        以偏离发生为事件，科室/节点类型/偏差类型为协变量进行回归分析。

        Args:
            records: 偏差记录列表
            covariates: 协变量列表（默认为 ["department", "node_id", "deviation_type"]）

        Returns:
            CoxRegressionResult 回归分析结果

        Raises:
            ValueError: 记录列表为空或协变量无效
        """
        if not records:
            raise ValueError("记录列表为空，请提供有效的偏差记录")

        if covariates is None:
            covariates = ["department", "node_id", "deviation_type"]

        # 构建 DataFrame
        df = self._prepare_dataframe(records)

        # 检查协变量是否有效
        for cov in covariates:
            if cov not in df.columns:
                raise ValueError(f"协变量 '{cov}' 不在数据中")

        # 检查样本量
        if len(df) < self.survival_config.min_sample_size:
            raise ValueError(f"样本量 ({len(df)}) 少于最小要求 ({self.survival_config.min_sample_size})")

        # 存储 DataFrame
        self._df = df.copy()

        # 准备回归用的数据（只包含协变量和生存数据）
        regression_df = df[[self.duration_col, self.event_col] + covariates].copy()

        # 对分类变量进行独热编码
        categorical_cols = []
        for col in covariates:
            if df[col].dtype == "object" or df[col].dtype.name == "category":
                categorical_cols.append(col)

        if categorical_cols:
            # 独热编码（drop_first=True 避免多重共线性）
            dummies = pd.get_dummies(df[categorical_cols], drop_first=True, dtype=float)
            regression_df = pd.concat([regression_df, dummies], axis=1)
            regression_df.drop(columns=categorical_cols, inplace=True)

        try:
            # 拟合 Cox 模型
            self.cph.fit(
                regression_df,
                duration_col=self.duration_col,
                event_col=self.event_col,
            )

            # 提取结果
            self.result = self._extract_results(covariates)

            return self.result

        except Exception as e:
            error_msg = str(e)
            # 检查是否是收敛问题
            if "Convergence" in error_msg or "singular" in error_msg.lower():
                # 尝试使用正则化
                try:
                    self.cph = CoxPHFitter(penalizer=0.1)
                    self.cph.fit(
                        regression_df,
                        duration_col=self.duration_col,
                        event_col=self.event_col,
                    )
                    self.result = self._extract_results(covariates)
                    return self.result
                except Exception:
                    pass  # 如果正则化也失败，继续抛出原始异常

            raise ValueError(f"Cox 回归拟合失败: {error_msg}")

    def _prepare_dataframe(self, records: List[DeviationRecord]) -> pd.DataFrame:
        """
        将偏差记录转换为分析用 DataFrame

        Args:
            records: 偏差记录列表

        Returns:
            包含 duration 和 event 列的 DataFrame
        """
        data = []
        for r in records:
            data.append({
                "patient_id": r.patient_id,
                "path_id": r.path_id,
                "node_id": r.node_id,
                "department": r.department,
                "doctor_id": r.doctor_id,
                "event_time": r.event_time,
                "deviation_type": r.deviation_type,
            })

        df = pd.DataFrame(data)

        # 计算每个患者-路径组合的路径开始时间
        df["path_start_time"] = df.groupby(["patient_id", "path_id"])["event_time"].transform("min")

        # 计算持续时间（天）
        df["duration"] = (df["event_time"] - df["path_start_time"]).dt.total_seconds() / (24 * 3600)

        # 事件标记：所有记录都是偏差事件（event=1）
        df["event"] = 1

        return df

    def _extract_results(self, original_covariates: List[str]) -> CoxRegressionResult:
        """
        从拟合器中提取分析结果

        Args:
            original_covariates: 原始协变量列表

        Returns:
            CoxRegressionResult 对象
        """
        # 获取摘要
        summary = self.cph.summary

        # 检查 summary 是否有效
        if summary is None or summary.empty:
            raise ValueError("模型拟合失败：摘要为空，可能存在完全共线性问题")

        # 提取风险比（HR）
        hazard_ratios = {}
        confidence_intervals = {}
        p_values = {}

        # summary 的 index 包含编码后的协变量名
        for idx in summary.index:
            hazard_ratios[idx] = summary.loc[idx, "exp(coef)"]
            # 置信区间
            ci_lower = summary.loc[idx, "exp(coef) lower 95%"]
            ci_upper = summary.loc[idx, "exp(coef) upper 95%"]
            confidence_intervals[idx] = (ci_lower, ci_upper)
            # p 值
            p_values[idx] = summary.loc[idx, "p"]

        # 识别显著因素（p < 0.05）
        significant_factors = [
            idx for idx, p in p_values.items()
            if p < 0.05
        ]

        # 一致性指数
        try:
            concordance_index = getattr(self.cph, "concordance_index_", 0.5)
        except Exception:
            concordance_index = 0.5  # 默认值

        return CoxRegressionResult(
            hazard_ratios=hazard_ratios,
            confidence_intervals=confidence_intervals,
            p_values=p_values,
            significant_factors=significant_factors,
            concordance_index=concordance_index,
        )

    def get_hazard_ratios(self) -> Dict[str, float]:
        """
        获取各协变量的风险比（HR）

        HR > 1 表示该因素增加风险；
        HR < 1 表示该因素降低风险；
        HR = 1 表示无影响。

        Returns:
            协变量名到风险比的字典
        """
        if self.result is None:
            raise ValueError("模型尚未拟合，请先调用 fit() 方法")
        return self.result.hazard_ratios.copy()

    def get_confidence_intervals(self) -> Dict[str, Tuple[float, float]]:
        """
        获取各协变量风险比的 95% 置信区间

        Returns:
            协变量名到 (下界, 上界) 元组的字典
        """
        if self.result is None:
            raise ValueError("模型尚未拟合，请先调用 fit() 方法")
        return self.result.confidence_intervals.copy()

    def get_p_values(self) -> Dict[str, float]:
        """
        获取各协变量的 p 值

        Returns:
            协变量名到 p 值的字典
        """
        if self.result is None:
            raise ValueError("模型尚未拟合，请先调用 fit() 方法")
        return self.result.p_values.copy()

    def get_significant_factors(self, alpha: float = 0.05) -> List[str]:
        """
        获取显著风险因素

        Args:
            alpha: 显著性水平（默认为 0.05）

        Returns:
            显著因素列表
        """
        if self.result is None:
            raise ValueError("模型尚未拟合，请先调用 fit() 方法")

        return [
            factor for factor, p in self.result.p_values.items()
            if p < alpha
        ]

    def predict(self, records: List[DeviationRecord]) -> List[float]:
        """
        对新数据进行风险评分预测

        使用拟合的 Cox 模型计算各记录的风险评分（partial hazard）。

        Args:
            records: 新的偏差记录列表

        Returns:
            风险评分列表（higher = higher risk）

        Raises:
            ValueError: 模型尚未拟合或预测数据无效
        """
        if self.result is None:
            raise ValueError("模型尚未拟合，请先调用 fit() 方法")

        if not records:
            raise ValueError("记录列表为空")

        # 构建预测用 DataFrame
        df = self._prepare_dataframe(records)

        # 获取原始协变量（排除 department, node_id, deviation_type 的独热编码列）
        # 找出原始分类变量
        covariates = ["department", "node_id", "deviation_type"]
        categorical_cols = []
        for col in covariates:
            if col in df.columns and (df[col].dtype == "object" or df[col].dtype.name == "category"):
                categorical_cols.append(col)

        # 构建预测数据
        regression_df = df[[self.duration_col, self.event_col] + covariates].copy()

        if categorical_cols:
            dummies = pd.get_dummies(df[categorical_cols], drop_first=True, dtype=float)
            regression_df = pd.concat([regression_df, dummies], axis=1)
            regression_df.drop(columns=categorical_cols, inplace=True)

        # 确保预测数据有与训练数据相同的列
        expected_cols = set(self.cph.summary.index)
        for col in expected_cols:
            if col not in regression_df.columns:
                regression_df[col] = 0  # 缺失列设为 0（相当于该类别不存在）

        # 只保留需要的列并按正确顺序排列
        regression_df = regression_df[list(expected_cols)]

        # 计算风险评分
        try:
            risk_scores = self.cph.predict_partial_hazard(regression_df)
            return risk_scores.tolist()
        except Exception as e:
            raise ValueError(f"预测失败: {str(e)}")

    def get_risk_categories(
        self,
        records: List[DeviationRecord],
        low_threshold: float = 1.0,
        high_threshold: float = 2.0,
    ) -> List[str]:
        """
        将风险评分分类为低/中/高风险

        Args:
            records: 偏差记录列表
            low_threshold: 低风险阈值（默认为 1.0）
            high_threshold: 高风险阈值（默认为 2.0）

        Returns:
            风险类别列表（"low", "medium", "high"）
        """
        risk_scores = self.predict(records)
        categories = []

        for score in risk_scores:
            if score < low_threshold:
                categories.append("low")
            elif score < high_threshold:
                categories.append("medium")
            else:
                categories.append("high")

        return categories

    def to_dict(self) -> Dict[str, Any]:
        """
        导出分析结果为字典

        Returns:
            包含所有分析结果的字典
        """
        if self.result is None:
            raise ValueError("模型尚未拟合，请先调用 fit() 方法")

        return {
            "hazard_ratios": self.result.hazard_ratios,
            "confidence_intervals": {
                k: (round(v[0], 4), round(v[1], 4))
                for k, v in self.result.confidence_intervals.items()
            },
            "p_values": {
                k: round(v, 6)
                for k, v in self.result.p_values.items()
            },
            "significant_factors": self.result.significant_factors,
            "concordance_index": round(self.result.concordance_index, 4),
            "interpretation": self._generate_interpretation(),
        }

    def _generate_interpretation(self) -> Dict[str, str]:
        """
        生成结果解释

        Returns:
            各因素的解释字典
        """
        if self.result is None:
            return {}

        interpretation = {}

        for factor, hr in self.result.hazard_ratios.items():
            p = self.result.p_values.get(factor, 1.0)
            ci = self.result.confidence_intervals.get(factor, (0, 0))

            if p < 0.05:
                if hr > 1:
                    direction = "增加"
                    magnitude = "显著"
                else:
                    direction = "降低"
                    magnitude = "显著"
            else:
                direction = "无显著影响"
                magnitude = ""

            interpretation[factor] = {
                "hr": round(hr, 4),
                "ci": f"[{round(ci[0], 4)}, {round(ci[1], 4)}]",
                "p": round(p, 6),
                "direction": direction,
                "magnitude": magnitude,
            }

        return interpretation

    def get_forest_plot_data(self) -> List[Dict[str, Any]]:
        """
        获取用于绘制森林图的数据

        Returns:
            包含森林图所需数据的列表
        """
        if self.result is None:
            raise ValueError("模型尚未拟合，请先调用 fit() 方法")

        forest_data = []

        for factor in self.result.hazard_ratios.keys():
            hr = self.result.hazard_ratios[factor]
            ci = self.result.confidence_intervals.get(factor, (0, 0))
            p = self.result.p_values.get(factor, 1.0)

            forest_data.append({
                "factor": factor,
                "hr": hr,
                "ci_lower": ci[0],
                "ci_upper": ci[1],
                "p_value": p,
                "is_significant": p < 0.05,
            })

        # 按 HR 值排序
        forest_data.sort(key=lambda x: x["hr"], reverse=True)

        return forest_data