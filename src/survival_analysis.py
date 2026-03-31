"""
临床路径逃逸速度预警器 - Kaplan-Meier 存活曲线分析模块

本模块实现 Kaplan-Meier 存活曲线分析，用于计算临床路径偏离的存活曲线，
找到中位存活时间（50% 节点偏离的临界时间）。
"""

from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass
import numpy as np
import pandas as pd

from lifelines import KaplanMeierFitter
from lifelines.utils import median_survival_times

from .models import DeviationRecord, KaplanMeierResult
from .config import DetectionConfig, SurvivalAnalysis


@dataclass
class GroupKey:
    """分组键"""
    node_id: str
    dept: str

    def __hash__(self) -> int:
        return hash((self.node_id, self.dept))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GroupKey):
            return False
        return self.node_id == other.node_id and self.dept == other.dept

    def to_dict(self) -> Dict[str, str]:
        return {"node_id": self.node_id, "dept": self.dept}


class KaplanMeierAnalyzer:
    """
    Kaplan-Meier 存活曲线分析器

    用于对每个节点/科室计算偏离存活曲线，找到中位存活时间。

    Attributes:
        config: 生存分析配置
        kmfitter: Kaplan-Meier 拟合器实例
        results: 各分组的分析结果
        duration_col: 持续时间列名
        event_col: 事件列名（1=发生偏离，0=截尾）
    """

    def __init__(self, config: Optional[DetectionConfig] = None):
        """
        初始化 Kaplan-Meier 分析器

        Args:
            config: 检测配置（包含生存分析配置）
        """
        self.config = config or DetectionConfig.default()
        self.survival_config = self.config.survival_analysis
        self.kmfitter: KaplanMeierFitter = KaplanMeierFitter()
        self.results: Dict[GroupKey, KaplanMeierResult] = {}
        self.duration_col = "duration"
        self.event_col = "event"

    def fit(
        self,
        records: List[DeviationRecord],
        group_by_node: bool = True,
        group_by_dept: bool = True,
    ) -> Dict[GroupKey, KaplanMeierResult]:
        """
        按 node_id + department 分层拟合 KM 曲线

        Args:
            records: 偏差记录列表
            group_by_node: 是否按节点分组
            group_by_dept: 是否按科室分组

        Returns:
            分组键到分析结果的字典

        Raises:
            ValueError: 记录列表为空
        """
        if not records:
            raise ValueError("记录列表为空，请提供有效的偏差记录")

        # 构建 DataFrame
        df = self._prepare_dataframe(records)

        # 确定分组策略
        if group_by_node and group_by_dept:
            group_keys = self._get_group_keys(df, ["node_id", "department"])
        elif group_by_node:
            group_keys = self._get_group_keys(df, ["node_id"])
        elif group_by_dept:
            group_keys = self._get_group_keys(df, ["department"])
        else:
            # 全局分析 - 使用所有数据
            global_key = GroupKey(node_id="", dept="")
            group_keys = {global_key: np.ones(len(df), dtype=bool)}

        # 对每个分组拟合 KM 曲线
        self.results = {}
        for key, mask in group_keys.items():
            if not isinstance(mask, np.ndarray):
                # mask 格式错误，跳过
                continue
            group_df = df.loc[mask]
            if len(group_df) < self.survival_config.min_sample_size:
                # 样本量过少，跳过
                continue

            try:
                result = self._fit_single_group(group_df, key)
                if result:
                    self.results[key] = result
            except Exception:
                # 拟合失败，跳过该分组
                continue

        return self.results

    def _prepare_dataframe(self, records: List[DeviationRecord]) -> pd.DataFrame:
        """
        将偏差记录转换为分析用 DataFrame

        对于每个患者-路径组合，计算：
        - duration: 从路径开始到偏差事件的时间（天）
        - event: 是否发生偏差（1=是，0=截尾/未观察到）

        Args:
            records: 偏差记录列表

        Returns:
            包含 duration 和 event 列的 DataFrame
        """
        # 转换为字典列表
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
        # 假设路径开始时间是该组合第一次偏差记录时间
        df["path_start_time"] = df.groupby(["patient_id", "path_id"])["event_time"].transform("min")

        # 计算持续时间（天）
        df["duration"] = (df["event_time"] - df["path_start_time"]).dt.total_seconds() / (24 * 3600)

        # 事件标记：所有记录都是偏差事件（event=1）
        df["event"] = 1

        return df

    def _get_group_keys(
        self, df: pd.DataFrame, group_cols: List[str]
    ) -> Dict[GroupKey, np.ndarray]:
        """
        获取分组键及其对应的布尔掩码

        Args:
            df: DataFrame
            group_cols: 分组列名列表

        Returns:
            分组键到布尔掩码的字典
        """
        group_keys = {}

        if "node_id" in group_cols and "department" in group_cols:
            # 按 node_id + department 分组
            for (node_id, dept), group_df in df.groupby(["node_id", "department"]):
                key = GroupKey(node_id=str(node_id), dept=str(dept))
                group_keys[key] = df.index.isin(group_df.index)
        elif "node_id" in group_cols:
            for node_id, group_df in df.groupby("node_id"):
                key = GroupKey(node_id=str(node_id), dept="")
                group_keys[key] = df.index.isin(group_df.index)
        elif "department" in group_cols:
            for dept, group_df in df.groupby("department"):
                key = GroupKey(node_id="", dept=str(dept))
                group_keys[key] = df.index.isin(group_df.index)

        return group_keys

    def _fit_single_group(
        self, group_df: pd.DataFrame, key: GroupKey
    ) -> Optional[KaplanMeierResult]:
        """
        对单个分组拟合 KM 曲线

        Args:
            group_df: 分组数据
            key: 分组键

        Returns:
            KaplanMeierResult 或 None
        """
        if len(group_df) == 0:
            return None

        # 创建新的拟合器
        kmf = KaplanMeierFitter()

        # 确定标签和存储用的 node_id/dept
        # 全局分析时使用特殊占位符
        if key.node_id == "" and key.dept == "":
            result_node_id = "GLOBAL"
            result_dept = "GLOBAL"
            label = "global"
        elif key.node_id == "":
            result_node_id = "ALL"
            result_dept = key.dept
            label = key.dept
        else:
            result_node_id = key.node_id
            result_dept = key.dept
            label = f"{key.node_id}_{key.dept}" if key.dept else key.node_id

        # 拟合
        kmf.fit(
            group_df[self.duration_col],
            group_df[self.event_col],
            label=label,
        )

        # 提取存活时间和概率
        survival_times = list(kmf.survival_function_.index)
        survival_probabilities = list(kmf.survival_function_[label].values)

        # 计算置信区间
        confidence_level = self.survival_config.confidence_level
        ci_lower = []
        ci_upper = []

        if hasattr(kmf, "confidence_interval_") and not kmf.confidence_interval_.empty:
            ci_df = kmf.confidence_interval_
            for t in survival_times:
                if t in ci_df.index:
                    lower_col = ci_df.columns[0]
                    upper_col = ci_df.columns[1]
                    ci_lower.append(float(ci_df.loc[t, lower_col]))
                    ci_upper.append(float(ci_df.loc[t, upper_col]))
                else:
                    ci_lower.append(0.0)
                    ci_upper.append(1.0)
        else:
            ci_lower = [0.0] * len(survival_probabilities)
            ci_upper = [1.0] * len(survival_probabilities)

        # 计算中位存活时间
        median_survival = None
        try:
            # 获取中位存活时间
            median_survival = kmf.median_survival_time_
            if np.isnan(median_survival):
                median_survival = None
        except Exception:
            # 无法计算中位时间（可能没有足够的数据）
            median_survival = None

        # 事件数量
        events_count = int(group_df[self.event_col].sum())

        # 构建结果
        result = KaplanMeierResult(
            node_id=result_node_id,
            dept=result_dept,
            survival_times=survival_times,
            survival_probabilities=survival_probabilities,
            confidence_interval_lower=ci_lower,
            confidence_interval_upper=ci_upper,
            median_survival_time=median_survival,
            sample_size=len(group_df),
            events_count=events_count,
        )

        return result

    def get_median_survival_time(
        self, node_id: Optional[str] = None, dept: Optional[str] = None
    ) -> Optional[float]:
        """
        获取指定分组的中位存活时间

        Args:
            node_id: 节点 ID（可选）
            dept: 科室名称（可选）

        Returns:
            中位存活时间（天数），如果无法计算则返回 None
        """
        key = GroupKey(node_id=node_id or "", dept=dept or "")
        if key in self.results:
            return self.results[key].median_survival_time
        return None

    def get_all_median_survival_times(self) -> Dict[str, Optional[float]]:
        """
        获取所有分组的中位存活时间

        Returns:
            分组描述到中位存活时间的字典
        """
        result = {}
        for key, km_result in self.results.items():
            label = f"{key.node_id}_{key.dept}" if key.node_id else key.dept
            result[label] = km_result.median_survival_time
        return result

    def get_survival_probability(
        self, time: float, node_id: Optional[str] = None, dept: Optional[str] = None
    ) -> Optional[float]:
        """
        给定时间点返回存活概率

        Args:
            time: 时间点（天）
            node_id: 节点 ID（可选）
            dept: 科室名称（可选）

        Returns:
            时间点的存活概率（0-1 之间），如果无法计算则返回 None
        """
        key = GroupKey(node_id=node_id or "", dept=dept or "")
        if key not in self.results:
            return None

        km_result = self.results[key]
        survival_times = km_result.survival_times
        survival_probs = km_result.survival_probabilities

        if not survival_times:
            return None

        # 找到最接近的时间点
        if time <= survival_times[0]:
            return survival_probs[0]
        if time >= survival_times[-1]:
            return survival_probs[-1]

        # 线性插值
        for i in range(len(survival_times) - 1):
            if survival_times[i] <= time <= survival_times[i + 1]:
                t1, t2 = survival_times[i], survival_times[i + 1]
                p1, p2 = survival_probs[i], survival_probs[i + 1]
                if t2 == t1:
                    return p1
                # 线性插值
                return p1 + (p2 - p1) * (time - t1) / (t2 - t1)

        return survival_probs[-1]

    def get_confidence_interval(
        self, time: float, node_id: Optional[str] = None, dept: Optional[str] = None
    ) -> Optional[Tuple[float, float]]:
        """
        给定时间点返回置信区间

        Args:
            time: 时间点（天）
            node_id: 节点 ID（可选）
            dept: 科室名称（可选）

        Returns:
            (下界, 上界) 元组，如果无法计算则返回 None
        """
        key = GroupKey(node_id=node_id or "", dept=dept or "")
        if key not in self.results:
            return None

        km_result = self.results[key]
        survival_times = km_result.survival_times
        ci_lower = km_result.confidence_interval_lower
        ci_upper = km_result.confidence_interval_upper

        if not survival_times:
            return None

        # 找到最接近的时间点
        if time <= survival_times[0]:
            return (ci_lower[0], ci_upper[0])
        if time >= survival_times[-1]:
            return (ci_lower[-1], ci_upper[-1])

        # 线性插值
        for i in range(len(survival_times) - 1):
            if survival_times[i] <= time <= survival_times[i + 1]:
                t1, t2 = survival_times[i], survival_times[i + 1]
                c1_lower, c2_lower = ci_lower[i], ci_lower[i + 1]
                c1_upper, c2_upper = ci_upper[i], ci_upper[i + 1]
                if t2 == t1:
                    return (c1_lower, c1_upper)
                ratio = (time - t1) / (t2 - t1)
                lower = c1_lower + (c2_lower - c1_lower) * ratio
                upper = c1_upper + (c2_upper - c1_upper) * ratio
                return (lower, upper)

        return (ci_lower[-1], ci_upper[-1])

    def to_dict(self) -> Dict[str, Any]:
        """
        导出所有结果为字典

        Returns:
            包含所有分组结果的字典
        """
        return {
            "groups": {
                f"{key.node_id}_{key.dept}" if key.node_id else key.dept: result.to_dict()
                for key, result in self.results.items()
            },
            "summary": {
                "total_groups": len(self.results),
                "median_survival_times": self.get_all_median_survival_times(),
            },
        }

    def get_km_data_for_visualization(
        self, node_id: Optional[str] = None, dept: Optional[str] = None
    ) -> Optional[Dict[str, List]]:
        """
        获取用于可视化的 KM 曲线数据

        Args:
            node_id: 节点 ID（可选）
            dept: 科室名称（可选）

        Returns:
            包含 times, survival_probabilities, ci_lower, ci_upper 的字典
        """
        key = GroupKey(node_id=node_id or "", dept=dept or "")
        if key not in self.results:
            return None

        km_result = self.results[key]
        return {
            "times": km_result.survival_times,
            "survival_probabilities": km_result.survival_probabilities,
            "ci_lower": km_result.confidence_interval_lower,
            "ci_upper": km_result.confidence_interval_upper,
            "median_survival_time": km_result.median_survival_time,
            "label": f"{key.node_id}_{key.dept}" if key.node_id else key.dept,
        }

    def get_all_km_data_for_visualization(self) -> List[Dict[str, List]]:
        """
        获取所有分组用于可视化的 KM 曲线数据

        Returns:
            包含各分组可视化数据的列表
        """
        return [
            self.get_km_data_for_visualization(key.node_id, key.dept)
            for key in self.results.keys()
        ]
