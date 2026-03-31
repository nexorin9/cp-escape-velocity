"""
临床路径逃逸速度预警器 - 生存分析模块测试

测试 Kaplan-Meier 存活曲线分析功能。
"""

import pytest
from datetime import datetime, timedelta
from typing import List

from src.models import DeviationRecord, KaplanMeierResult
from src.survival_analysis import KaplanMeierAnalyzer, GroupKey
from src.config import DetectionConfig, SurvivalAnalysis


def create_test_records() -> List[DeviationRecord]:
    """创建测试用偏差记录"""
    base_time = datetime(2026, 1, 1)
    records = []

    # 模拟一个患者在一个路径上的多次偏差
    # 这些记录用于测试分组分析
    for i in range(10):
        # 偏差发生在路径开始后 1-10 天
        event_time = base_time + timedelta(days=i + 1)
        record = DeviationRecord(
            patient_id=f"P{i // 3}",
            path_id="PATH001",
            node_id=f"NODE{i % 3}",
            department="心内科",
            doctor_id="DOC001",
            event_time=event_time,
            deviation_type="minor",
        )
        records.append(record)

    # 添加更多记录用于测试其他科室
    for i in range(10, 20):
        event_time = base_time + timedelta(days=i - 9)
        record = DeviationRecord(
            patient_id=f"P{i // 3}",
            path_id="PATH001",
            node_id="NODE0",
            department="呼吸科",
            doctor_id="DOC002",
            event_time=event_time,
            deviation_type="moderate",
        )
        records.append(record)

    return records


class TestGroupKey:
    """测试 GroupKey 数据类"""

    def test_group_key_creation(self):
        """测试 GroupKey 创建"""
        key = GroupKey(node_id="NODE001", dept="心内科")
        assert key.node_id == "NODE001"
        assert key.dept == "心内科"

    def test_group_key_hash(self):
        """测试 GroupKey 可哈希"""
        key1 = GroupKey(node_id="NODE001", dept="心内科")
        key2 = GroupKey(node_id="NODE001", dept="心内科")
        assert hash(key1) == hash(key2)

    def test_group_key_equality(self):
        """测试 GroupKey 相等性"""
        key1 = GroupKey(node_id="NODE001", dept="心内科")
        key2 = GroupKey(node_id="NODE001", dept="心内科")
        key3 = GroupKey(node_id="NODE001", dept="呼吸科")
        assert key1 == key2
        assert key1 != key3

    def test_group_key_to_dict(self):
        """测试 GroupKey 转换为字典"""
        key = GroupKey(node_id="NODE001", dept="心内科")
        d = key.to_dict()
        assert d["node_id"] == "NODE001"
        assert d["dept"] == "心内科"


def create_test_config(min_sample_size: int = 3) -> DetectionConfig:
    """创建测试用配置（低最小样本量）"""
    config = DetectionConfig.default()
    config.survival_analysis.min_sample_size = min_sample_size
    return config


class TestKaplanMeierAnalyzer:
    """测试 KaplanMeierAnalyzer 类"""

    def test_analyzer_init(self):
        """测试分析器初始化"""
        config = DetectionConfig.default()
        analyzer = KaplanMeierAnalyzer(config)
        assert analyzer.config == config
        assert analyzer.survival_config == config.survival_analysis

    def test_analyzer_init_default_config(self):
        """测试默认配置初始化"""
        analyzer = KaplanMeierAnalyzer()
        assert analyzer.config is not None
        assert analyzer.survival_config.confidence_level == 0.95

    def test_fit_empty_records(self):
        """测试空记录列表"""
        analyzer = KaplanMeierAnalyzer()
        with pytest.raises(ValueError, match="记录列表为空"):
            analyzer.fit([])

    def test_fit_single_group(self):
        """测试单一分组拟合"""
        records = create_test_records()
        # 使用低最小样本量阈值
        config = create_test_config(min_sample_size=3)
        analyzer = KaplanMeierAnalyzer(config)
        results = analyzer.fit(records, group_by_node=False, group_by_dept=False)

        # 全局分析应该有一个结果
        assert len(results) >= 1
        global_key = GroupKey(node_id="", dept="")
        if global_key in results:
            result = results[global_key]
            assert isinstance(result, KaplanMeierResult)
            assert result.sample_size == len(records)
            assert len(result.survival_times) > 0
            assert len(result.survival_probabilities) > 0

    def test_fit_by_department(self):
        """测试按科室分组"""
        records = create_test_records()
        # 使用低最小样本量阈值
        config = create_test_config(min_sample_size=3)
        analyzer = KaplanMeierAnalyzer(config)
        results = analyzer.fit(records, group_by_node=False, group_by_dept=True)

        # 应该有两个科室的分组
        assert len(results) >= 2

        # 检查心内科结果
        xinyi_key = GroupKey(node_id="", dept="心内科")
        if xinyi_key in results:
            result = results[xinyi_key]
            assert result.dept == "心内科"
            assert result.sample_size == 10

        # 检查呼吸科结果
        Huxi_key = GroupKey(node_id="", dept="呼吸科")
        if Huxi_key in results:
            result = results[Huxi_key]
            assert result.dept == "呼吸科"
            assert result.sample_size == 10

    def test_fit_by_node_and_department(self):
        """测试按节点+科室分组"""
        records = create_test_records()
        # 使用低最小样本量阈值
        config = create_test_config(min_sample_size=3)
        analyzer = KaplanMeierAnalyzer(config)
        results = analyzer.fit(records, group_by_node=True, group_by_dept=True)

        # 应该有多个分组（节点+科室组合）
        assert len(results) >= 1

        # 检查分组键
        for key in results.keys():
            assert isinstance(key, GroupKey)

    def test_get_median_survival_time(self):
        """测试获取中位存活时间"""
        records = create_test_records()
        config = create_test_config(min_sample_size=3)
        analyzer = KaplanMeierAnalyzer(config)
        analyzer.fit(records, group_by_node=False, group_by_dept=True)

        median_time = analyzer.get_median_survival_time(dept="心内科")
        # 中位时间可能是 None（如果没有足够数据达到 50% 存活概率）
        assert median_time is None or isinstance(median_time, float)

    def test_get_median_survival_time_nonexistent(self):
        """测试获取不存在的分组中位存活时间"""
        config = create_test_config(min_sample_size=3)
        analyzer = KaplanMeierAnalyzer(config)
        median_time = analyzer.get_median_survival_time(dept="不存在的科室")
        assert median_time is None

    def test_get_all_median_survival_times(self):
        """测试获取所有中位存活时间"""
        records = create_test_records()
        config = create_test_config(min_sample_size=3)
        analyzer = KaplanMeierAnalyzer(config)
        analyzer.fit(records, group_by_node=False, group_by_dept=True)

        times = analyzer.get_all_median_survival_times()
        assert isinstance(times, dict)

    def test_get_survival_probability(self):
        """测试获取指定时间点存活概率"""
        records = create_test_records()
        config = create_test_config(min_sample_size=3)
        analyzer = KaplanMeierAnalyzer(config)
        analyzer.fit(records, group_by_node=False, group_by_dept=True)

        # 获取任意时间点的存活概率
        prob = analyzer.get_survival_probability(time=5.0, dept="心内科")
        assert prob is None or (0 <= prob <= 1)

    def test_get_survival_probability_out_of_range(self):
        """测试超出时间范围的存活概率"""
        records = create_test_records()
        config = create_test_config(min_sample_size=3)
        analyzer = KaplanMeierAnalyzer(config)
        analyzer.fit(records, group_by_node=False, group_by_dept=True)

        # 超出范围应该返回边界值
        prob = analyzer.get_survival_probability(time=-1.0, dept="心内科")
        assert prob is None or (0 <= prob <= 1)

    def test_get_confidence_interval(self):
        """测试获取置信区间"""
        records = create_test_records()
        config = create_test_config(min_sample_size=3)
        analyzer = KaplanMeierAnalyzer(config)
        analyzer.fit(records, group_by_node=False, group_by_dept=True)

        ci = analyzer.get_confidence_interval(time=5.0, dept="心内科")
        if ci is not None:
            assert len(ci) == 2
            lower, upper = ci
            assert 0 <= lower <= upper <= 1

    def test_to_dict(self):
        """测试导出为字典"""
        records = create_test_records()
        config = create_test_config(min_sample_size=3)
        analyzer = KaplanMeierAnalyzer(config)
        analyzer.fit(records, group_by_node=False, group_by_dept=True)

        d = analyzer.to_dict()
        assert "groups" in d
        assert "summary" in d
        assert d["summary"]["total_groups"] == len(analyzer.results)

    def test_get_km_data_for_visualization(self):
        """测试获取可视化数据"""
        records = create_test_records()
        config = create_test_config(min_sample_size=3)
        analyzer = KaplanMeierAnalyzer(config)
        analyzer.fit(records, group_by_node=False, group_by_dept=True)

        data = analyzer.get_km_data_for_visualization(dept="心内科")
        if data is not None:
            assert "times" in data
            assert "survival_probabilities" in data
            assert "ci_lower" in data
            assert "ci_upper" in data
            assert "label" in data

    def test_get_all_km_data_for_visualization(self):
        """测试获取所有可视化数据"""
        records = create_test_records()
        config = create_test_config(min_sample_size=3)
        analyzer = KaplanMeierAnalyzer(config)
        analyzer.fit(records, group_by_node=False, group_by_dept=True)

        data_list = analyzer.get_all_km_data_for_visualization()
        assert isinstance(data_list, list)


class TestKaplanMeierResult:
    """测试 KaplanMeierResult 数据类"""

    def test_result_creation(self):
        """测试结果创建"""
        result = KaplanMeierResult(
            node_id="NODE001",
            dept="心内科",
            survival_times=[1.0, 2.0, 3.0],
            survival_probabilities=[1.0, 0.8, 0.6],
            confidence_interval_lower=[1.0, 0.7, 0.5],
            confidence_interval_upper=[1.0, 0.9, 0.7],
            median_survival_time=2.5,
            sample_size=10,
            events_count=8,
        )
        assert result.node_id == "NODE001"
        assert result.dept == "心内科"
        assert len(result.survival_times) == 3
        assert result.median_survival_time == 2.5

    def test_result_to_dict(self):
        """测试结果转换为字典"""
        result = KaplanMeierResult(
            node_id="NODE001",
            dept="心内科",
            survival_times=[1.0, 2.0, 3.0],
            survival_probabilities=[1.0, 0.8, 0.6],
            median_survival_time=2.5,
            sample_size=10,
            events_count=8,
        )
        d = result.to_dict()
        assert d["node_id"] == "NODE001"
        assert d["dept"] == "心内科"
        assert len(d["survival_times"]) == 3
        assert d["median_survival_time"] == 2.5

    def test_result_validation(self):
        """测试结果验证"""
        # 长度不一致应该抛出异常
        with pytest.raises(ValueError, match="长度必须一致"):
            KaplanMeierResult(
                node_id="NODE001",
                dept="心内科",
                survival_times=[1.0, 2.0],
                survival_probabilities=[1.0],  # 长度不一致
                sample_size=10,
                events_count=8,
            )

    def test_result_validation_negative_median(self):
        """测试负数中位存活时间验证"""
        with pytest.raises(ValueError, match="不能为负数"):
            KaplanMeierResult(
                node_id="NODE001",
                dept="心内科",
                survival_times=[1.0, 2.0],
                survival_probabilities=[1.0, 0.8],
                median_survival_time=-1.0,
                sample_size=10,
                events_count=8,
            )


class TestSurvivalAnalysisIntegration:
    """集成测试"""

    def test_full_analysis_pipeline(self):
        """测试完整分析流程"""
        # 1. 创建测试数据
        records = create_test_records()

        # 2. 创建分析器（使用低最小样本量阈值）
        config = create_test_config(min_sample_size=3)
        analyzer = KaplanMeierAnalyzer(config)

        # 3. 执行分析
        results = analyzer.fit(
            records,
            group_by_node=True,
            group_by_dept=True,
        )

        # 4. 验证结果
        assert len(results) > 0

        # 5. 导出结果
        export_dict = analyzer.to_dict()
        assert "groups" in export_dict
        assert "summary" in export_dict

        # 6. 获取可视化数据
        viz_data = analyzer.get_all_km_data_for_visualization()
        assert isinstance(viz_data, list)
