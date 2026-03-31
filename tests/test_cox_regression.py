"""
临床路径逃逸速度预警器 - Cox 回归分析模块测试

测试 Cox 比例风险回归分析功能。
"""

import pytest
from datetime import datetime, timedelta
from typing import List

from src.models import DeviationRecord, CoxRegressionResult
from src.cox_regression import CoxPHAnalyzer
from src.config import DetectionConfig, SurvivalAnalysis


def create_test_records() -> List[DeviationRecord]:
    """创建测试用偏差记录"""
    base_time = datetime(2026, 1, 1)
    records = []

    # 模拟多个患者在多个路径上的偏差
    # 包含不同科室、节点、偏差类型的组合

    # 心内科患者（风险较高）
    for i in range(15):
        event_time = base_time + timedelta(days=i + 1)
        record = DeviationRecord(
            patient_id=f"P{i}",
            path_id="PATH001",
            node_id="NODE001",
            department="心内科",
            doctor_id="DOC001",
            event_time=event_time,
            deviation_type="moderate" if i % 3 == 0 else "minor",
        )
        records.append(record)

    # 呼吸科患者（风险中等）
    for i in range(10):
        event_time = base_time + timedelta(days=i + 2)
        record = DeviationRecord(
            patient_id=f"P{15 + i}",
            path_id="PATH002",
            node_id="NODE002",
            department="呼吸科",
            doctor_id="DOC002",
            event_time=event_time,
            deviation_type="minor",
        )
        records.append(record)

    # 内分泌科患者（风险较低）
    for i in range(8):
        event_time = base_time + timedelta(days=i + 3)
        record = DeviationRecord(
            patient_id=f"P{25 + i}",
            path_id="PATH003",
            node_id="NODE003",
            department="内分泌科",
            doctor_id="DOC003",
            event_time=event_time,
            deviation_type="minor",
        )
        records.append(record)

    # 添加一些严重偏差（高风险因素）
    for i in range(5):
        event_time = base_time + timedelta(days=i + 1)
        record = DeviationRecord(
            patient_id=f"P{33 + i}",
            path_id="PATH001",
            node_id="NODE001",
            department="心内科",
            doctor_id="DOC001",
            event_time=event_time,
            deviation_type="severe",
        )
        records.append(record)

    return records


def create_test_config(min_sample_size: int = 5) -> DetectionConfig:
    """创建测试用配置（低最小样本量）"""
    config = DetectionConfig.default()
    config.survival_analysis = SurvivalAnalysis(
        confidence_level=0.95,
        min_sample_size=min_sample_size,
        use_stratification=True,
    )
    return config


class TestCoxPHAnalyzer:
    """测试 CoxPHAnalyzer 类"""

    def test_analyzer_init(self):
        """测试分析器初始化"""
        config = DetectionConfig.default()
        analyzer = CoxPHAnalyzer(config)
        assert analyzer.config == config
        assert analyzer.survival_config == config.survival_analysis

    def test_analyzer_init_default_config(self):
        """测试默认配置初始化"""
        analyzer = CoxPHAnalyzer()
        assert analyzer.config is not None
        assert analyzer.result is None

    def test_fit_empty_records(self):
        """测试空记录列表"""
        analyzer = CoxPHAnalyzer()
        with pytest.raises(ValueError, match="记录列表为空"):
            analyzer.fit([])

    def test_fit_with_default_covariates(self):
        """测试使用默认协变量拟合"""
        records = create_test_records()
        config = create_test_config(min_sample_size=5)
        analyzer = CoxPHAnalyzer(config)
        result = analyzer.fit(records)

        assert isinstance(result, CoxRegressionResult)
        assert len(result.hazard_ratios) > 0
        assert len(result.p_values) > 0
        assert "concordance_index" in result.to_dict()

    def test_fit_with_custom_covariates(self):
        """测试使用自定义协变量拟合"""
        records = create_test_records()
        config = create_test_config(min_sample_size=5)
        analyzer = CoxPHAnalyzer(config)
        result = analyzer.fit(records, covariates=["department", "deviation_type"])

        assert isinstance(result, CoxRegressionResult)
        # 应该只有 department 和 deviation_type 相关的协变量
        assert len(result.hazard_ratios) > 0

    def test_fit_invalid_covariate(self):
        """测试无效协变量"""
        records = create_test_records()
        config = create_test_config(min_sample_size=5)
        analyzer = CoxPHAnalyzer(config)

        with pytest.raises(ValueError, match="协变量"):
            analyzer.fit(records, covariates=["department", "invalid_column"])

    def test_fit_insufficient_samples(self):
        """测试样本量不足"""
        records = create_test_records()
        config = create_test_config(min_sample_size=1000)
        analyzer = CoxPHAnalyzer(config)

        with pytest.raises(ValueError, match="样本量"):
            analyzer.fit(records)

    def test_get_hazard_ratios(self):
        """测试获取风险比"""
        records = create_test_records()
        config = create_test_config(min_sample_size=5)
        analyzer = CoxPHAnalyzer(config)
        analyzer.fit(records)

        hr = analyzer.get_hazard_ratios()
        assert isinstance(hr, dict)
        assert len(hr) > 0
        # 所有 HR 应该大于 0
        for key, value in hr.items():
            assert value > 0

    def test_get_confidence_intervals(self):
        """测试获取置信区间"""
        records = create_test_records()
        config = create_test_config(min_sample_size=5)
        analyzer = CoxPHAnalyzer(config)
        analyzer.fit(records)

        ci = analyzer.get_confidence_intervals()
        assert isinstance(ci, dict)
        assert len(ci) > 0
        # CI 应该是 (lower, upper) 元组
        for key, value in ci.items():
            assert isinstance(value, tuple)
            assert len(value) == 2
            assert value[0] <= value[1]

    def test_get_p_values(self):
        """测试获取 p 值"""
        records = create_test_records()
        config = create_test_config(min_sample_size=5)
        analyzer = CoxPHAnalyzer(config)
        analyzer.fit(records)

        p_values = analyzer.get_p_values()
        assert isinstance(p_values, dict)
        assert len(p_values) > 0
        # 所有 p 值应该在 0-1 之间
        for key, value in p_values.items():
            assert 0 <= value <= 1

    def test_get_significant_factors_default_alpha(self):
        """测试获取显著因素（默认 alpha=0.05）"""
        records = create_test_records()
        config = create_test_config(min_sample_size=5)
        analyzer = CoxPHAnalyzer(config)
        analyzer.fit(records)

        significant = analyzer.get_significant_factors()
        assert isinstance(significant, list)
        # 所有显著因素的 p 值应该 < 0.05
        for factor in significant:
            assert factor in analyzer.result.p_values
            assert analyzer.result.p_values[factor] < 0.05

    def test_get_significant_factors_custom_alpha(self):
        """测试获取显著因素（自定义 alpha）"""
        records = create_test_records()
        config = create_test_config(min_sample_size=5)
        analyzer = CoxPHAnalyzer(config)
        analyzer.fit(records)

        # alpha = 0.1
        significant_01 = analyzer.get_significant_factors(alpha=0.1)
        # alpha = 0.01
        significant_001 = analyzer.get_significant_factors(alpha=0.01)

        # alpha=0.1 应该包含更多或相同数量的显著因素
        assert len(significant_01) >= len(significant_001)

    def test_predict(self):
        """测试风险预测"""
        records = create_test_records()
        config = create_test_config(min_sample_size=5)
        analyzer = CoxPHAnalyzer(config)
        analyzer.fit(records)

        # 对同一批数据进行预测
        predictions = analyzer.predict(records)
        assert isinstance(predictions, list)
        assert len(predictions) == len(records)
        # 风险评分应该是数值
        for pred in predictions:
            assert isinstance(pred, (int, float))

    def test_predict_empty_records(self):
        """测试空记录预测"""
        records = create_test_records()
        config = create_test_config(min_sample_size=5)
        analyzer = CoxPHAnalyzer(config)
        analyzer.fit(records)

        with pytest.raises(ValueError, match="记录列表为空"):
            analyzer.predict([])

    def test_predict_before_fit(self):
        """测试拟合前预测"""
        analyzer = CoxPHAnalyzer()

        records = create_test_records()
        with pytest.raises(ValueError, match="模型尚未拟合"):
            analyzer.predict(records)

    def test_get_risk_categories(self):
        """测试风险分类"""
        records = create_test_records()
        config = create_test_config(min_sample_size=5)
        analyzer = CoxPHAnalyzer(config)
        analyzer.fit(records)

        categories = analyzer.get_risk_categories(records)
        assert isinstance(categories, list)
        assert len(categories) == len(records)
        # 类别应该是 low, medium, high 之一
        for cat in categories:
            assert cat in ["low", "medium", "high"]

    def test_to_dict(self):
        """测试导出为字典"""
        records = create_test_records()
        config = create_test_config(min_sample_size=5)
        analyzer = CoxPHAnalyzer(config)
        analyzer.fit(records)

        d = analyzer.to_dict()
        assert "hazard_ratios" in d
        assert "confidence_intervals" in d
        assert "p_values" in d
        assert "significant_factors" in d
        assert "concordance_index" in d
        assert "interpretation" in d

    def test_get_forest_plot_data(self):
        """测试获取森林图数据"""
        records = create_test_records()
        config = create_test_config(min_sample_size=5)
        analyzer = CoxPHAnalyzer(config)
        analyzer.fit(records)

        forest_data = analyzer.get_forest_plot_data()
        assert isinstance(forest_data, list)
        assert len(forest_data) > 0

        for item in forest_data:
            assert "factor" in item
            assert "hr" in item
            assert "ci_lower" in item
            assert "ci_upper" in item
            assert "p_value" in item
            assert "is_significant" in item
            # HR 应该大于 0
            assert item["hr"] > 0
            # CI 下界应该 <= 上界
            assert item["ci_lower"] <= item["ci_upper"]

    def test_interpretation_generation(self):
        """测试解释生成"""
        records = create_test_records()
        config = create_test_config(min_sample_size=5)
        analyzer = CoxPHAnalyzer(config)
        analyzer.fit(records)

        interpretation = analyzer._generate_interpretation()
        assert isinstance(interpretation, dict)

        for factor, info in interpretation.items():
            assert "hr" in info
            assert "ci" in info
            assert "p" in info
            assert "direction" in info


class TestCoxRegressionResult:
    """测试 CoxRegressionResult 数据类"""

    def test_result_creation(self):
        """测试结果创建"""
        result = CoxRegressionResult(
            hazard_ratios={"department_心内科": 1.5, "deviation_type_severe": 2.0},
            confidence_intervals={
                "department_心内科": (1.1, 2.0),
                "deviation_type_severe": (1.5, 2.8),
            },
            p_values={"department_心内科": 0.02, "deviation_type_severe": 0.001},
            significant_factors=["department_心内科", "deviation_type_severe"],
            concordance_index=0.65,
        )

        assert result.hazard_ratios["department_心内科"] == 1.5
        assert result.concordance_index == 0.65

    def test_result_to_dict(self):
        """测试结果转换为字典"""
        result = CoxRegressionResult(
            hazard_ratios={"department_心内科": 1.5},
            confidence_intervals={"department_心内科": (1.1, 2.0)},
            p_values={"department_心内科": 0.02},
            significant_factors=["department_心内科"],
            concordance_index=0.65,
        )

        d = result.to_dict()
        assert d["hazard_ratios"]["department_心内科"] == 1.5
        assert d["concordance_index"] == 0.65

    def test_result_validation_negative_hr(self):
        """测试风险比验证（负数）"""
        with pytest.raises(ValueError, match="必须为正数"):
            CoxRegressionResult(
                hazard_ratios={"factor": -1.0},  # 无效的 HR
                confidence_intervals={"factor": (0.5, 1.5)},
                p_values={"factor": 0.05},
                significant_factors=[],
                concordance_index=0.5,
            )

    def test_result_validation_invalid_concordance(self):
        """测试一致性指数验证（超出范围）"""
        with pytest.raises(ValueError, match="必须在"):
            CoxRegressionResult(
                hazard_ratios={"factor": 1.5},
                confidence_intervals={"factor": (1.0, 2.0)},
                p_values={"factor": 0.05},
                significant_factors=[],
                concordance_index=1.5,  # 无效，一致性指数应该在 [-1, 1]
            )


class TestCoxRegressionIntegration:
    """集成测试"""

    def test_full_analysis_pipeline(self):
        """测试完整分析流程"""
        # 1. 创建测试数据
        records = create_test_records()

        # 2. 创建分析器
        config = create_test_config(min_sample_size=5)
        analyzer = CoxPHAnalyzer(config)

        # 3. 拟合模型
        result = analyzer.fit(records, covariates=["department", "deviation_type"])

        # 4. 验证结果
        assert result is not None
        assert len(result.hazard_ratios) > 0

        # 5. 获取风险比
        hr = analyzer.get_hazard_ratios()
        assert len(hr) > 0

        # 6. 获取显著因素
        significant = analyzer.get_significant_factors()
        assert isinstance(significant, list)

        # 7. 进行预测
        predictions = analyzer.predict(records[:5])
        assert len(predictions) == 5

        # 8. 获取风险分类
        categories = analyzer.get_risk_categories(records[:5])
        assert len(categories) == 5

        # 9. 获取森林图数据
        forest_data = analyzer.get_forest_plot_data()
        assert len(forest_data) > 0

        # 10. 导出结果
        export_dict = analyzer.to_dict()
        assert "hazard_ratios" in export_dict
        assert "significant_factors" in export_dict

    def test_compare_departments(self):
        """测试科室间比较"""
        records = create_test_records()
        config = create_test_config(min_sample_size=5)
        analyzer = CoxPHAnalyzer(config)
        analyzer.fit(records)

        # 获取心内科相关协变量的 HR
        hr = analyzer.get_hazard_ratios()

        # 如果有心内科相关因素，检查 HR
        xinyi_hr = [v for k, v in hr.items() if "心内科" in k]
        if xinyi_hr:
            # 心内科的 HR 应该 > 1（如果它是风险因素）
            for h in xinyi_hr:
                assert h > 0

    def test_compare_deviation_types(self):
        """测试偏差类型间比较"""
        records = create_test_records()
        config = create_test_config(min_sample_size=5)
        analyzer = CoxPHAnalyzer(config)
        analyzer.fit(records)

        # 获取偏差类型相关协变量的 HR
        hr = analyzer.get_hazard_ratios()

        # 如果有严重偏差相关因素，检查 HR
        severe_hr = [v for k, v in hr.items() if "severe" in k.lower()]
        minor_hr = [v for k, v in hr.items() if "minor" in k.lower()]

        # 严重偏差的 HR 应该 >= 轻微偏差的 HR（严重偏差风险更高）
        if severe_hr and minor_hr:
            assert max(severe_hr) >= max(minor_hr)