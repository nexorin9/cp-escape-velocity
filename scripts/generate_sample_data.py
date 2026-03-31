"""
临床路径逃逸速度预警器 - 样本数据生成脚本

生成 3 个月的模拟偏差记录数据，用于测试和演示。
包含已知的逃逸模式（某些科室节点偏差率随时间递增）。
"""

import csv
import random
import uuid
from datetime import datetime, timedelta
from pathlib import Path

# ============ 配置 ============
# 3 个临床路径
PATHS = [
    {"path_id": "PATH-AMI-001", "name": "急性心肌梗死临床路径", "nodes": 8},
    {"path_id": "PATH-CAP-002", "name": "社区获得性肺炎临床路径", "nodes": 6},
    {"path_id": "PATH-T2DM-003", "name": "2型糖尿病临床路径", "nodes": 7},
]

# 5 个科室
DEPARTMENTS = ["心内科", "呼吸科", "内分泌科", "急诊科", "老年医学科"]

# 10 名医生
DOCTORS = [
    {"doctor_id": "DOC-001", "name": "张明华", "dept": "心内科"},
    {"doctor_id": "DOC-002", "name": "李秀英", "dept": "心内科"},
    {"doctor_id": "DOC-003", "name": "王建国", "dept": "呼吸科"},
    {"doctor_id": "DOC-004", "name": "赵晓燕", "dept": "呼吸科"},
    {"doctor_id": "DOC-005", "name": "刘德志", "dept": "内分泌科"},
    {"doctor_id": "DOC-006", "name": "陈美玲", "dept": "内分泌科"},
    {"doctor_id": "DOC-007", "name": "周大勇", "dept": "急诊科"},
    {"doctor_id": "DOC-008", "name": "吴丽娜", "dept": "老年医学科"},
    {"doctor_id": "DOC-009", "name": "孙伟民", "dept": "急诊科"},
    {"doctor_id": "DOC-010", "name": "郑海燕", "dept": "老年医学科"},
]

# 偏差类型
DEVIATION_TYPES = ["minor", "moderate", "severe", "critical"]

# 数据时间范围：3 个月
START_DATE = datetime(2025, 10, 1)
END_DATE = datetime(2025, 12, 31)
DAYS = (END_DATE - START_DATE).days + 1  # 92 天

# 每个路径每个科室每天的基础患者数
BASE_PATIENTS_PER_DAY = 3

# ============ 逃逸模式配置 ============
# 定义哪些科室-节点组合有逃逸趋势（偏差率随时间递增）
ESCAPE_PATTERNS = {
    # (path_id, dept): {node_id_prefix: (base_rate, growth_rate)}
    # 呼吸科-社区获得性肺炎：节点3偏差率每月增长 5%
    ("PATH-CAP-002", "呼吸科"): {
        "node_3": (0.05, 0.05),
        "node_5": (0.08, 0.08),
    },
    # 老年医学科-2型糖尿病：节点2和节点4偏差率每月增长 6%
    ("PATH-T2DM-003", "老年医学科"): {
        "node_2": (0.06, 0.06),
        "node_4": (0.07, 0.07),
        "node_6": (0.04, 0.04),
    },
    # 心内科-急性心肌梗死：节点5（关键检查）偏差率每月增长 4%
    ("PATH-AMI-001", "心内科"): {
        "node_5": (0.07, 0.04),
        "node_7": (0.05, 0.03),
    },
    # 急诊科：整体偏差率偏高且略有增长
    ("PATH-AMI-001", "急诊科"): {
        "node_1": (0.15, 0.02),
        "node_2": (0.12, 0.02),
    },
    ("PATH-CAP-002", "急诊科"): {
        "node_1": (0.18, 0.03),
    },
}


def get_deviation_rate(path_id: str, dept: str, node_id: str, day_index: int) -> float:
    """
    根据路径、科室、节点和时间计算偏差概率。

    逃逸模式：偏差率 = base_rate + growth_rate * (day_index / 30)
    正常模式：基础偏差率 2-5%
    """
    # 检查是否有逃逸模式
    escape_config = ESCAPE_PATTERNS.get((path_id, dept), {})
    node_pattern = escape_config.get(node_id)

    if node_pattern:
        base_rate, growth_rate = node_pattern
        # 每月增长
        months = day_index / 30.0
        rate = base_rate + growth_rate * months
        return min(rate, 0.5)  # 上限 50%

    # 正常模式：根据科室和节点随机
    # 基础偏差率 2-5%
    dept_seed = hash(dept) % 100
    node_seed = hash(node_id) % 100
    base = 0.02 + (dept_seed + node_seed) / 100 * 0.03
    return base


def generate_node_id(path_id: str, node_index: int) -> str:
    """生成节点 ID"""
    return f"{path_id}-N{node_index:02d}"


def generate_patient_id(path_id: str, patient_seq: int) -> str:
    """生成患者 ID"""
    path_short = path_id.split("-")[1]  # AMI, CAP, T2DM
    return f"P-{path_short}-{patient_seq:05d}"


def generate_records():
    """生成所有偏差记录"""
    records = []
    record_id = 1

    # 按路径处理
    for path in PATHS:
        path_id = path["path_id"]
        node_count = path["nodes"]

        # 每天每个路径每个科室的患者数
        for day_offset in range(DAYS):
            current_date = START_DATE + timedelta(days=day_offset)

            for dept in DEPARTMENTS:
                # 获取该科室的医生
                dept_doctors = [d for d in DOCTORS if d["dept"] == dept]
                if not dept_doctors:
                    continue

                # 该天该路径该科室的患者数（有波动）
                patient_count = max(1, BASE_PATIENTS_PER_DAY + random.randint(-1, 2))

                for p_seq in range(patient_count):
                    patient_id = generate_patient_id(path_id, record_id * 1000 + p_seq)

                    # 随机分配到该路径的节点
                    node_index = random.randint(1, node_count)
                    node_id = generate_node_id(path_id, node_index)

                    # 分配医生
                    doctor = random.choice(dept_doctors)
                    doctor_id = doctor["doctor_id"]

                    # 计算偏差概率
                    dev_rate = get_deviation_rate(path_id, dept, node_id, day_offset)

                    # 决定是否产生偏差
                    if random.random() < dev_rate:
                        # 偏差类型也有权重：minor 最常见，critical 最少
                        weights = [0.5, 0.3, 0.15, 0.05]
                        deviation_type = random.choices(DEVIATION_TYPES, weights=weights)[0]

                        # 偏差时间：在该天内的随机时间
                        dev_hour = random.randint(0, 23)
                        dev_minute = random.randint(0, 59)
                        dev_second = random.randint(0, 59)
                        event_time = current_date.replace(
                            hour=dev_hour, minute=dev_minute, second=dev_second
                        )

                        records.append({
                            "patient_id": patient_id,
                            "path_id": path_id,
                            "node_id": node_id,
                            "department": dept,
                            "doctor_id": doctor_id,
                            "event_time": event_time.strftime("%Y-%m-%d %H:%M:%S"),
                            "deviation_type": deviation_type,
                        })
                        record_id += 1

    return records


def generate_path_nodes():
    """生成路径节点元数据"""
    nodes = []
    node_seq = 1

    for path in PATHS:
        path_id = path["path_id"]
        path_name = path["name"]
        node_count = path["nodes"]

        for i in range(1, node_count + 1):
            node_id = generate_node_id(path_id, i)
            node_name = f"节点{i}"

            # 节点类型（根据位置推断）
            if i == 1:
                node_type = "入院评估"
            elif i == node_count:
                node_type = "出院管理"
            else:
                node_type = "诊疗环节"

            # 预计停留天数
            expected_days = node_count - i + 1

            nodes.append({
                "node_id": node_id,
                "path_id": path_id,
                "path_name": path_name,
                "node_seq": i,
                "node_name": node_name,
                "node_type": node_type,
                "expected_days": expected_days,
            })
            node_seq += 1

    return nodes


def save_to_csv(records: list, filepath: Path, fieldnames: list):
    """保存记录到 CSV 文件"""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    print(f"已生成: {filepath} ({len(records)} 条记录)")


def main():
    """主函数"""
    print("=" * 60)
    print("临床路径逃逸速度预警器 - 样本数据生成")
    print("=" * 60)
    print(f"时间范围: {START_DATE.strftime('%Y-%m-%d')} 至 {END_DATE.strftime('%Y-%m-%d')} ({DAYS} 天)")
    print(f"临床路径: {len(PATHS)} 个")
    print(f"科室: {len(DEPARTMENTS)} 个")
    print(f"医生: {len(DOCTORS)} 名")
    print()

    # 设置随机种子（可选，便于复现）
    random.seed(42)

    # 生成数据
    print("正在生成偏差记录...")
    records = generate_records()
    print(f"生成偏差记录 {len(records)} 条")

    print("正在生成路径节点元数据...")
    path_nodes = generate_path_nodes()
    print(f"生成节点元数据 {len(path_nodes)} 条")

    # 保存
    data_dir = Path("cp-escape-velocity/data")

    deviation_fieldnames = ["patient_id", "path_id", "node_id", "department", "doctor_id", "event_time", "deviation_type"]
    save_to_csv(records, data_dir / "deviation_records.csv", deviation_fieldnames)

    node_fieldnames = ["node_id", "path_id", "path_name", "node_seq", "node_name", "node_type", "expected_days"]
    save_to_csv(path_nodes, data_dir / "path_nodes.csv", node_fieldnames)

    # 统计
    print()
    print("=" * 60)
    print("数据统计")
    print("=" * 60)

    # 按科室统计
    dept_counts = {}
    for r in records:
        dept = r["department"]
        dept_counts[dept] = dept_counts.get(dept, 0) + 1

    print("\n各科室偏差记录数:")
    for dept, count in sorted(dept_counts.items(), key=lambda x: -x[1]):
        print(f"  {dept}: {count}")

    # 按路径统计
    path_counts = {}
    for r in records:
        path = r["path_id"]
        path_counts[path] = path_counts.get(path, 0) + 1

    print("\n各路径偏差记录数:")
    for path, count in sorted(path_counts.items(), key=lambda x: -x[1]):
        path_name = next(p["name"] for p in PATHS if p["path_id"] == path)
        print(f"  {path_name}: {count}")

    # 按月份统计（验证逃逸模式）
    print("\n各月偏差记录数（验证逃逸趋势）:")
    monthly_counts = {}
    for r in records:
        month = r["event_time"][:7]  # YYYY-MM
        monthly_counts[month] = monthly_counts.get(month, 0) + 1

    for month in sorted(monthly_counts.keys()):
        print(f"  {month}: {monthly_counts[month]}")

    # 按偏差类型统计
    type_counts = {}
    for r in records:
        dt = r["deviation_type"]
        type_counts[dt] = type_counts.get(dt, 0) + 1

    print("\n各偏差类型分布:")
    for dt, count in sorted(type_counts.items(), key=lambda x: -x[1]):
        print(f"  {dt}: {count}")

    print()
    print("样本数据生成完成！")


if __name__ == "__main__":
    main()
