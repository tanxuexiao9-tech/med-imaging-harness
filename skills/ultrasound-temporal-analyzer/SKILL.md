---
name: ultrasound-temporal-analyzer
description: 超声切面与动态影像（2D+T）时间序列分析技能，支持均匀概览抽帧、帧间运动/造影峰值检测（motion_peak）与病灶轨迹追踪。
---
# ultrasound-temporal-analyzer

面向超声与动态造影视频，自动区分静态切面低回声结节（重点测算纵横比）与动态峰值强化病变（`motion_peak` 锁定强化峰值帧区间），严禁凭单帧静止图下结论。
