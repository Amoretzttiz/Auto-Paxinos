---
name: paxinos-atlas
description: 使用本地 Paxinos & Franklin 第 5 版纯矢量小鼠脑图谱 PDF 与 paxinos-atlas CLI，精确查询核团 Bregma 范围、测量 AP/ML/DV 坐标（颅顶 Bregma 与脑表面 Dura 双基准）、校验文献或实验方案立体定位坐标落点并输出毫米网格标注图，同时强制执行上矢状窦中线防撞与立体定位方法学防坑核查。凡涉及小鼠脑立体定位注射（ICH 纹状体、侧脑室 i.c.v.、海马、皮层、AAV/腺病毒/单抗/药物注射）坐标规划或文献坐标核对时激活。
---

# Paxinos 小鼠脑立体定位图谱（第 5 版）实测工作流

> **核心铁律**：严禁凭记忆估算小鼠脑区坐标！凡涉及小鼠立体定位坐标规划、核团定位或论文坐标核对，必须调用本地 `/home/shiery/.local/bin/paxinos-atlas` 从 **Paxinos & Franklin *The Mouse Brain in Stereotaxic Coordinates*（Compact 5th Edition, 2019）** 纯矢量示意图 PDF 实测计算，并读回标注图亲眼核验。

## 一、常用命令（支持 `--json` 输出）

工具入口：`/home/shiery/.local/bin/paxinos-atlas`（底层自动优先读取轻量 100 页纯矢量示意图 PDF，也可通过 `--pdf` 传入完整 249 页 PDF，自动跳过染色照片页）。

1. **查某核团在全书哪些切面出现（`find`）**
   ```bash
   paxinos-atlas find LV
   paxinos-atlas find CPu
   paxinos-atlas find CA1 --fuzzy
   ```
2. **测某核团精确范围、质心与双基准深度（`measure`）**
   - 自动区分白色脑实质核团（如 `CPu`、`CA1`、`BLA`、`AD`）与青色填充脑室腔（如 `LV`、`D3V`、`3V`、`4V`）：
   ```bash
   paxinos-atlas measure CPu --bregma 0.50 --out /tmp/paxinos_out --json
   paxinos-atlas measure LV --bregma -0.47 --out /tmp/paxinos_out --json
   ```
3. **核对/可视化任意 `(AP, ML, DV)` 坐标落点与对比（`check`）**
   - 自动匹配最近冠状切面、计算 `DV_bregma`（前囟颅顶零点）与 `depth_below_brain_surface`（硬脑膜/脑表面零点）、判定是否命中脑室腔，并在 **`|ML| < 0.35 mm` 时自动发出上矢状窦出血风险预警**：
   ```bash
   # 核对单点（左侧脑室）
   paxinos-atlas check --ap -0.40 --ml 1.00 --dv -2.50 --side left --out /tmp/icv_check.png --json

   # 同切面多点对照（如核对论文印刷坐标 vs 解剖校正坐标）
   paxinos-atlas check --ap -0.90 --ml 0.15 --dv -2.40 --side right \
     --label "Printed (0.15)" \
     --compare "1.50,-2.40,Corrected (1.50)" \
     --out /tmp/ehj_compare.png --json
   ```
4. **列出切面索引（`index`）**
   ```bash
   paxinos-atlas index --bregma-min -1.5 --bregma-max 1.0
   ```

## 二、神经解剖与立体定位方法学核查要点（交付坐标必检）

1. **先明确物种、品系、周龄与体重**：Paxinos & Franklin 第 5 版基准为成年 **C57BL/6J 雄鼠（~26–30 g，Bregma–Lambda 间距约 4.2 mm）**；幼龄/低体重小鼠（如 6–8 周、20–22 g）或 BALB/c 等品系需按实际 Bregma–Lambda 比例微调并做预实验校验。
2. **严格区分两套 DV 零点**：
   - **`DV_bregma`（颅骨前囟表面零点）**：图谱右缘红字标尺（`paxinos-atlas` 默认 `--dv-ref bregma`），受颅骨厚度（约 0.3–0.5 mm）和 Bregma–Lambda 调平影响；
   - **`DV_dura`（局部硬脑膜/脑表面零点）**：输出中的 `depth_below_brain_surface_mm`（`--dv-ref dura`），实操中更不易受颅骨厚薄偏差影响。汇报坐标时必须**明确标出零点定义**。
3. **颅骨调平与中线安全红线**：
   - 必须保证 Bregma 与 Lambda 水平高度差 `< 0.05–0.10 mm` 且左右对称（如 `ML ±2.0 mm` 处高度差 `< 0.05 mm`）；
   - 凡 `|ML| < 0.35 mm` 逼近正中矢状缝与**上矢状窦（Superior Sagittal Sinus）**，钻孔极易大出血；若论文出现类似异常值（如 `ML 0.15 mm` 靶向侧脑室），必须用 `check` 出图核验是否系单位换算/小数点笔误（如 `0.15 cm = 1.5 mm`），若靶点确实位于中线结构（如 `D3V`、`PVT`），须改用**斜角进针（angled approach，如 10°–20°）**避开上矢状窦。
4. **实操验证与图件交付规范**：
   - 病毒/药物注射配合微量泵慢速推注（如 `0.1–0.5 μL/min`）并留针 `5–10 min` 防沿针道反流；
   - 新靶点正式造模前须用染料（如 Evans Blue / Fast Green）或荧光示踪做 2–3 只预实验切片验证；
   - 每次通过本工具生成标注 PNG 后，**必须用读图工具亲眼查看实图**确认落点与标尺无异常，再向用户汇报；
   - **版权红线**：原版 Paxinos 图谱 PDF 仅限本机与个人私有网盘保存，严禁提交到任何 Git 仓库或公开发布。
