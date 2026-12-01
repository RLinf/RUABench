"""Task diagnostics with scores read from the native TaskResult.

Diagnostic checks explain a state; they never implement a second score policy.
"""


def assess(task_id, task, state, result):
    breakdown = native_score_breakdown(result, task.subtask_weights)
    groups = []

    def add(subtask_id, name, checks, source, kind="当前条件"):
        groups.append(
            dict(
                id=subtask_id,
                name=name,
                **breakdown[subtask_id],
                checks=checks,
                source=source,
                kind=kind,
            )
        )

    if task_id == "L-TITRATE-01":
        g = task.receiver_geometry(state)
        q = task.model.quality()
        add(
            "T1",
            "终局杯口对准并保留样品",
            {
                "原生回合已终止": str(result.status) != "running",
                "出口完整位于杯口内且高度/姿态合规": g["accepts"],
                "样品未倾倒或掉落": g["liquid_retained"] and (not task.receiver_lost),
            },
            "l_titrate_01.py:receiver_geometry/evaluate",
            "原生终止步结算；运行中对准不给分",
        )
        add(
            "T2",
            "杯内实际剂量达标",
            {"实际接收剂量95–105%": q["dose_ok"], "无过量锁存": not q["overdose_latched"]},
            "l_titrate_01.py:BuretteModel.quality",
        )
        add(
            "T3",
            "混匀且输送残余达标",
            {"混匀比例至少95%": q["mixed_ok"], "残余比例不超过1%": q["settled"]},
            "l_titrate_01.py:BuretteModel.quality",
        )
        add(
            "T4",
            "杯稳定释放及阀门关闭释放",
            {"杯稳定且未抓持": g["stable"], "阀门关闭释放且无入口流": task._released_closed(state)},
            "l_titrate_01.py:_released_closed/receiver_geometry",
        )
        add(
            "T5",
            "全部条件保持0.5秒",
            {"整任务原生成功": str(result.status) == "success"},
            "l_titrate_01.py:evaluate",
            "连续计时",
        )
    elif task_id == "L-EXTRACT-01":
        sample = task.sample(state)
        m = task.model
        add(
            "E1",
            "正确倒入分液漏斗",
            {
                "原样品剩余小于1mL": m.volumes["work"] < 1,
                "穿过开口的累计接收量至少79mL": m.received >= 79,
                "倒样洒失不超过1mL": m.pour_spilled_ml <= 1,
            },
            "l_extract_01.py:ExtractionModel.advance",
            "原生过程计分：实际接收/洒失历史；不新增整任务成功条件",
        )
        add(
            "E2",
            "目标物回收比例计分（杂质门限保留）",
            {"目标物回收比例严格大于72%": m.target > 0.72, "杂质小于2mL": m.impurity < 2},
            "l_extract_01.py:ExtractionModel.ready",
        )
        add(
            "E3",
            "原样品清空、关阀且接收杯就位",
            {
                "杯口覆盖出口落点": task.receiver_geometry(state)["accepts"],
                "杯稳定释放": task.receiver_geometry(state)["stable"],
                "原样品剩余小于1mL": m.volumes["work"] < 1,
                "阀开度小于0.002": sample["valve"] < 0.002,
            },
            "l_extract_01.py:ExtractionModel.ready",
        )
        add(
            "E4",
            "全部条件保持0.5秒",
            {"整任务原生成功": str(result.status) == "success"},
            "shared/process.py:evaluate",
            "连续计时",
        )
    elif task_id == "BOOK-EXTRACT-01":
        add(
            "B1",
            "邻书未倾倒或离桌",
            {"邻书保护条件": task.protected(state)},
            "book_extract.py:protected/evaluate",
        )
        add(
            "B2",
            "目标书取出、平放、支撑与释放",
            {"完整delivered判定": task.delivered(state)},
            "book_extract.py:delivered",
        )
        add(
            "B3",
            "邻书直立稳定且释放",
            {"所有邻书upright判定": task.neighbours_upright(state)},
            "book_extract.py:neighbours_upright",
        )
        add(
            "B4",
            "全部条件保持0.5秒",
            {"整任务原生成功": str(result.status) == "success"},
            "book_extract.py:evaluate",
            "连续计时",
        )
    elif task_id == "BASKET-RECOVER-01":
        stable = [
            shot["object_id"]
            for shot in task.sampled["shots"]
            if task.recovered(state, shot["object_id"])
        ]
        for i in range(1, 4):
            add(
                "R" + str(i),
                f"第{i}个合规回收球（不固定球身份）",
                {f"回收数至少{i}": len(stable) >= i},
                "basket_recovery.py:recovered/evaluate",
                "发射/接住/漏接历史＋当前包含/支撑/释放/速度",
            )
        add(
            "R4",
            "篮筐就绪且数量保持0.5秒",
            {
                "篮筐就绪": task.basket_ready(state),
                "整任务原生成功": str(result.status) == "success",
            },
            "basket_recovery.py:basket_ready/evaluate",
            "连续计时",
        )
    elif task_id == "C-EXTRACT-TITRATE":
        m = task.model
        q = task.titration.quality()
        metrics = result.metrics
        add(
            "C1",
            "原样品倒入漏斗",
            {
                "原样品剩余小于1mL": m.volumes["work"] < 1,
                "穿过开口的累计接收量至少79mL": m.received >= 79,
                "倒样洒失不超过1mL": m.pour_spilled_ml <= 1,
            },
            "l_extract_01.py:ExtractionModel.advance",
            "原生过程计分：实际接收/洒失历史；不新增整任务成功条件",
        )
        add(
            "C2",
            "分液收集质量与停流",
            {
                "水相至少28.8mL": task.aqueous_ml / 40 >= 0.72,
                "有机相小于2mL": task.organic_ml < 2,
                "分液流量小于1e-6": m.flow < 1e-06,
            },
            "extraction_titration.py:evaluate",
        )
        add(
            "C3",
            "同杯移至滴定口下并稳放",
            {
                "杯口对准": task._cup_under_burette(state),
                "垫面真实承托": metrics["cup_supported"],
                "杯已释放": metrics["cup_released"],
                "最终杯放置全部条件": metrics["cup_placed"],
            },
            "extraction_titration.py:_cup_under_burette/evaluate",
        )
        add(
            "C4",
            "杯内滴定与混匀质量",
            {
                "剂量95–105%": q["dose_ok"],
                "混匀至少95%": q["mixed_ok"],
                "残余小于 max(0.005mL, 当量×1%)": q["settled"],
            },
            "extraction_titration.py:SampleBurette.quality",
        )
        add(
            "C5",
            "两阀释放与连续收尾",
            {
                "两阀关闭释放": task._valves_released(state),
                "整任务原生成功": str(result.status) == "success",
            },
            "extraction_titration.py:_valves_released/evaluate",
            "连续计时",
        )
    elif task_id == "C-STEAK-SERVICE":
        for key, name in {
            "tray_retrieved": "完整取出载有牛排的托盘",
            "retrieved_and_closed": "先取盘再关好冷柜",
            "poured": "从倾斜托盘滑入锅内",
            "single_side_cooked": "单面煎制熟度达标",
            "served": "用锅铲装盘并释放",
            "native": "原生联合成功",
        }.items():
            add(
                key,
                name,
                {"当前条件": result.metrics[f"current_subtask_{key}"]},
                "steak_service.py:check_subtasks/verify/calculate_score",
                "实时装盘"
                if key == "served"
                else "原生成功结算"
                if key == "native"
                else "回合累计里程碑",
            )
    elif task_id == "C-PICKLE-IRON-OXYGEN":
        for key, name in {
            "retrieve_holder": "从来源抽屉完整取出同一夹具",
            "derust_coil": "同一线圈完成除锈并离开酸液",
            "heat_coil": "准备完成后实际火焰加热",
            "open_jar": "瓶盖实际离座",
            "insert_coil": "同一已准备线圈完整入瓶",
            "sustain_reaction": "合格瓶内转化与持续反应达标",
            "native": "原生联合成功",
        }.items():
            current = result.metrics[f"current_subtask_{key}"]
            add(
                key,
                name,
                {"当前条件": current, "已完成": breakdown[key]["passed"]},
                "pickle_iron_oxygen.py:check_subtasks/verify/calculate_score",
                "原生成功结算" if key == "native" else "回合累计里程碑",
            )
    else:
        for key, item in breakdown.items():
            add(key, key, {"已达成": item["passed"]}, "TaskResult.metrics", "原生子任务")
    return dict(
        groups=groups,
        subtotal_score=sum((g["score"] for g in groups)),
        native_score=result.score,
        native_metrics=dict(result.metrics),
        completion_adjustment=result.metrics["score_completion_adjustment"],
        score_note="分项得分与通过标记来自原生TaskResult；允许未通过但获得部分分，成功补足分单列。",
    )


def native_score_breakdown(result, weights):
    """Read binary or partial scores without evaluating the task again.

    Subtask ids and weights belong to the native task. A failed pass flag can
    legitimately carry partial or even full points (e.g. E2 at exactly 72%).
    """
    rows = {
        key: {
            "weight": weight,
            "passed": bool(result.metrics[f"subtask_{key}"]),
            "score": result.metrics[f"score_{key}"],
        }
        for (key, weight) in weights.items()
    }
    if any(
        (
            type(row["score"]) is not int or not 0 <= row["score"] <= row["weight"]
            for row in rows.values()
        )
    ):
        raise ValueError("native subtask points must be integers within their weights")
    subtotal = sum((row["score"] for row in rows.values()))
    if subtotal + result.metrics["score_completion_adjustment"] != result.score:
        raise ValueError("native subtask points and completion adjustment disagree with total")
    return rows
