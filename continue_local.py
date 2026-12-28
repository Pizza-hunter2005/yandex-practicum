#!/usr/bin/env python3
"""Продолжение Physical AI после Google Colab, в контейнере курса.

Положите файл рядом с experiment_plan.json. У исходного train.py должны
сохраниться FiniteEpisode и параметры reward_key/reward_value.
python3 continue_local.py --task status
python3 continue_local.py --task probe
python3 continue_local.py --task practice1
python3 continue_local.py --task train
python3 continue_local.py --task report
"""
import argparse
import csv
import datetime
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

def read_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))

def write_json(p, obj):
    p = Path(p)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)

def stamp():
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")

def checkpoints(folder):
    pairs = []
    for p in Path(folder).glob("model_*.pt"):
        m = re.fullmatch(r"model_(\d+)\.pt", p.name)
        if m and p.stat().st_size > 1000:
            pairs.append((int(m.group(1)), p))
    return sorted(pairs)

def latest(folder):
    ckpts = checkpoints(folder)
    if not ckpts:
        raise RuntimeError(f"Нет чекпоинтов: {folder}")
    return ckpts[-1][1]

def report_status():
    for run in RUNS:
        folder = LOG / run["name"]
        ckpts = checkpoints(folder)
        idx = ckpts[-1][0] if ckpts else None
        result = folder / "result.json"
        if result.exists():
            r = read_json(result)
            state = f"готово: mean_reward={r['mean_reward']:.3f}, SR={r['SR']}/10"
        elif idx is None:
            state = "не начат"
        elif idx == run["iters"] - 1:
            state = "обучение закончено, требуется проверка"
        else:
            state = f"чекпоинт {idx}, осталось {run['iters']-idx-1} итераций"
        print(f"{run['name']}: {state}")

def prepare_train_script():
    """Создаёт отдельный скрипт; исходный train.py не изменяет."""
    p = CODE / "train.py"
    source = p.read_text(encoding="utf-8")
    if "class FiniteEpisode" not in source or "--reward_key" not in source:
        raise RuntimeError("Нужен именно train.py из папки Colab с исправлением FiniteEpisode.")
    anchor = '    if args.resume:\n        print(f"Загрузка чекпоинта: {args.resume}")\n        runner.load(args.resume, map_location=device)'
    replacement = '''    resumed_from = None
    remaining = args.max_iters
    if args.resume:
        import inspect
        import re
        print(f"Загрузка чекпоинта: {args.resume}")
        runner.load(args.resume, map_location=device)
        resumed_from = int(runner.current_learning_iteration)
        expected = int(os.path.basename(args.resume).split("_")[-1].split(".")[0])
        if resumed_from != expected:
            raise RuntimeError(f"Итерация в checkpoint {resumed_from} не совпадает с именем {expected}")
        next_iter = resumed_from + 1
        remaining = args.max_iters - next_iter
        if remaining <= 0:
            raise RuntimeError("Чекпоинт уже достиг заданного числа итераций.")
        # Актуальный RSL-RL начинает возобновление с current_learning_iteration + 1.
        # Старые версии начинают непосредственно с current_learning_iteration.
        # Проверяем реализацию до обучения, чтобы не повторить итерацию checkpoint.
        learn_source = inspect.getsource(type(runner).learn)
        if re.search(r"self\\.current_learning_iteration\\s*\\+\\s*1", learn_source):
            pass
        elif re.search(r"start_\\w+\\s*=\\s*self\\.current_learning_iteration", learn_source):
            runner.current_learning_iteration = next_iter
        else:
            raise RuntimeError("Неизвестная версия RSL-RL: проверьте семантику resume.")
        print(f"Продолжение с итерации {next_iter}, осталось {remaining} итераций.", flush=True)'''
    if source.count(anchor) != 1:
        raise RuntimeError("Не найден однозначный блок resume; исходник не изменён.")
    source = source.replace(anchor, replacement)
    source = source.replace("num_learning_iterations=args.max_iters,", "num_learning_iterations=remaining,")
    marker = '''    with open(os.path.join(log_dir, "training_time.json"), "w") as f:
        json.dump({"elapsed_seconds": elapsed}, f)'''
    changed = '''    final_iter = int(runner.current_learning_iteration)
    if final_iter != args.max_iters - 1:
        raise RuntimeError(f"Финальная итерация {final_iter}, ожидалась {args.max_iters-1}")
    if not os.path.isfile(os.path.join(log_dir, f"model_{final_iter}.pt")):
        raise RuntimeError("Финальный чекпоинт не найден")
    with open(os.path.join(log_dir, "training_time.json"), "w") as f:
        json.dump({
            "elapsed_seconds": elapsed,
            "elapsed_is_full": resumed_from is None,
            "resumed_from": resumed_from,
            "completed_iterations": args.max_iters,
            "local_remaining_iterations": remaining,
            "platform": "GTX 1650 / Docker (WSL2)",
        }, f, indent=2)'''
    if source.count(marker) != 1:
        raise RuntimeError("Не найден блок сохранения времени; исходник не изменён.")
    source = source.replace(marker, changed)
    compile(source, str(CODE / "train_local.py"), "exec")
    (CODE / "train_local.py").write_text(source, encoding="utf-8")

def run_command(script, args, log_file):
    log_file = Path(log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    if log_file.exists():
        log_file = log_file.with_name(log_file.stem + "_" + stamp() + log_file.suffix)
    command = [sys.executable, "-u", str(CODE / script), *map(str, args)]
    print("Запуск:", script, *args, flush=True)
    with log_file.open("w", encoding="utf-8", buffering=1) as out:
        proc = subprocess.Popen(command, cwd=ROOT, env=os.environ.copy(),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            errors="replace", bufsize=1)
        try:
            for i, line in enumerate(proc.stdout):
                out.write(line)
                if i < 35 or "Learning iteration" in line or "Итого:" in line or "Обучение завершено" in line or "Traceback" in line or "Error" in line or i % 200 == 0:
                    print(line.rstrip(), flush=True)
            if proc.wait():
                raise RuntimeError(f"Ошибка {script}. Полный лог: {log_file}. Чекпоинты сохранены.")
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
    return log_file

def training_args(run, name=None, iters=None):
    args = ["--exp_name", name or run["name"], "--num_envs", BASE_NUM_ENVS,
        "--max_iters", iters if iters is not None else run["iters"],
        "--seed", SEED, "--device", "cuda:0", "--save_interval", 50]
    if run["key"] is not None:
        args += ["--reward_key", run["key"], "--reward_value", run["value"]]
    return args

def probe():
    prepare_train_script()
    name = "_gpu_probe_" + stamp()
    run_command("train_local.py", training_args(RUNS[0],name,2), LOG/name/"probe.log")
    print("Проверка 4096 сред успешно пройдена. Это не учебный эксперимент.")

def reward_curve(folder):
    points = {}
    old_csv = folder / "reward_curve.csv"
    if old_csv.exists():
        try:
            with old_csv.open(encoding="utf-8-sig") as f:
                for r in csv.DictReader(f):
                    points[int(r["iteration"])] = float(r["mean_reward"])
        except (ValueError, KeyError) as e:
            print("Не удалось прочитать старый CSV:", e)
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    event_files = sorted(folder.rglob("events.out.tfevents.*"),
                         key=lambda x:x.name)
    for filename in event_files:
        try:
            ea = EventAccumulator(str(filename),size_guidance={"scalars":0})
            ea.Reload()
            tags = ea.Tags()["scalars"]
            tag = next((x for x in tags if x.lower()=="train/mean_reward"),None)
            if tag is None:
                tag = next((x for x in tags if x.lower().endswith("/mean_reward")),None)
            if tag:
                for item in ea.Scalars(tag):
                    points[item.step] = item.value
        except Exception as e:
            print(f"Не удалось прочитать {filename.name}: {e}")
    # Резервный метод для старых/повреждённых TensorBoard-файлов: фактический stdout.
    for path in sorted(folder.glob("*train*.log")):
        iteration = None
        with path.open(encoding="utf-8",errors="replace") as f:
            for line in f:
                line=re.sub(r"\x1b\[[0-9;]*m","",line)
                m=re.search(r"Learning iteration\s+(\d+)",line,re.I)
                if m:
                    iteration=int(m.group(1))
                m=re.search(r"^\s*Mean reward:\s*([-+]?[0-9]+(?:\.[0-9]+)?)",line,re.I)
                if m and iteration is not None:
                    points.setdefault(iteration,float(m.group(1)))
    return sorted((k,v) for k,v in points.items() if math.isfinite(v))

def save_curve(folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    curve=reward_curve(folder)
    if not curve:
        raise RuntimeError(f"Нет измеренной mean_reward: {folder}")
    with (folder/"reward_curve.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["iteration","mean_reward"]); w.writerows(curve)
    fig,ax=plt.subplots(figsize=(8,4))
    ax.plot(*zip(*curve),lw=1.5)
    suffix = " (частичная кривая)" if curve[0][0]>1 else ""
    ax.set(title=folder.name+suffix,xlabel="Итерация",ylabel="mean_reward")
    ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(folder/"reward_curve.png",dpi=150); plt.close(fig)
    return curve

def evaluate(checkpoint, output, episodes=10, record=False, **kwargs):
    output=Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    mp4=output.with_suffix(".mp4")
    if output.exists() and (not record or (mp4.exists() and mp4.stat().st_size>1000)):
        ev=read_json(output)
        if ev.get("n")==episodes and Path(ev.get("checkpoint","")).name==Path(checkpoint).name and all(ev.get(k, 0) == v for k,v in kwargs.items()):
            return ev
    args=["--checkpoint",str(checkpoint),"--device","cuda:0","--episodes",episodes,
          "--seed",42,"--metrics_json",str(output)]
    for k,v in kwargs.items():
        args.extend(["--"+k,v])
    args += ["--record",str(mp4)] if record else ["--metrics_only"]
    run_command("inference.py",args,output.with_suffix(".log"))
    ev=read_json(output)
    if ev.get("n") != episodes:
        raise RuntimeError("Неверное число эпизодов инференса")
    return ev

def train_one(run):
    folder=LOG/run["name"]
    folder.mkdir(parents=True, exist_ok=True)
    result_path=folder/"result.json"
    if result_path.exists():
        result=read_json(result_path)
        if result.get("num_envs") != BASE_NUM_ENVS or result.get("max_iters") != run["iters"]:
            raise RuntimeError("Настройки сохранённого эксперимента не совпадают с планом.")
        print("Пропускаем завершённый эксперимент:", run["name"])
        return result
    ckpts=checkpoints(folder)
    final_idx=run["iters"]-1
    if ckpts and ckpts[-1][0]>final_idx:
        raise RuntimeError("Найден checkpoint с индексом выше плана; проверьте файлы.")
    marker=folder/"training_time.json"
    if not ckpts or ckpts[-1][0]<final_idx:
        args=training_args(run)
        if ckpts:
            idx,path=ckpts[-1]
            args += ["--resume",str(path)]
            print(f"Продолжаем {run['name']} с {path.name}; осталось {final_idx-idx} итераций")
            # Сохраняем исходную конфигурацию отдельно перед перезаписью.
            for filename in ("config.json","settings.json","training_time.json"):
                old=folder/filename
                backup=folder/(filename+".before_local_"+stamp())
                if old.exists(): shutil.copy2(old, backup)
        run_command("train_local.py",args,folder/("local_train_"+stamp()+".log"))
    ckpts=checkpoints(folder)
    if not ckpts or ckpts[-1][0]!=final_idx:
        raise RuntimeError(f"Нет финального чекпоинта model_{final_idx}.pt")
    checkpoint=latest(folder)
    curve=save_curve(folder)
    if curve[-1][0]!=final_idx:
        print(f"Внимание: последнее записанное значение награды на итерации {curve[-1][0]}, финальная итерация {final_idx}.")
    ev=evaluate(checkpoint,folder/"evaluation.json",record=True)
    timing=read_json(marker) if marker.exists() else {}
    result=dict(name=run["name"],change=run["change"],num_envs=BASE_NUM_ENVS,
        max_iters=run["iters"],mean_reward=curve[-1][1],final_step=curve[-1][0],
        SR=ev["successes"],grasps=ev["grasps"],elapsed_seconds=timing.get("elapsed_seconds"),
        elapsed_is_full=timing.get("elapsed_is_full",bool(timing)),
        checkpoint=checkpoint.name, curve_start=curve[0][0],
        backend="GTX 1650 / Docker",
        observation=f"Подъём куба в {ev['grasps']}/10, конечное расстояние < 0.05 м в {ev['successes']}/10; визуальную оценку см. видео.")
    if timing.get("resumed_from") is not None:
        result["resumed_from"]=timing["resumed_from"]
    write_json(result_path,result)
    print(result,flush=True)
    return result

def practice1():
    first=LOG/'my_first_run'
    first.mkdir(exist_ok=True)
    for path in (LOG/'baseline').iterdir():
        if path.is_file() and (path.suffix=='.pt' or path.name in ('config.json','settings.json')):
            dest=first/path.name
            if not dest.exists() or dest.stat().st_size!=path.stat().st_size:
                shutil.copy2(path,dest)
    final=latest(first)
    for k,name in [(50,'video_iter50'),(500,'video_iter500'),(1000,'video')]:
        ckpt=first/f'model_{k}.pt'
        if ckpt.exists(): evaluate(ckpt,first/(name+'.json'),episodes=3,record=True)
        else: print(f"Внимание: отсутствует {ckpt}")
    # Пять эпизодов записываются дополнительно к интерактивному заданию.
    evaluate(final,first/'five_episodes.json',episodes=5,record=True)
    base=evaluate(final,first/'exp1_indomain.json',record=True)
    target=base["grasps"]/2
    trials=[dict(name='in-domain',params={},grasps=base['grasps'],successes=base['successes'])]
    groups=[
        ('cube',[dict(cube_x=x,cube_y=y) for x,y in [(0.15,0.10),(0.20,0.125),(0.25,0.15),(0.275,0.175),(0.30,0.20),(0.30,0.25),(0.30,0.30),(-0.15,0.10),(-0.25,0.15),(-0.30,0.25)]] ,'exp2_far'),
        ('noise',[dict(obs_noise=x) for x in [0.02,0.05,0.075,0.10,0.15,0.20,0.30,0.40]],'exp3_noise')]
    for label,values,filename in groups:
        candidates=[]
        for i,params in enumerate(values,1):
            ev=evaluate(final,first/f'{label}_trial_{i:02}.json',**params)
            row=dict(name=f'{label} attempt {i}',params=params,grasps=ev['grasps'],successes=ev['successes'])
            trials.append(row); candidates.append(row)
            if base['grasps']>0 and abs(ev['grasps']-target)<=1: break
        best=min(candidates,key=lambda r:abs(r['grasps']-target))
        ev=evaluate(final,first/(filename+'.json'),record=True,**best['params'])
        trials.append(dict(name=label+' FINAL',params=best['params'],grasps=ev['grasps'],successes=ev['successes'],
                           near_half=base['grasps']>0 and abs(ev['grasps']-target)<=1))
        (first/'robustness.json').write_text(json.dumps(trials,ensure_ascii=False,indent=2),encoding='utf-8')
    if (first/'exp2_far.mp4').exists(): shutil.copy2(first/'exp2_far.mp4',first/'exp2_cube.mp4')
    with (first/'robustness.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['Эксперимент','Параметры','Захватов из 10','Успехов из 10'])
        for row in trials: w.writerow([row['name'],json.dumps(row['params']),row['grasps'],row['successes']])
    print(trials,flush=True)

def duration(r):
    value=r.get("elapsed_seconds")
    if value is None:
        return "н/д"
    if r.get("elapsed_is_full", True):
        return f"{value/60:.2f}"
    return f"{value/60:.2f} (только сохранённый локальный сегмент; полное время н/д)"

def make_report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    report=ROOT/"report"; report.mkdir(exist_ok=True)
    rows=[read_json(LOG/r["name"]/"result.json") for r in RUNS if (LOG/r["name"]/"result.json").exists()]
    if not rows or rows[0]["name"]!="baseline":
        raise RuntimeError("Не найден результат baseline")
    b=rows[0]
    for r in rows:
        r["delta_reward"]=r["mean_reward"]-b["mean_reward"]
        r["delta_SR"]=r["SR"]-b["SR"]
        r["duration_note"]=duration(r)
    fields=["name","change","num_envs","max_iters","mean_reward","SR","delta_reward","delta_SR","elapsed_seconds","duration_note","grasps","checkpoint","observation"]
    with (report/"results.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(rows)
    fig,ax=plt.subplots(figsize=(10,5))
    for r in rows:
        curve=reward_curve(LOG/r["name"])
        if curve:
            label=r["name"] + (" (частичная)" if curve[0][0]>1 else "")
            ax.plot(*zip(*curve),label=label)
    ax.set(xlabel="Итерация",ylabel="mean_reward",title="Кривые обучения")
    ax.grid(alpha=.25);ax.legend();fig.tight_layout()
    fig.savefig(report/"comparison_reward.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4))
    ax.bar([r["name"] for r in rows],[r["SR"] for r in rows])
    ax.set(ylim=(0,10),ylabel="Успешных эпизодов из 10")
    ax.tick_params(axis="x",rotation=20);fig.tight_layout()
    fig.savefig(report/"comparison_sr.png",dpi=160);plt.close(fig)
    lines=["# Physical AI — PandaPickCube","",
       "Источник кода курса: https://github.com/novikov-denis/ap-physicalai-1.",
       "Baseline выполнен в Colab на T4; продолжение — локально на GTX 1650 через Docker/WSL2. Время на разных GPU напрямую не сопоставимо; при возобновлении также сбрасывается состояние симулятора.",
       f"Общие настройки: NUM_ENVS={BASE_NUM_ENVS}, MAX_ITERS={PLAN['base_iters']}, seed={SEED}. Инференс: 10 эпизодов, seed=42, порог доставки 0,05 м.",
       "При численных сбоях среды во всех обучениях использован одинаковый FiniteEpisode: аварийный эпизод заканчивается с нулевой наградой.",
       "", "## Поиск параметров","",
       "| Параметр | Где расположен | Роль |","|---|---|---|",
       f"| num_envs | train.py | число параллельных сред ({BASE_NUM_ENVS}) |",
       f"| max_iters | train.py | число итераций ({PLAN['base_iters']}) |",
       f"| learning_rate | cfg_dict['algorithm']['learning_rate'] | шаг PPO ({read_json(LOG/'baseline'/'settings.json')['learning_rate']}) |",
       "| gripper_box | env_cfg.reward_config.scales.gripper_box | вес подхода к кубу (4.0) |",
       "", "## Практика 2 — результаты","",
       "| Эксперимент | Изменение | mean_reward | SR | Δ reward | Δ SR | Время, мин | Поведение по метрикам |",
       "|---|---|---:|---:|---:|---:|---|---|"]
    for r in rows:
        lines.append(f"| {r['name']} | {r['change']} | {r['mean_reward']:.3f} | {r['SR']}/10 | {r['delta_reward']:+.3f} | {r['delta_SR']:+d}/10 | {duration(r)} | {r['observation']} |")
    for r in rows:
        if r.get("curve_start",0)>1:
            lines.append(f"\n**Примечание:** {r['name']}: отсутствуют события до итерации {r['curve_start']}; значения не восстанавливались искусственно.")
        if r.get("final_step",r["max_iters"]-1)!=r["max_iters"]-1:
            lines.append(f"\n**Примечание:** {r['name']}: mean_reward — последнее записанное значение на итерации {r['final_step']}, не значение последней итерации.")
    lines+=["","![Кривые](comparison_reward.png)","","![SR](comparison_sr.png)","","## Сравнение"]
    missing=[r["name"] for r in RUNS if r["name"] not in [x["name"] for x in rows]]
    if missing:
        lines.append("Ещё нет результатов: "+", ".join(missing)+".")
    for r in rows[1:]:
        lines.append(f"- {r['name']}: Δ mean_reward {r['delta_reward']:+.3f}; Δ SR {r['delta_SR']:+d}/10; время {duration(r)} мин.")
    if len(rows)>1:
        strongest=max(rows[1:],key=lambda r:abs(r["delta_SR"]))
        lines+= [f"По SR максимальное измеренное отклонение: {strongest['name']} ({strongest['delta_SR']:+d}/10).",
            "Mean_reward при изменении весов отражает разные функции награды; SR оценивает одну и ту же задачу. Изменение масштаба влияет на количество опыта, box_target — на приоритет доставки, robot_target_qpos — на регуляризацию. Одна реализация не позволяет отделить влияние случайности."]
    lines+=["","## Предварительная гипотеза"]+[f"- {k}: {v}" for k,v in PLAN["hypothesis"].items()]
    custom=next((r for r in rows if r["name"]=="gripper_box_zero"),None)
    if custom:
        lines+= [f"Результат: mean_reward={custom['mean_reward']:.3f}, SR={custom['SR']}/10.",
            f"Гипотеза по mean_reward {'подтвердилась' if custom['delta_reward']<0 else 'не подтвердилась'}; по SR {'подтвердилась' if custom['delta_SR']<=-1 else 'не подтвердилась'}.",
            "Обнуление gripper_box устраняет прямое вознаграждение за подход. Оставшиеся компоненты могли сохранить стимул решения задачи; механизм необходимо уточнять по фактическому видео."]
    file=LOG/"my_first_run"/"robustness.json"
    if file.exists():
        lines+=["","## Практика 1 — робастность","","| Запуск | Параметры | Захватов из 10 |","|---|---|---:|"]
        for r in read_json(file):
            lines.append(f"| {r['name']} | {json.dumps(r['params'])} | {r['grasps']}/10 |")
        lines+=["","Подробные наблюдения, выводы о границе робастности и рефлексия дополняются после просмотра видео."]
    lines+=["","Сами видео и чекпоинты находятся в logs/. Скриншот VNC и ручное управление добавляются отдельно.",""]
    (report/"README.md").write_text("\n".join(lines),encoding="utf-8")
    archive=ROOT/"physical_ai_submission.zip"
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for folder in (CODE,report):
            for p in folder.rglob("*"):
                if p.is_file() and p.suffix not in (".pyc",".pt"):
                    z.write(p,p.relative_to(ROOT))
        z.write(ROOT/"experiment_plan.json","experiment_plan.json")
        z.write(Path(__file__),"continue_local.py")
        for run in [r["name"] for r in RUNS]+["my_first_run"]:
            for p in (LOG/run).glob("*"):
                if p.is_file() and p.suffix in (".json",".csv",".png",".log"):
                    z.write(p,p.relative_to(ROOT))
    print("Отчёт:",report/"README.md")
    print("Архив:",archive)

def main():
    global ROOT,CODE,LOG,PLAN,RUNS,BASE_NUM_ENVS,SEED
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path(__file__).resolve().parent)
    ap.add_argument("--task",choices=["status","probe","practice1","train","report","all"],default="status")
    ap.add_argument("--experiment",default=None)
    args=ap.parse_args()
    ROOT=args.root.resolve()
    CODE=ROOT/"code";LOG=ROOT/"logs"
    PLAN=read_json(ROOT/"experiment_plan.json");RUNS=PLAN["runs"]
    BASE_NUM_ENVS=int(PLAN["base_num_envs"]);SEED=int(PLAN["seed"])
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE","false")
    os.environ.setdefault("MUJOCO_GL","glx")
    os.environ["PYTHONUNBUFFERED"]="1"
    if args.task=="status":
        report_status();return
    if args.task=="probe":
        probe();return
    if args.task in ("practice1","all"):
        practice1()
    if args.task in ("train","all"):
        prepare_train_script()
        selected=[r for r in RUNS if args.experiment is None or r["name"]==args.experiment]
        if not selected:
            raise RuntimeError("Неизвестное имя эксперимента")
        for r in selected:
            train_one(r)
    if args.task in ("report","all"):
        make_report()

if __name__=="__main__":
    main()
