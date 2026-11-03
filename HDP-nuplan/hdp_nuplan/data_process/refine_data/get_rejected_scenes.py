import json

with open("/root/planner/HDP-nuplan/hdp_nuplan/data_process/refine_data/rejected_scenes_2.json", "r", encoding="utf-8") as fp:
    data = json.load(fp)

files = [item["file"] for item in data]

# 保存为 JSON 文件（每行一个文件名的列表）
with open("/root/planner/HDP-nuplan/hdp_nuplan/data_process/refine_data/refine_rejected_scenes_2.json", "w", encoding="utf-8") as fp:
    json.dump(files, fp, ensure_ascii=False, indent=2)

print(f"共提取 {len(files)} 个文件名，已写入 refine_rejected_scenes_2.json")