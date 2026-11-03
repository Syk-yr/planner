import os
import json

def get_filenames(folder_path, recursive=False, full_path=False):
    """
    获取文件夹下的所有文件名

    :param folder_path: 要遍历的文件夹路径
    :param recursive: 是否递归子文件夹，默认为False
    :param full_path: 是否返回完整路径，默认为False（只返回文件名）
    :return: 文件名列表
    """
    filenames = []
    if recursive:
        # 递归遍历所有子文件夹
        for root, dirs, files in os.walk(folder_path):
            for file in files:
                if full_path:
                    filenames.append(os.path.join(root, file))
                else:
                    # 只保留相对于folder_path的路径，或者只保留文件名
                    # 这里选择保留相对路径，更清晰
                    rel_path = os.path.relpath(os.path.join(root, file), folder_path)
                    filenames.append(rel_path)
    else:
        # 仅当前文件夹
        for entry in os.listdir(folder_path):
            full_entry = os.path.join(folder_path, entry)
            if os.path.isfile(full_entry):
                if full_path:
                    filenames.append(full_entry)
                else:
                    filenames.append(entry)
    return filenames

def save_to_json(data, output_file):
    """
    将数据保存为JSON文件
    """
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


import json
import random

def merge_and_shuffle(input_files, output_file):
    """
    合并多个 JSON 文件中的数组，随机打乱顺序后保存到输出文件。

    :param input_files: 包含输入文件路径的列表
    :param output_file: 输出文件路径
    """
    combined = []

    for file in input_files:
        with open(file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            if not isinstance(data, list):
                raise ValueError(f"文件 {file} 的内容不是 JSON 数组")
            combined.extend(data)

    random.shuffle(combined)

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(combined, f, ensure_ascii=False, indent=2)

    print(f"成功合并 {len(combined)} 条记录到 {output_file}")

import json
import random
import sys
from pathlib import Path

def shuffle_json_list(input_path: str, output_path: str = None) -> None:
    """
    读取 JSON 文件中的列表，打乱顺序，再写入文件。

    Args:
        input_path: 输入的 JSON 文件路径
        output_path: 输出的 JSON 文件路径（若为 None，则自动在原文件名后加 '_shuffled'）
    """
    input_file = Path(input_path)

    if not input_file.is_file():
        raise FileNotFoundError(f"输入文件不存在: {input_path}")

    # 读取 JSON 数据
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 检查是否为列表
    if not isinstance(data, list):
        raise ValueError("JSON 文件内容不是一个列表")

    # 打乱顺序
    random.shuffle(data)
    # data=data[:100000]

    # 确定输出路径
    if output_path is None:
        output_path = input_file.stem + "_shuffled.json"
    else:
        output_path = Path(output_path)

    # 写入文件（保留缩进，方便阅读）
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"打乱后的列表已保存到: {output_path}")
    print(f"原列表长度: {len(data)}")


if __name__ == "__main__":
    # 请根据实际情况修改文件路径
    # input_files = ["/home/syk/workspace/Planner/dataset/nuplan/preprocess_boston.json", \
    #     "/home/syk/workspace/Planner/dataset/nuplan/preprocess_pittsburgh.json", \
    #         "/home/syk/workspace/Planner/dataset/nuplan/preprocess_singapore.json", \
    #             "/home/syk/workspace/Planner/dataset/nuplan/preprocess_vegas.json"]
    # output_file = "/home/syk/workspace/Planner/dataset/nuplan/preprocess.json"

    # merge_and_shuffle(input_files, output_file)


    # 使用示例
    folder = '/root/autodl-tmp/preprocess2'  # 例如：./myfolder 或 /home/user/docs
    output = "/root/planner/HDP-nuplan/preprocess2.json"  # 输出的JSON文件名
    # 获取文件名
    files = get_filenames(folder, recursive=True, full_path=False)

    # 分类：npz 与 非 npz
    npz_files = []
    non_npz_files = []
    for f in files:
        if f.endswith('.npz'):
            npz_files.append(f)
        else:
            non_npz_files.append(f)

    # 终端输出非 npz 文件
    if non_npz_files:
        print(f"发现 {len(non_npz_files)} 个非 npz 文件：")
        for f in non_npz_files:
            print(f"  [非npz] {f}")
    else:
        print("未发现非 npz 文件。")

    # 只把 npz 文件写入 JSON
    save_to_json(npz_files, output)
    shuffle_json_list(output, output)
    print(f"已提取 {len(npz_files)} 个 npz 文件名，保存至 {output}")