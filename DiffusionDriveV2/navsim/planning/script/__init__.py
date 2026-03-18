import sys
import os

# 添加 navsim 文件夹到 sys.path
navsim_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../"))
if navsim_path not in sys.path:
    sys.path.insert(0, navsim_path)