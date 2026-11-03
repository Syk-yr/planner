from hdp_nuplan.utils.dataset import DiffusionPlannerData
import traceback
agent_num=32
train_set='/root/autodl-tmp/preprocess2'
train_set_list='/root/planner/HDP-nuplan/preprocess3.json'
predicted_neighbor_num=10
future_len=80
use_refine=False

dataset = DiffusionPlannerData(
        train_set, train_set_list,
        agent_num, predicted_neighbor_num, future_len,
        use_refine=use_refine,
    )


print("dataset size:", len(dataset))


for i in range(len(dataset)):
    try:
        _ = dataset[i]

    except Exception as e:
        print("="*50)
        print("BAD INDEX:", i)

        # 打印对应文件
        print("ERROR:", e)

        traceback.print_exc()
        break

    if i % 10000 == 0:
        print("checked:", i)
