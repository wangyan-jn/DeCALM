# DeCALM

**Accepted at ICLR 2027** · [Empowering World Models with Deconfounded Dynamics via Multi-Level Causal Alignment](https://openreview.net/forum?id=iDaJ5AwN6z)  
Yan Wang, Lei Meng, Fangzheng Yuan, Xinjie Wang, Zijun Wang, Zhuang Qi, Xiangxu Meng

## Checkpoint results

| Task | Seed 42 | Seed 123 | Seed 3407 | Success | Checkpoint |
| --- | ---: | ---: | ---: | ---: | --- |
| OGBench Cube | 43/50 | 48/50 | 42/50 | **88.67%** | [cube.pt](https://github.com/wangyan-jn/DeCALM/releases/download/v1.0/cube.pt) |
| Meta-World Drawer Open | 35/64 | 31/64 | 34/64 | **52.08%** | [drawer.pt](https://github.com/wangyan-jn/DeCALM/releases/download/v1.0/drawer.pt) |
| Meta-World Faucet Open | 45/64 | 52/64 | 35/64 | **68.75%** | [faucet_no_bd.pt](https://github.com/wangyan-jn/DeCALM/releases/download/v1.0/faucet_no_bd.pt) |

## Run

Use Linux, an NVIDIA GPU with EGL and Python 3.10. Download the checkpoint from the table above and place it in `checkpoints/`. The evaluation pairs are included. Use a separate environment for each task.

```bash
task=cube  # cube, drawer or faucet
python3.10 -m venv .venv-$task
source .venv-$task/bin/activate
python -m pip install -r evaluation/$task.txt -c versions/$task.txt
python reproduce.py --dataset "$task" --output "runs-$task"
```

<details>
<summary>Code and licenses</summary>

DeCALM builds on [Causal-JEPA](https://github.com/galilai-group/cjepa). The checkpoints include [C-JEPA](https://huggingface.co/HazelNam/CJEPA) and [DINOv2 Small](https://huggingface.co/facebook/dinov2-small) weights ([Apache 2.0](evaluation/model/LICENSE.apache-2.0)). The implementation uses [VideoSAUR](evaluation/model/LICENSE.videosaur), [stable-worldmodel](evaluation/model/LICENSE.stable-worldmodel), [OGBench](evaluation/runtime/envs/ogbench/LICENSE) and [Meta-World](evaluation/environments/metaworld_v2/LICENSE). Faucet Open includes task code and assets from [Meta-World v2](https://github.com/Farama-Foundation/Metaworld/tree/83ac03ca3207c0060112bfc101393ca794ebf1bd).

</details>

## Datasets

We added visual disturbances to three manipulation tasks. Each row shows five observations from one episode, ordered from left to right.

### [OGBench Cube](https://seohong.me/projects/ogbench/)

We varied the floor color, camera angle and lighting across episodes, keeping them fixed within each episode.

![Two Cube episodes with different floor colors, viewpoints and lighting](figures/cube.png)

### [Meta-World Drawer Open](https://metaworld.farama.org/benchmark/task_descriptions/#open-drawer)

We varied surface colors across episodes and changed the camera pose and lighting as the robot opened the drawer.

![Two Drawer Open episodes under changing viewpoints and lighting](figures/drawer.png)

### [Meta-World Faucet Open](https://metaworld.farama.org/benchmark/task_descriptions/#turn-on-faucet)

We added moving background textures, camera motion and changes in lighting as the robot turned the faucet.

![Two Faucet Open episodes with moving backgrounds, camera motion and lighting changes](figures/faucet.png)
