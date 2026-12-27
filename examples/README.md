# Example tasks

Two complete tasks of [DexRetargetBench](https://github.com/DexRetargetBench/h2r-bench). They are ready to train on, see the [quick start](../README.md#quick-start), and need no dataset and no MANO model.

| Task | Motion | Length | Videos |
| --- | --- | ---: | --- |
| `dexterhand_cuboid` | The left hand keeps flipping a cuboid. One of the fastest tasks to train | 20 s | [Human](https://lean-retarget.github.io/assets/media/cases/dexterhand-01.human.mp4), [trained controller](https://lean-retarget.github.io/assets/media/cases/dexterhand-01.robot.mp4) |
| `oakink2_test_tubes` | Two hands swap two test tubes. A relatively hard task | 7.7 s | [Human](https://lean-retarget.github.io/assets/media/cases/oakink2-02.human.mp4), [trained controller](https://lean-retarget.github.io/assets/media/cases/oakink2-02.robot.mp4) |

They are the cases `dexterhand/Cuboid_00_16200` and `oakink2/scene_03__A004++seq__30dbe27df1594aeb88dc__2023-04-26-19-57-17__st07` of set 1 (suite v0.4) with free-floating Sharpa Wave hands. The task IDs are the same, so you can compare the scores with the [leaderboard](https://dexretargetbench.github.io/). [Tasks and inputs](../docs/inputs.md) describes the content of a task.

Do not edit the files: they are checked by their hashes.

## Sources and licenses

These files are not covered by the MIT license of LeanRetarget. A `demo/` directory includes the parts of `scene.xml` and `compiled.json` made from it.

| Files | Source | License |
| --- | --- | --- |
| `dexterhand_cuboid/demo/` | DexterHand, the data of [DexterCap](https://pku-mocca.github.io/Dextercap-Page/), from the [official release](https://huggingface.co/datasets/pku-mocca/DexterHand) at revision `b396b13` | [Apache-2.0](../LICENSES/Apache-2.0.txt) |
| `oakink2_test_tubes/demo/` | [OakInk2](https://oakink.net/v2) by Zhan et al. (CVPR 2024), from the [official release](https://huggingface.co/datasets/kelvin34501/OakInk-v2) at revision `2170561` | [CC BY-SA 4.0](../LICENSES/CC-BY-SA-4.0.txt) |
| `*/robot/` | [Sharpa Wave](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml) at `6eea427`, copyright 2025 Sharpa Group ([notice](../LICENSES/sharpa-NOTICE.txt)) | [Apache-2.0](../LICENSES/Apache-2.0.txt) |

h2r-bench changed them as follows:

- **Demonstrations**: frames 16200 to 17400 of the session `Cuboid_00`, and frames 6432 to 7353 of the OakInk2 sequence, both resampled to 30 Hz. The hand surfaces were computed from the hand poses. The collision shapes and masses of the objects and the appearance of the tubes were added.
- **Robot**: the meshes are unchanged. The model has free-floating wrists and gravity compensation, and the contact settings of the left finger pads were corrected.
