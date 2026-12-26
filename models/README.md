# Research inference weights / Веса для инференса

[Download models / Скачать модели](https://github.com/timspam556-debug/Echo-Assistant/releases/tag/model-weights-v1)

| Model | Asset | Input | Recorded validation Dice* |
| --- | --- | --- | ---: |
| U-Net | `echo-unet-inference.pt` | single frame | 0.835812 |
| ConvLSTM | `echo-convlstm-inference.pt` | 5 causal frames, stride 4 | 0.858063 |
| 3D U-Net | `echo-unet3d-inference.pt` | 5 causal frames, stride 4 | 0.856162 |

Download the desired `.pt` file into this directory, verify its SHA-256 using `SHA256SUMS.txt` from the release, then select it in the application's model picker. The manifest contains the exact source-code revision and checkpoint metadata. These inference-only files contain model tensors and whitelisted configuration only: no medical recordings, masks, training selection, optimizer state or training samples. The repackaged copies were checked against the original checkpoints on synthetic inputs. They cannot resume the exact original training run; the weights can initialize a new training session.

*Recorded historical validation Dice is not an independent clinical metric and training/selection protocols differ. These older checkpoints do not explicitly declare channel semantics, so the app labels them `class 0`–`class 4` rather than inferring anatomical identities. Research prototype only; not clinically validated. Non-commercial use only, subject to [NOTICE.md](../NOTICE.md).

Скачайте нужный `.pt` сюда, проверьте SHA-256 по файлу `SHA256SUMS.txt` релиза и выберите модель в приложении. В релизе только тензоры весов и необходимые настройки; нет записей пациентов, масок, выборки и состояния оптимизатора. Численное совпадение проверено на синтетических входах. Исторический Dice не является независимой клинической оценкой; классы старых checkpoints не имеют явной семантики. Только для некоммерческого исследования и обучения, не для диагностики.
