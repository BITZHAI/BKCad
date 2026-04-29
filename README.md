BKCad EEG-Speech Depression Detection

Clean PyTorch implementation of BKCad for EEG-speech depression detection.
The repository is organized for paper reproduction and uses leave-one-subject-out
(LOSO) validation as the  training protocol.


bkcad/
  data/        Dataset loading, collation, normalization helpers
  models/      Diffusion denoiser, Bayesian modules, BKCad network
  training/    LOSO training loop, evaluation, result export
  utils/       Metrics, logging, plotting, CSV helpers
train.py       Training entry point
requirements.txt

pip install -r requirements.txt

For GPU training, install a PyTorch build that matches your CUDA version before

## Dataset

Apply for the MODMA dataset from:

```text
https://modma.lzu.edu.cn/data/application
```

Use the audio data, the 3-channel EEG data, and a label file such as
`label2.json`.
https://github.com/935963004/LaBraM
https://github.com/935963004/LaBraM](https://github.com/ddlBoJack/emotion2vec
Use these two models to extract features
Expected feature layout:

```text
features/
  eeg_segment/
    subject_001/
      segment_000.npy
      segment_001.npy
    subject_002/
      segment_000.npy
  audio/
    subject_001/
      utterance_000.npy
      utterance_001.npy
    subject_002/
      utterance_000.npy
label2.json
```

`label2.json` should map subject IDs to binary labels:

```json
{
  "subject_001": 0,
  "subject_002": 1
}
```

The subject folder names under `eeg_segment/`, `audio/`, and the keys in
`label2.json` must match. By default, EEG features are assumed to be
200-dimensional and speech features 768-dimensional; use `--eeg_dim` and
`--aud_dim` if your extracted features use different dimensions.
