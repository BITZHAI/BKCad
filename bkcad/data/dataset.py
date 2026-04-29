import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class CrossModalDataset(Dataset):
    def __init__(self,
                 eeg_dir: str,
                 audio_dir: str,
                 labels: Dict[str, int],
                 subjects: List[str],
                 eeg_mean=None, eeg_std=None, aud_mean=None, aud_std=None,
                 training: bool = True,
                 preload: bool = True,
                 eeg_noise_std: float = 0.0,
                 aud_dropout_prob: float = 0.0,
                 eeg_dropout_prob: float = 0.0,
                 eeg_scale_range: Tuple[float, float] = (1.0, 1.0),
                 eeg_shift_prob: float = 0.0,
                 max_samples_per_subject: Optional[int] = None):
        self.eeg_dir = Path(eeg_dir)
        self.audio_dir = Path(audio_dir)
        self.labels = labels
        self.samples = []
        self.eeg_mean, self.eeg_std = eeg_mean, eeg_std
        self.aud_mean, self.aud_std = aud_mean, aud_std
        self.training = training
        self.eeg_noise_std = eeg_noise_std
        self.aud_dropout_prob = aud_dropout_prob
        self.eeg_dropout_prob = eeg_dropout_prob
        self.eeg_scale_range = eeg_scale_range
        self.eeg_shift_prob = eeg_shift_prob
        self._cache = {} if preload else None
        self.subjects = subjects
        self.max_samples_per_subject = max_samples_per_subject

        for subj in subjects:
            added = 0
            segment_dir = self.eeg_dir / subj
            segment_files = []
            if segment_dir.exists() and segment_dir.is_dir():
                segment_files = sorted(segment_dir.glob('*.npy'))
            else:
                eeg_path = self.eeg_dir / f"{subj}_eeg.npy"
                if not eeg_path.exists():
                    alt = sorted(self.eeg_dir.glob(f"{subj}*_eeg.npy"))
                    if len(alt) > 0:
                        eeg_path = alt[0]
                if eeg_path.exists():
                    segment_files = [eeg_path]
            audio_folder = self.audio_dir / subj
            if len(segment_files) == 0 or not audio_folder.exists():
                continue
            audio_files = sorted(list(audio_folder.glob('*.npy')))
            if len(audio_files) == 0:
                continue
            if self.max_samples_per_subject is not None:
                audio_files = audio_files[:self.max_samples_per_subject]
            segment_paths = tuple(str(p) for p in segment_files)
            for af in audio_files:
                self.samples.append((subj, segment_paths, str(af)))
                added += 1
                if self.max_samples_per_subject is not None and added >= self.max_samples_per_subject:
                    break
                if self._cache is not None:
                    eeg_key = ('eeg', subj)
                    if eeg_key not in self._cache:
                        seg_arrays = [np.load(p).astype(np.float32).reshape(-1) for p in segment_paths]
                        self._cache[eeg_key] = np.stack(seg_arrays, axis=0)
                    if str(af) not in self._cache:
                        self._cache[str(af)] = np.load(af).astype(np.float32).reshape(-1)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        subj, segment_paths, audio_path = self.samples[idx]
        eeg_key = ('eeg', subj)
        if self._cache is not None:
            eeg = self._cache.get(eeg_key)
            if eeg is None:
                seg_arrays = [np.load(p).astype(np.float32).reshape(-1) for p in segment_paths]
                eeg = np.stack(seg_arrays, axis=0)
                self._cache[eeg_key] = eeg
            aud = self._cache.get(audio_path)
            if aud is None:
                aud = np.load(audio_path).astype(np.float32).reshape(-1)
                self._cache[audio_path] = aud
            eeg = eeg.copy()
            aud = aud.copy()
        else:
            seg_arrays = [np.load(p).astype(np.float32).reshape(-1) for p in segment_paths]
            eeg = np.stack(seg_arrays, axis=0).astype(np.float32)
            aud = np.load(audio_path).astype(np.float32).reshape(-1)

        if self.eeg_mean is not None and self.eeg_std is not None:
            eeg = (eeg - self.eeg_mean) / (self.eeg_std + 1e-8)
        if self.aud_mean is not None and self.aud_std is not None:
            aud = (aud - self.aud_mean) / (self.aud_std + 1e-8)

        if self.training:
            if self.eeg_noise_std and self.eeg_noise_std > 0:
                noise = np.random.normal(0.0, self.eeg_noise_std, size=eeg.shape).astype(np.float32)
                eeg = eeg + noise
            if self.eeg_scale_range is not None:
                scale = np.random.uniform(self.eeg_scale_range[0], self.eeg_scale_range[1])
                eeg = eeg * scale
            if np.random.rand() < self.eeg_dropout_prob:
                drop_ratio = np.random.uniform(0.05, 0.2)
                total = eeg.size
                drop_count = max(1, int(drop_ratio * total))
                flat = eeg.reshape(-1)
                drop_idx = np.random.choice(total, size=drop_count, replace=False)
                flat[drop_idx] = 0.0
                eeg = flat.reshape(eeg.shape)
            if self.eeg_shift_prob > 0 and np.random.rand() < self.eeg_shift_prob and eeg.shape[1] > 1:
                shift = np.random.randint(0, eeg.shape[1])
                eeg = np.roll(eeg, shift, axis=1)
            if np.random.rand() < self.aud_dropout_prob:
                drop_count = max(1, int(0.05 * len(aud)))
                drop_idx = np.random.choice(len(aud), size=drop_count, replace=False)
                aud[drop_idx] = 0.0

        eeg = eeg.astype(np.float32)
        aud = aud.astype(np.float32)
        label = int(self.labels.get(subj, 0))
        length = eeg.shape[0]
        return (torch.from_numpy(eeg),
                torch.from_numpy(aud),
                torch.tensor(label, dtype=torch.long),
                torch.tensor(length, dtype=torch.long))


def collate_segment_batch(batch):
    batch_size = len(batch)
    if batch_size == 0:
        return (torch.empty(0), torch.empty(0),
                torch.empty(0), torch.empty(0, dtype=torch.long))
    max_len = max(item[0].shape[0] for item in batch)
    feat_dim = batch[0][0].shape[1]
    eeg_batch = torch.zeros(batch_size, max_len, feat_dim, dtype=batch[0][0].dtype)
    aud_list, label_list, length_list = [], [], []
    for i, (eeg, aud, label, length) in enumerate(batch):
        length_val = int(length.item()) if isinstance(length, torch.Tensor) else int(length)
        if length_val > 0:
            eeg_batch[i, :length_val] = eeg[:length_val]
        aud_list.append(aud)
        label_list.append(label)
        length_list.append(length_val)
    aud_batch = torch.stack(aud_list, dim=0)
    label_batch = torch.stack(label_list, dim=0)
    length_batch = torch.tensor(length_list, dtype=torch.long)
    return eeg_batch, aud_batch, label_batch, length_batch


def dataloader_kwargs(num_workers: int, prefetch_factor: int, persistent_workers: bool) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {"num_workers": int(num_workers), "pin_memory": torch.cuda.is_available()}
    if int(num_workers) > 0:
        kwargs["prefetch_factor"] = int(prefetch_factor)
        kwargs["persistent_workers"] = bool(persistent_workers)
    return kwargs


def load_labels(label_json_path: str) -> Dict[str, int]:
    with open(label_json_path, 'r') as f:
        labels = json.load(f)
    return {k: int(v) for k, v in labels.items()}


def list_subjects(eeg_dir: str) -> List[str]:
    p = Path(eeg_dir)
    dir_subjects = sorted([d.name for d in p.iterdir() if d.is_dir()])
    if dir_subjects:
        return dir_subjects
    subjects = []
    for f in p.glob("*_eeg.npy"):
        name = f.stem
        if name.endswith("_eeg"):
            subjects.append(name[:-4])
    subjects.sort()
    return subjects


def compute_normalization_stats(eeg_dir: str, audio_dir: str, subjects: List[str]):
    eeg_root = Path(eeg_dir)
    audio_root = Path(audio_dir)
    eeg_list, aud_list = [], []
    for subj in subjects:
        segment_dir = eeg_root / subj
        if segment_dir.exists() and segment_dir.is_dir():
            segment_files = sorted(segment_dir.glob("*.npy"))
        else:
            eeg_path = eeg_root / f"{subj}_eeg.npy"
            if not eeg_path.exists():
                alt = sorted(eeg_root.glob(f"{subj}*_eeg.npy"))
                eeg_path = alt[0] if alt else eeg_path
            segment_files = [eeg_path] if eeg_path.exists() else []
        for path in segment_files:
            eeg_list.append(np.load(path).astype(np.float32).reshape(-1))

        audio_folder = audio_root / subj
        if audio_folder.exists():
            for path in sorted(audio_folder.glob("*.npy")):
                aud_list.append(np.load(path).astype(np.float32).reshape(-1))

    if not eeg_list or not aud_list:
        raise RuntimeError("No paired EEG/audio features found for normalization.")
    eeg_arr = np.stack(eeg_list, axis=0)
    aud_arr = np.stack(aud_list, axis=0)
    return eeg_arr.mean(0), eeg_arr.std(0) + 1e-8, aud_arr.mean(0), aud_arr.std(0) + 1e-8
